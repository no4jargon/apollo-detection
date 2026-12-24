#include "runtime.hpp"
#include "json.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gray;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Options {
    std::vector<std::string> images;
    std::string engines = "engines", out, mode = "small";
    int slots = 1, warmup = 0, repeats = 1;
    float threshold = .5f, nms = .65f;
};
double millis(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double,std::milli>(end-start).count();
}
int integer(const std::string& s, int minimum) {
    size_t end{};
    int v = std::stoi(s,&end);
    if (end != s.size() || v < minimum) throw std::invalid_argument("Invalid integer " + s);
    return v;
}
float unit(const std::string& s) {
    size_t end{};
    float v = std::stof(s,&end);
    if (end != s.size() || !(0 <= v && v <= 1)) throw std::invalid_argument("Expected probability, got " + s);
    return v;
}
Options parse(int argc, char** argv) {
    Options o;
    if (argc < 2) throw std::invalid_argument("Expected an image filename; see --help");
    o.images.emplace_back(argv[1]);
    if (const char* mode = std::getenv("GRAY_CROP_MODE")) o.mode = mode;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (++i >= argc) throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[i];
        if (arg == "--engines") o.engines = value;
        else if (arg == "--out") o.out = value;
        else if (arg == "--image") o.images.push_back(value);
        else if (arg == "--crop-mode") o.mode = value;
        else if (arg == "--threshold") o.threshold = unit(value);
        else if (arg == "--nms") o.nms = unit(value);
        else if (arg == "--slots") o.slots = integer(value,1);
        else if (arg == "--warmup") o.warmup = integer(value,0);
        else if (arg == "--repeat") o.repeats = integer(value,1);
        else throw std::invalid_argument("Unknown option " + arg);
    }
    if (o.mode != "fit" && o.mode != "small") throw std::invalid_argument("Expected crop mode small or fit");
    if (o.slots > 3) throw std::invalid_argument("Select 1, 2, or 3 in-flight slots");
    return o;
}
std::vector<uint8_t> readImage(const std::string& name) {
    int width, height, channels;
    if (!stbi_info(name.c_str(), &width, &height, &channels))
        throw std::runtime_error("Cannot open 8-bit PNG/JPEG " + name);
    if (width != Width || height != Height) throw std::runtime_error("Expected 1920x1216 image " + name);
    if (stbi_is_16_bit(name.c_str())) throw std::runtime_error("Expected 8-bit image " + name);
    // RGB-to-L coefficients match Pillow.convert("L"). Alpha is ignored.
    std::unique_ptr<stbi_uc,decltype(&stbi_image_free)> rgb(
        stbi_load(name.c_str(), &width, &height, &channels, 3),stbi_image_free);
    if (!rgb || width != Width || height != Height) throw std::runtime_error("Image decode failed " + name);
    std::vector<uint8_t> gray(Width*Height);
    for (size_t i = 0; i < gray.size(); ++i) {
        const auto* p = rgb.get()+3*i;
        gray[i] = (19595*p[0] + 38470*p[1] + 7471*p[2] + 32768) >> 16;
    }
    return gray;
}
Json frameJson(const Result& result, const std::string& name) {
    if (result.proposals < 0 || result.proposals > NumCrops || result.count < 0 || result.count > MaxBoxes)
        throw std::runtime_error("GPU returned invalid result counts");
    Json peaks = Json::array(), boxes = Json::array();
    for (int i = 0; i < result.proposals; ++i) {
        const auto& p = result.regions[i];
        peaks.push_back({{"rank",i+1},{"peak_xy",{p.x,p.y}},{"score",p.score},
                         {"peak_grid_xy",{p.gridX,p.gridY}},
                         {"peak_model_xy",{(p.gridX+.5)*Stride,(p.gridY+.5)*Stride}},
                         {"crop_xyxy",{p.left,p.top,p.left+CropSize,p.top+CropSize}}});
    }
    for (int i = 0; i < result.count; ++i) {
        const auto& b = result.boxes[i];
        boxes.push_back({{"bbox_xyxy",{b.x1,b.y1,b.x2,b.y2}},{"class_id",b.cls},
                         {"class_name",b.cls == 0 ? "bird" : "nonbird"},{"score",b.score},{"crop_rank",b.crop+1}});
    }
    return {{"image",name},{"proposals",peaks},{"detections",boxes}};
}
Json percentiles(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    auto q = [&](double fraction) {
        const double pos = fraction * (samples.size()-1);
        const size_t i = static_cast<size_t>(pos);
        return samples[i]+(samples[std::min(i+1,samples.size()-1)]-samples[i])*(pos-i);
    };
    return {{"p50",q(.5)},{"p95",q(.95)},{"p99",q(.99)}};
}
Json run(const Options& o) {
    const auto start = Clock::now();
    std::map<std::string,std::vector<uint8_t>> cache;
    std::vector<const uint8_t*> images;
    for (const auto& name : o.images) {
        if (!cache.count(name)) cache.emplace(name,readImage(name));
        images.push_back(cache.at(name).data());
    }
    const auto decoded = Clock::now();
    const bool small = o.mode == "small";
    Pipeline pipeline(o.engines,o.slots,small);
    const auto ready = Clock::now();
    const size_t count = static_cast<size_t>(o.repeats)*images.size();
    std::vector<Result> outputs(images.size());
    const std::array<const char*,10> keys{"upload","resize_gray","heatmap","peaks","crop_batch","box_inference",
                                          "map_nms","download","device_elapsed","host_submit_to_result"};
    std::array<std::vector<double>,10> samples;
    for (auto& stage : samples) stage.reserve(count);
    auto pass = [&](size_t nFrames, bool measure) {
        std::vector<Clock::time_point> submitted(o.slots);
        const auto begin = Clock::now();
        auto nextUpdate = begin;
        auto finish = [&](size_t n) {
            const int slot = static_cast<int>(n % o.slots);
            Result r;
            const auto t = pipeline.finish(slot,r);
            const auto returned = Clock::now();
            if (measure) {
                const double vals[] = {t.upload,t.resize,t.heatmap,t.peaks,t.pack,t.detect,t.post,t.download,t.elapsed,
                                       millis(submitted[slot],returned)};
                for (size_t k = 0; k < keys.size(); ++k) samples[k].push_back(vals[k]);
                if (n < outputs.size()) outputs[n] = r;
            }
            if (returned >= nextUpdate || n+1 == nFrames) {
                const auto seconds = millis(begin,returned)/1000.;
                const auto rate = (n+1)/seconds;
                std::cerr << (measure ? "measured " : "warmup ") << n+1 << '/' << nFrames
                          << " elapsed_s=" << seconds << " frames_per_s=" << rate
                          << " eta_s=" << (nFrames-n-1)/rate << '\n';
                nextUpdate = returned + std::chrono::seconds(5);
            }
        };
        for (size_t n = 0; n < nFrames; ++n) {
            if (n >= size_t(o.slots)) finish(n-o.slots);
            const int slot = static_cast<int>(n % o.slots);
            submitted[slot] = Clock::now();
            pipeline.submit(slot,images[n%images.size()],o.threshold,o.nms);
        }
        for (size_t n = nFrames-std::min(nFrames,size_t(o.slots)); n < nFrames; ++n) finish(n);
        return millis(begin,Clock::now());
    };
    pass(o.warmup,false);
    const double wall = pass(count,true);
    Json timings = Json::object(), raw = Json::object(), frames = Json::array();
    for (size_t k = 0; k < keys.size(); ++k) {
        raw[keys[k]] = samples[k];
        timings[keys[k]] = percentiles(std::move(samples[k]));
    }
    for (size_t i = 0; i < outputs.size(); ++i) frames.push_back(frameJson(outputs[i],o.images[i]));
    const auto mode = cropShape(small);
    return {{"input_wh",{Width,Height}},{"primary_input_wh",{ModelW,ModelH}},
            {"crop_mode",o.mode},{"crop_input_wh",{mode.width,mode.height}},{"native_crop_wh",{CropSize,CropSize}},
            {"slots",o.slots},{"threshold",o.threshold},{"nms_iou",o.nms},
            {"warmup_frames",o.warmup},{"measured_frames",count},{"measured_wall_ms",wall},
            {"completed_frames_per_second",1000.*count/wall},{"decode_images_ms",millis(start,decoded)},
            {"initialize_ms",millis(decoded,ready)},{"timing_ms",timings},{"samples_ms",raw},{"frames",frames}};
}
}
int main(int argc,char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "gray_frame IMAGE [--image FILE ...] [--engines DIR] [--out FILE] [--crop-mode small|fit]\n"
                     "           [--slots 1|2|3] [--warmup N] [--repeat N] [--threshold 0.5] [--nms 0.65]\n";
        return 0;
    }
    try {
        const auto opt = parse(argc,argv);
        const auto report = run(opt);
        if (opt.out.empty()) std::cout << report.dump(2) << '\n';
        else {
            std::ofstream file(opt.out);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << report.dump(2) << '\n'; file.close();
            std::cout << report.at("completed_frames_per_second") << " predecoded frames/s\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
