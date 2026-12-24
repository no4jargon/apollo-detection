#include "runtime.hpp"
#include "scenario.hpp"
#include "json.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace apollo;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using PathPair = std::pair<std::string,std::string>;
constexpr int Width = 1920, Height = 1216;

struct Options {
    std::vector<PathPair> pairs;
    std::string engines = "engines", out;
    int slots = 1, warmup = 0, repeats = 1;
    float threshold = .35f;
};

double millis(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double,std::milli>(end-start).count();
}
int positive(const std::string& s, int minimum) {
    size_t end = 0;
    int v = std::stoi(s,&end);
    if (end != s.size() || v < minimum) throw std::invalid_argument("Invalid integer: " + s);
    return v;
}
Options parse(int argc, char** argv) {
    Options opt;
    if (argc < 3) throw std::invalid_argument("Expected previous and current image paths. Use --help for usage.");
    opt.pairs.emplace_back(argv[1],argv[2]);
    for (int i=3; i<argc; ++i) {
        std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::invalid_argument("Missing argument to " + arg);
            return argv[i];
        };
        if (arg == "--engines") opt.engines = value();
        else if (arg == "--out") opt.out = value();
        else if (arg == "--slots") opt.slots = positive(value(),1);
        else if (arg == "--warmup") opt.warmup = positive(value(),0);
        else if (arg == "--repeat") opt.repeats = positive(value(),1);
        else if (arg == "--pair") {
            auto previous = value();
            opt.pairs.emplace_back(previous,value());
        } else if (arg == "--threshold") {
            auto s = value();
            size_t end = 0;
            opt.threshold = std::stof(s,&end);
            if (end != s.size() || !(opt.threshold > 0 && opt.threshold <= 1))
                throw std::invalid_argument("Confidence threshold must be in (0,1]");
        } else throw std::invalid_argument("Unknown option " + arg);
    }
    if (opt.slots > 3) throw std::invalid_argument("Select 1, 2, or 3 in-flight slots");
    return opt;
}

std::vector<uint8_t> readImage(const std::string& name) {
    int width, height, channels;
    if (!stbi_info(name.c_str(), &width, &height, &channels))
        throw std::runtime_error("Cannot read PNG/JPEG: " + name);
    if (width != Width || height != Height)
        throw std::runtime_error("Expected 1920x1216 pixels: " + name);
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> img(
        stbi_load(name.c_str(), &width, &height, &channels, 1), stbi_image_free);
    if (!img) throw std::runtime_error("Decode failed: " + name);
    if (width != Width || height != Height) throw std::runtime_error("Image dimensions changed at decode");
    return {img.get(),img.get() + Width * Height};
}

Json observation(const Result& r) {
    if (r.proposals < 0 || r.proposals > 3 || r.count < 0 || r.count > MaxBoxes)
        throw std::runtime_error("GPU returned invalid result counts");
    Json peaks = Json::array(), boxes = Json::array();
    for (int i=0; i<r.proposals; ++i) {
        const auto& p = r.regions[i];
        peaks.push_back({{"rank",i+1},{"peak_xy",{p.x,p.y}},{"score",p.score},
                         {"crop_xyxy",{p.left,p.top,p.left+512,p.top+512}}});
    }
    for (int i=0; i<r.count; ++i) {
        const auto& b = r.boxes[i];
        boxes.push_back({{"bbox_xyxy",{b.x1,b.y1,b.x2,b.y2}},{"score",b.score},
                         {"crop_rank",b.crop < 0 ? Json(nullptr) : Json(b.crop+1)}});
    }
    return {{"proposals",peaks},{"detections",boxes},{"current_to_previous_affine",{
        {r.affine[0],r.affine[1],r.affine[2]}, {r.affine[3],r.affine[4],r.affine[5]}}}};
}

Json percentiles(std::vector<double> samples) {
    std::sort(samples.begin(),samples.end());
    auto q = [&](double fraction) {
        double pos = fraction * (samples.size()-1);
        auto i = static_cast<size_t>(pos);
        return samples[i]+(samples[std::min(i+1,samples.size()-1)]-samples[i])*(pos-i);
    };
    return {{"p50",q(.5)},{"p95",q(.95)},{"p99",q(.99)}};
}

Json run(const Options& o) {
    auto start = Clock::now();
    std::map<std::string,std::vector<uint8_t>> images;
    for (const auto& [prev,cur] : o.pairs)
        for (const auto* path : {&prev,&cur})
            if (!images.count(*path)) images.emplace(*path,readImage(*path));
    struct Pair { const uint8_t* prev; const uint8_t* cur; };
    std::vector<Pair> pairs;
    for (const auto& [prev,cur] : o.pairs)
        pairs.push_back({images.at(prev).data(),images.at(cur).data()});
    auto decoded = Clock::now();
    Pipeline pipeline(o.engines,o.slots);
    auto ready = Clock::now();

    std::vector<Json> results(pairs.size());
    const char* keys[] = {"upload", "alignment_and_warp", scenario::halfSize ? "area_resize" : nullptr,
                          scenario::primaryTiming, scenario::direct ? nullptr : "peaks_and_crops",
                          scenario::direct ? nullptr : scenario::cropTiming, "decode_nms", "download",
                          "device_elapsed", "host_submit_to_result"};
    constexpr size_t keyCount = sizeof(keys)/sizeof(*keys);
    std::vector<std::vector<double>> samples(keyCount);
    // Prime every stage, drain all streams, then start a fresh measurement window.
    auto pass = [&](size_t count, bool measure) {
        std::vector<Clock::time_point> submitted(o.slots);
        const char* label = measure ? "measured" : "warmup";
        std::cerr << "progress " << label << " 0/" << count << '\n';
        auto begin = Clock::now();
        auto finish = [&](size_t n) {
            const int slot = static_cast<int>(n % o.slots);
            Result result{};
            auto t = pipeline.finish(slot,result);
            const auto returned = Clock::now();
            if (measure) {
                const double v[] = {t.upload,t.align,t.resize,t.heatmap,t.proposals,t.detect,t.decode,t.download,t.total,
                                    millis(submitted[slot],returned)};
                for (size_t j=0; j<keyCount; ++j) if (keys[j]) samples[j].push_back(v[j]);
                if (n < pairs.size()) results[n] = observation(result);
            }
            const auto completed = n+1;
            if (completed == count || completed%10 == 0 || completed == 1) {
                const double seconds = millis(begin,returned)/1000.;
                const double rate = completed/seconds;
                std::cerr << "progress " << label << ' ' << completed << '/' << count
                          << " elapsed_s=" << seconds << " pairs_per_s=" << rate
                          << " eta_s=" << (count-completed)/rate << '\n';
            }
        };
        for (size_t n=0; n<count; ++n) {
            if (n >= static_cast<size_t>(o.slots)) finish(n-o.slots);
            const int slot = static_cast<int>(n % o.slots);
            const auto& pair = pairs[n % pairs.size()];
            submitted[slot] = Clock::now();
            pipeline.submit(slot,pair.prev,pair.cur,o.threshold);
        }
        for (size_t n=count-std::min(count,static_cast<size_t>(o.slots)); n<count; ++n) finish(n);
        return millis(begin,Clock::now());
    };
    pass(o.warmup,false);
    const auto count = static_cast<size_t>(o.repeats)*pairs.size();
    const auto wall = pass(count,true);
    Json stages = Json::object(), rawSamples = Json::object();
    for (size_t j=0; j<keyCount; ++j) {
        if (!keys[j]) continue;
        rawSamples[keys[j]] = samples[j];
        stages[keys[j]] = percentiles(std::move(samples[j]));
    }
    for (size_t i=0; i<pairs.size(); ++i) {
        results[i]["previous"] = o.pairs[i].first;
        results[i]["current"] = o.pairs[i].second;
    }
    return {{"scenario",scenario::name},{"input_wh",{Width,Height}},{"roi_xyxy",{96,486,1824,1216}},
            {"primary_input_wh",{scenario::inputWidth,scenario::inputHeight}},{"threshold",o.threshold},
            {"slots",o.slots},{"warmup_pairs",o.warmup},{"measured_pairs",count},{"completed_pairs_per_second",1000.*count/wall},
            {"measured_wall_ms",wall},{"decode_images_ms",millis(start,decoded)},{"initialize_ms",millis(decoded,ready)},
            {"timing_ms",stages},{"samples_ms",rawSamples},{"pairs",results}};
}
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "airtrack_pair PREVIOUS CURRENT [--pair PREVIOUS CURRENT ...] [--engines DIR] [--out JSON]\n"
                     "             [--slots 1|2|3] [--warmup N] [--repeat N] [--threshold 0.35]\n";
        return 0;
    }
    try {
        auto options = parse(argc,argv);
        auto report = run(options);
        if (options.out.empty()) std::cout << report.dump(2) << '\n';
        else {
            std::ofstream file(options.out);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << report.dump(2) << '\n';
            file.close();
            std::cout << report["completed_pairs_per_second"] << " decoded pairs/s, host p95 "
                      << report["timing_ms"]["host_submit_to_result"]["p95"] << " ms; " << options.out << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
