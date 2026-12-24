#include "gstreamer_ingest.hpp"

#ifdef APOLLO_HAS_GSTREAMER
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <chrono>
#endif

namespace apollo {

GStreamerIngest::GStreamerIngest(std::string pipeline_desc)
    : pipeline_desc_(std::move(pipeline_desc)) {}

GStreamerIngest::~GStreamerIngest() {
    stop();
}

bool GStreamerIngest::compiled_with_gstreamer() {
#ifdef APOLLO_HAS_GSTREAMER
    return true;
#else
    return false;
#endif
}

bool GStreamerIngest::start(FrameCallback cb, std::string& err_out) {
#ifdef APOLLO_HAS_GSTREAMER
    if (running_.load()) return true;
    gst_init(nullptr, nullptr);
    GError* gerr = nullptr;
    GstElement* pipeline = gst_parse_launch(pipeline_desc_.c_str(), &gerr);
    if (!pipeline || gerr) {
        err_out = gerr ? gerr->message : "gst_parse_launch failed";
        if (gerr) g_error_free(gerr);
        if (pipeline) gst_object_unref(pipeline);
        return false;
    }
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "apollo_sink");
    if (!sink) {
        GstIterator* it = gst_bin_iterate_sinks(GST_BIN(pipeline));
        GValue item = G_VALUE_INIT;
        if (gst_iterator_next(it, &item) == GST_ITERATOR_OK) {
            sink = GST_ELEMENT(g_value_dup_object(&item));
            g_value_unset(&item);
        }
        gst_iterator_free(it);
    }
    if (!sink) {
        err_out = "No appsink found in GStreamer pipeline";
        gst_object_unref(pipeline);
        return false;
    }

    gst_app_sink_set_drop(GST_APP_SINK(sink), TRUE);
    gst_app_sink_set_max_buffers(GST_APP_SINK(sink), 1);
    gst_element_set_state(pipeline, GST_STATE_PLAYING);

    running_.store(true);
    worker_ = std::thread([this, pipeline, sink, cb = std::move(cb)]() {
        uint64_t frame_id = 0;
        while (running_.load()) {
            GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 100 * GST_MSECOND);
            if (!sample) continue;
            GstCaps* caps = gst_sample_get_caps(sample);
            GstVideoInfo vinfo{};
            if (caps && gst_video_info_from_caps(&vinfo, caps)) {
                GstBuffer* buffer = gst_sample_get_buffer(sample);
                GstMapInfo map{};
                if (buffer && gst_buffer_map(buffer, &map, GST_MAP_READ)) {
                    const auto mono_ns = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
                    GrayFrameView view{};
                    view.data = map.data;
                    view.width = GST_VIDEO_INFO_WIDTH(&vinfo);
                    view.height = GST_VIDEO_INFO_HEIGHT(&vinfo);
                    view.stride_bytes = GST_VIDEO_INFO_PLANE_STRIDE(&vinfo, 0);
                    view.t_capture_ns = GST_BUFFER_PTS_IS_VALID(buffer) ? GST_BUFFER_PTS(buffer) : mono_ns;
                    view.frame_id = frame_id++;
                    view.format = (GST_VIDEO_INFO_FORMAT(&vinfo) == GST_VIDEO_FORMAT_NV12)
                        ? PixelFormat::NV12_Y
                        : PixelFormat::GRAY8;
                    cb(view);
                    gst_buffer_unmap(buffer, &map);
                }
            }
            gst_sample_unref(sample);
        }
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(sink);
        gst_object_unref(pipeline);
    });
    return true;
#else
    (void)cb;
    err_out = "Built without APOLLO_HAS_GSTREAMER; use replay or enable GStreamer on Jetson";
    return false;
#endif
}

void GStreamerIngest::stop() {
    running_.store(false);
    if (worker_.joinable()) {
        worker_.join();
    }
}

}  // namespace apollo
