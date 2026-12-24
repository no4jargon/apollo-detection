#pragma once

namespace apollo::scenario {
#ifndef AIRTRACK_SCENARIO_INDEX
#error "Select an AIRTRACK_SCENARIO when configuring the CMake build"
#endif
constexpr int index = AIRTRACK_SCENARIO_INDEX;
static_assert(index >= 0 && index < 5);
constexpr const char* names[] = {"w32-alone", "w32-w48", "gernet-w48", "w32-dla", "w32-half-w48"};
constexpr const char* name = names[index];
constexpr bool direct = index == 0;
constexpr bool gernet = index == 2;
constexpr bool dla = index == 3;
constexpr bool halfSize = index == 4;
constexpr int imageWidth = 1920, imageHeight = 1216;
constexpr int scale = halfSize ? 2 : 1;
constexpr int inputWidth = imageWidth / scale, inputHeight = imageHeight / scale;
constexpr const char* primaryFiles[] = {"w32-boxes-1920x1216.engine", "w32-pair-1920x1216.engine",
    "gernet-pair-1920x1216.engine", "w32-pair-1920x1216.engine", "w32-pair-960x608.engine"};
constexpr const char* primaryFile = primaryFiles[index];
constexpr const char* cropFile = dla ? "dla-three-pairs-512.engine" : "w48-three-pairs-512.engine";
constexpr const char* primaryTiming = direct ? "full_frame_detector" : gernet ? "gernet_heatmap" : "w32_heatmap";
constexpr const char* cropTiming = dla ? "dla_batch" : "w48_batch";
}
