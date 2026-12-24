# Plan 2 — Integrating `apollo_detection_core` into ROS 2 Humble

`jetson-work/apollo-detection` separates the C++/CUDA/TensorRT perception engine (`apollo_detection_core` + `apollo_detection_trt`) from transport adapters (`apollo_service`), so Plan 2 requires **zero edits** to the tracker, state machine, or CUDA kernels.

## 1. Link Targets in Your ROS 2 Package (`CMakeLists.txt`)

```cmake
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

set(APOLLO_ENABLE_CUDA_TRT ON CACHE BOOL "" FORCE)
add_subdirectory(/path/to/jetson-work/apollo-detection apollo_detection_build)

add_executable(apollo_ros2_node src/apollo_ros2_node.cpp)
ament_target_dependencies(apollo_ros2_node rclcpp sensor_msgs std_msgs geometry_msgs)
target_link_libraries(apollo_ros2_node apollo_detection_trt apollo_detection_core)
```

## 2. Node Wiring (`apollo_ros2_node.cpp`)

1. **Initialize once on startup:**
   ```cpp
   auto cfg = apollo::RuntimeConfig::from_json_file(config_path);
   auto backend = apollo::create_trt_backend(cfg.engine_dir);
   auto module = std::make_unique<apollo::DetectionModule>(cfg, std::move(backend));
   ```
2. **Subscribe to IMU (`sensor_msgs::msg::Imu`, `BestEffort` / `SensorDataQoS`, `>= 200 Hz`):**
   - Convert ROS quaternion (`x, y, z, w`) to `apollo::ImuSample::q_ned_body = {w, x, y, z}` (converting ENU→NED if your FCU publishes ENU) and push via `module->push_imu(sample)`.
3. **Subscribe to Commands (`std_msgs::msg::UInt8` or custom enum):**
   - Forward `IDLE`, `START_ACQUIRE`, `LOCK`, `UNLOCK`, `LAUNCH_COMMITTED`, `RESET` directly to `module->handle_command(cmd)`.
4. **Subscribe to Camera (`sensor_msgs::msg::Image`, `KeepLast(1)` + `BestEffort`, `1920 × 1216` `mono8` or `nv12`):**
   - Wrap `msg->data.data()` in `apollo::GrayFrameView{msg->data.data(), 1920, 1216, static_cast<int>(msg->step), t_ns, frame_id++, fmt}` and call `auto pkt = module->process_frame(view)`.
5. **Publish Outputs:**
   - Publish G&C telemetry (`pkt.los_body_unit`, `azimuth_rad`, `elevation_rad`, `inertial_los_rate_ned`, `apparent_fov_frac`, `looming_rate_inv_s`, `sigma_los_rad`, `state`, `lock_ready`) onto your guidance topic/msg.
   - Publish `pkt.hud` boxes + `primary_green_index` onto a HUD overlay topic (optional image overlay node stops subscribing/rendering automatically when `!module->preview_active()` after `LAUNCH_COMMITTED`).
