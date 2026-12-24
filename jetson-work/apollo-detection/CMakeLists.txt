cmake_minimum_required(VERSION 3.18)

option(APOLLO_ENABLE_CUDA_TRT "Enable CUDA kernels and TensorRT 10.3 inference backend (Jetson Orin)" OFF)
option(APOLLO_ENABLE_GSTREAMER "Enable GStreamer live camera capture in apollo_service" OFF)

if(APOLLO_ENABLE_CUDA_TRT)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 87)
    endif()
    project(apollo_detection LANGUAGES CXX CUDA)
else()
    project(apollo_detection LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

# Pure C++17 core perception & tracking library (shared cleanly by Plan 1 service and Plan 2 ROS 2 node)
add_library(apollo_detection_core STATIC
    src/core/config.cpp
    src/core/camera_model.cpp
    src/core/imu_buffer.cpp
    src/core/green_selector.cpp
    src/core/ray_kalman.cpp
    src/core/telemetry_logger.cpp
    src/core/detection_module.cpp
    src/backends/mock_backend.cpp
)
target_include_directories(apollo_detection_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(apollo_detection_core PUBLIC Threads::Threads)

set(APOLLO_BACKEND_LIBS apollo_detection_core)

if(APOLLO_ENABLE_CUDA_TRT)
    find_package(CUDAToolkit REQUIRED)
    find_path(TRT_INCLUDE_DIR NvInfer.h PATH_SUFFIXES aarch64-linux-gnu x86_64-linux-gnu REQUIRED)
    find_library(TRT_RUNTIME nvinfer REQUIRED)
    find_library(TRT_PLUGINS nvinfer_plugin REQUIRED)

    add_library(apollo_detection_trt STATIC
        src/cuda/imu_warp.cu
        src/cuda/run9_decode.cu
        src/cuda/mode2_crop.cu
        src/cuda/trt_backend.cpp
    )
    set_target_properties(apollo_detection_trt PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_include_directories(apollo_detection_trt
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda ${TRT_INCLUDE_DIR}
    )
    target_compile_definitions(apollo_detection_trt PUBLIC APOLLO_ENABLE_CUDA_TRT=1)
    target_link_libraries(apollo_detection_trt PUBLIC apollo_detection_core CUDA::cudart ${TRT_RUNTIME} ${TRT_PLUGINS})
    list(PREPEND APOLLO_BACKEND_LIBS apollo_detection_trt)
endif()

# Offline replay CLI
add_executable(apollo_replay src/replay/replay_main.cpp)
target_include_directories(apollo_replay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(apollo_replay PRIVATE ${APOLLO_BACKEND_LIBS})

# Standalone Plan 1 service (GStreamer/NVMM + UDP IMU/Command/Telemetry + optional pre-launch preview)
add_executable(apollo_service
    src/service/udp_protocol.cpp
    src/service/gstreamer_ingest.cpp
    src/service/preview_server.cpp
    src/service/service_main.cpp
)
target_include_directories(apollo_service PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(apollo_service PRIVATE ${APOLLO_BACKEND_LIBS})

if(APOLLO_ENABLE_GSTREAMER)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GST REQUIRED gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
    target_compile_definitions(apollo_service PRIVATE APOLLO_HAS_GSTREAMER=1)
    target_include_directories(apollo_service PRIVATE ${GST_INCLUDE_DIRS})
    target_link_libraries(apollo_service PRIVATE ${GST_LIBRARIES})
endif()

# Unit & integration tests
enable_testing()
add_executable(apollo_tests
    tests/test_core.cpp
    src/service/udp_protocol.cpp
)
target_include_directories(apollo_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(apollo_tests PRIVATE apollo_detection_core)
add_test(NAME apollo_core_tests COMMAND apollo_tests)
