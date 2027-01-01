cmake_minimum_required(VERSION 3.24)

project(cuda_3dgs_renderer LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(renderer_core STATIC
    src/image.cpp
    src/json_reader.cpp
    src/kernels.cu
    src/render_pipeline.cu
    src/scene.cpp
    src/scene_config.cpp
)
target_include_directories(renderer_core PUBLIC include)
target_link_libraries(renderer_core PUBLIC CUDA::cudart)

add_executable(simple_renderer
    src/main.cu
    src/realtime_viewer.cpp
)
target_link_libraries(simple_renderer PRIVATE renderer_core)
add_custom_command(TARGET simple_renderer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/config.json"
        "$<TARGET_FILE_DIR:simple_renderer>/config.json"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/scenes"
        "$<TARGET_FILE_DIR:simple_renderer>/scenes"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/data"
        "$<TARGET_FILE_DIR:simple_renderer>/data"
)

if(WIN32)
    target_link_libraries(simple_renderer PRIVATE user32 gdi32)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(scene_io_tests
        tests/scene_io_tests.cpp
        src/json_reader.cpp
        src/scene.cpp
        src/scene_config.cpp
    )
    target_include_directories(scene_io_tests PRIVATE include)
    add_test(NAME scene_io_tests COMMAND scene_io_tests)

    add_executable(renderer_cuda_tests tests/renderer_cuda_tests.cu)
    target_link_libraries(renderer_cuda_tests PRIVATE renderer_core)
    add_test(NAME renderer_cuda_tests COMMAND renderer_cuda_tests)
endif()
