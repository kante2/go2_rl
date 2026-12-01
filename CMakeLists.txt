cmake_minimum_required(VERSION 3.16)
project(go2_lowstate LANGUAGES CXX)

find_package(unitree_sdk2 CONFIG REQUIRED)

add_executable(go2_lowstate src/go2_lowstate.cpp)
target_compile_features(go2_lowstate PRIVATE cxx_std_17)
target_link_libraries(go2_lowstate PRIVATE unitree_sdk2)

# Keep the SDK's DDS libraries together when a ROS environment is also sourced.
set_property(TARGET go2_lowstate PROPERTY BUILD_RPATH "$<TARGET_FILE_DIR:ddsc>")
target_link_options(go2_lowstate PRIVATE "LINKER:--disable-new-dtags")
