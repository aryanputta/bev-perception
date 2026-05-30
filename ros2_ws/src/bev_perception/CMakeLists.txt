cmake_minimum_required(VERSION 3.18)
project(bev_perception)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)

# ROS2 dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(message_filters REQUIRED)

# LibTorch (C++ PyTorch)
# Set TORCH_DIR to your libtorch install:
#   -DTORCH_DIR=/path/to/libtorch/share/cmake/Torch
find_package(Torch QUIET)

add_executable(bev_perception_node src/bev_perception_node.cpp)

ament_target_dependencies(bev_perception_node
    rclcpp sensor_msgs vision_msgs nav_msgs std_msgs message_filters)

if (Torch_FOUND)
    target_link_libraries(bev_perception_node ${TORCH_LIBRARIES})
    target_compile_definitions(bev_perception_node PRIVATE WITH_TORCH)
    message(STATUS "LibTorch found: ${TORCH_INCLUDE_DIRS}")
else()
    message(WARNING "LibTorch not found — model inference disabled at runtime")
endif()

install(TARGETS bev_perception_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_package()
