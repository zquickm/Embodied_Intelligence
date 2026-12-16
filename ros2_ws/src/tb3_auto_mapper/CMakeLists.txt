cmake_minimum_required(VERSION 3.8)
project(tb3_auto_mapper)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# 查找 ROS 2 依赖库
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

# 编译可执行程序：auto_mapper_node
add_executable(auto_mapper_node src/auto_mapper_node.cpp)
ament_target_dependencies(auto_mapper_node
  rclcpp
  sensor_msgs
  geometry_msgs
)

# 安装到 install/lib/tb3_auto_mapper/，这样 ros2 run 就能找到它
install(TARGETS
  auto_mapper_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
