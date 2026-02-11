cmake_minimum_required(VERSION 3.0.2)
project(niryo_robot_paper_controller)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  controller_interface
  hardware_interface
  pluginlib
  sensor_msgs
  trajectory_msgs
  std_msgs
  ttl_driver
)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES niryo_robot_paper_controller
  CATKIN_DEPENDS roscpp controller_interface hardware_interface pluginlib sensor_msgs trajectory_msgs std_msgs ttl_driver
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

add_library(niryo_robot_paper_controller
  src/neural_adaptive_pid_controller.cpp
)

target_link_libraries(niryo_robot_paper_controller
  ${catkin_LIBRARIES}
)

install(TARGETS niryo_robot_paper_controller
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)

install(FILES paper_controller_plugins.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(PROGRAMS
  scripts/paper_controller_cli.py
  scripts/paper_sine_runner.py
  scripts/sin_mode0_pd.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
