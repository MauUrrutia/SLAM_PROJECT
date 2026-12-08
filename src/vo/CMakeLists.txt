cmake_minimum_required(VERSION 3.10)
project(vo)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Pangolin REQUIRED)
find_package(Sophus REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)


set(G2O_INCLUDE_DIRS "/usr/local/include")
set(G2O_LIBRARIES 
    g2o_core
    g2o_stuff
    g2o_solver_csparse
    g2o_solver_dense
    g2o_types_slam3d
    g2o_types_sba
    g2o_types_slam2d
    g2o_csparse_extension
)

add_executable(eigen_matrix_pr src/eigenMatrix.cpp)
ament_target_dependencies(eigen_matrix_pr
  Eigen3
)
add_executable(use_geometry_pr src/useGeometry.cpp)
ament_target_dependencies(use_geometry_pr
  Eigen3
)
add_executable(plot_trajectory_pr src/plotTrajectory.cpp)
ament_target_dependencies(plot_trajectory_pr
  Eigen3
  Pangolin
)
target_link_libraries(plot_trajectory_pr 
  ${Pangolin_LIBRARIES}
)

add_executable(cordinate_transform_pr src/cordinateTransform.cpp)
ament_target_dependencies(cordinate_transform_pr
  Eigen3
)

add_executable(use_sophus_pr src/useSophus.cpp)
target_link_libraries(use_sophus_pr
  Sophus::Sophus
)

add_executable(trajectory_error_pr src/trajectoryError.cpp)
ament_target_dependencies(trajectory_error_pr
  Pangolin
)
target_link_libraries(trajectory_error_pr 
  ${Pangolin_LIBRARIES}
  ${Sophus__LIBRARIES}
)

add_executable(image_basics_pr src/imageBasics.cpp)
target_link_libraries(image_basics_pr 
  ${OpenCV_LIBS}
)

add_executable(undistort_image_pr src/undistortImage.cpp)
target_link_libraries(undistort_image_pr 
  ${OpenCV_LIBS}
)

add_executable(stereo_vision_pr src/stereoVision.cpp)
ament_target_dependencies(stereo_vision_pr
  Eigen3
  Pangolin
)
target_link_libraries(stereo_vision_pr 
  ${OpenCV_LIBS}
  ${Pangolin_LIBRARIES}
)

add_executable(gauss_newton_pr src/gaussNewton.cpp)
ament_target_dependencies(gauss_newton_pr
  Eigen3
)
target_link_libraries(gauss_newton_pr 
  ${OpenCV_LIBS}
)

add_executable(ceres_curve_fitting_pr src/ceresCurveFitting.cpp)
target_link_libraries(ceres_curve_fitting_pr 
  ${CERES_LIBRARIES}
  ${OpenCV_LIBS}
)

add_executable(g2o_curve_fitting_pr src/g2oCurveFitting.cpp)
target_include_directories(g2o_curve_fitting_pr PRIVATE
  ${G2O_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
target_link_libraries(g2o_curve_fitting_pr 
  ${G2O_LIBRARIES}
  ${OpenCV_LIBS}
  fmt
  gomp
)

add_executable(orb_cv_ros2 src/orb_cv_ros2.cpp)
ament_target_dependencies(orb_cv_ros2
  rclcpp
  sensor_msgs
  cv_bridge
)
target_link_libraries(orb_cv_ros2 
  ${OpenCV_LIBS}
)

add_executable(pose_estimation_ros2 src/pose_estimation.cpp)
ament_target_dependencies(pose_estimation_ros2
  rclcpp
  sensor_msgs
  cv_bridge
)
target_link_libraries(pose_estimation_ros2 
  ${OpenCV_LIBS}
)

add_executable(pose_estimation_3d2d src/pose_estimation_3d2d.cpp)
ament_target_dependencies(pose_estimation_3d2d
  rclcpp
  sensor_msgs
  cv_bridge
  Eigen3
  message_filters
)
target_link_libraries(pose_estimation_3d2d 
  ${OpenCV_LIBS}
  ${Sophus__LIBRARIES}
  ${G2O_LIBRARIES}
  fmt
  gomp
)

add_executable(optical_flow src/optical_flow.cpp)
ament_target_dependencies(optical_flow
  rclcpp
  sensor_msgs
  cv_bridge
  Eigen3
  message_filters
)
target_link_libraries(optical_flow 
  ${OpenCV_LIBS}
)

add_executable(vo_direct_method src/vo_direct_method.cpp)
ament_target_dependencies(vo_direct_method
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2_ros
  cv_bridge
  Eigen3
  message_filters
)
target_link_libraries(vo_direct_method 
  ${OpenCV_LIBS}
  ${Sophus__LIBRARIES}
)

target_compile_features(use_sophus_pr  PUBLIC cxx_std_17)
target_compile_features(trajectory_error_pr PUBLIC cxx_std_17)



include_directories( ${EIGEN3_INCLUDE_DIRS}
)


install(
  DIRECTORY examples launch
  DESTINATION share/${PROJECT_NAME}
)


install(TARGETS 
eigen_matrix_pr 
use_geometry_pr 
plot_trajectory_pr
cordinate_transform_pr
use_sophus_pr
trajectory_error_pr
image_basics_pr
undistort_image_pr
stereo_vision_pr
gauss_newton_pr
ceres_curve_fitting_pr
g2o_curve_fitting_pr
orb_cv_ros2
pose_estimation_ros2
pose_estimation_3d2d
optical_flow
vo_direct_method
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
