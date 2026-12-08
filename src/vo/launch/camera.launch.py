from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='realsense2_camera',
            executable='realsense2_camera_node',
            name='realsense2_camera_node',
            namespace='camera',
            parameters=[{
                'camera_name': 'd415',
                'enable_color': True,
                'enable_depth': True,
                'enable_infra': False,
                'enable_infra1': False,
                'enable_infra2': False,
                'initial_reset': False,
                'rgb_camera.color_profile': '640x480x30',
                'rgb_camera.color_format': 'RGB8',
                'depth_module.depth_profile': '640x480x30',
                'depth_module.depth_format': 'Z16',

                'align_depth.enable': True,
                'pointcloud.enable': False,
                'depth_module.enable_auto_exposure': True,
                'pointcloud.stream_filter': 2,  # RS2_STREAM_COLOR 
                'pointcloud.stream_index_filter': 0,
                'pointcloud.ordered_pc': False,

                'decimation_filter.enable': False,  
                'spatial_filter.enable': False,     
                'temporal_filter.enable': False,   
                'colorizer.enable': False,
                'accelerate_gpu_with_glsl': True,

                'publish_tf': True,
            }],
        )
    ])