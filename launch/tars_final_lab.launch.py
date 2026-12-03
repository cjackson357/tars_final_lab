from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_path', default_value='knn_model.xml'),
        DeclareLaunchArgument('cell_size', default_value='0.40'),

        Node(package='tars_final_lab', executable='classifier_node', name='classifier',
             output='screen',
             parameters=[{'model_path': LaunchConfiguration('model_path')}]),
        Node(package='tars_final_lab', executable='drive_control', name='drive_control',
             output='screen',
             parameters=[{'cell_size': LaunchConfiguration('cell_size')}]),
        Node(package='tars_final_lab', executable='behavior_manager', name='behavior_manager',
             output='screen'),
    ])
