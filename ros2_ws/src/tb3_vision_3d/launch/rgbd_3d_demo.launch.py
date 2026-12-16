import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory('tb3_vision_3d')
    tb3_gz_dir = get_package_share_directory('turtlebot3_gazebo')
    ros_gz_sim_dir = get_package_share_directory('ros_gz_sim')

    headless = LaunchConfiguration('headless', default='false')

    world_file = os.path.join(pkg_dir, 'worlds', 'demo_3d_world.world')
    model_sdf = os.path.join(pkg_dir, 'models', 'tb3_rgbd', 'model.sdf')
    bridge_cfg = os.path.join(pkg_dir, 'config', 'rgbd_bridge.yaml')
    rviz_cfg = os.path.join(pkg_dir, 'config', 'rgbd_3d_demo.rviz')
    urdf_file = os.path.join(tb3_gz_dir, 'urdf', 'turtlebot3_burger.urdf')

    with open(urdf_file, 'r') as f:
        robot_desc = f.read()

    # 1. Gazebo 物理后端
    gz_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_dir, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': ['-r -s -v2 ', world_file], 'on_exit_shutdown': 'true'}.items(),
    )

    # 2. Gazebo 3D 界面（headless:=true 时不启动）
    gz_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz_sim_dir, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': '-g -v2 ', 'on_exit_shutdown': 'true'}.items(),
        condition=IfCondition(LaunchConfiguration('gui', default='true')),
    )

    # 3. 生成带轻量 RGB-D 深度相机的 TurtleBot3
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'tb3_rgbd', '-file', model_sdf, '-x', '0.0', '-y', '0.0', '-z', '0.01'],
        output='screen',
    )

    # 4. Gazebo <-> ROS 2 桥接器（含 RGB 图像 + 深度图 + 相机内参）
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['--ros-args', '-p', f'config_file:={bridge_cfg}'],
        output='screen',
    )

    # 5. 发布小车 URDF 结构与静态 TF
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'use_sim_time': True, 'robot_description': robot_desc}],
        output='screen',
    )

    # 6. 发布 RGB-D 相机安装外参（base_link -> camera_link -> camera_optical_frame）
    #    注意：camera_optical_frame 旋转 (-pi/2, 0, -pi/2) 把 ROS 前左上系转成 OpenCV 右下前光学系！
    tf_base_to_cam = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--x', '0.06', '--y', '0.0', '--z', '0.11',
                   '--roll', '0.0', '--pitch', '0.0', '--yaw', '0.0',
                   '--frame-id', 'base_link', '--child-frame-id', 'camera_link'],
    )
    tf_cam_to_optical = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--x', '0.0', '--y', '0.0', '--z', '0.0',
                   '--roll', '-1.5707963', '--pitch', '0.0', '--yaw', '-1.5707963',
                   '--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame'],
    )

    # 7. 启动 3D 目标检测节点
    detector_3d = Node(
        package='tb3_vision_3d',
        executable='detector_3d_node',
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    # 8. 启动 RViz2（已预配好 3D 检测框、2D 调试画面和 Transient Local 小车模型）
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('gui', default='true')),
        output='screen',
    )

    set_gz_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH',
        os.path.join(tb3_gz_dir, 'models'),
    )

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Launch Gazebo GUI and RViz2'),
        set_gz_path,
        gz_server,
        gz_client,
        spawn_robot,
        bridge,
        rsp,
        tf_base_to_cam,
        tf_cam_to_optical,
        detector_3d,
        rviz,
    ])
