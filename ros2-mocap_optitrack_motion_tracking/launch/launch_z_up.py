#Launch file when in the data streaming pane the Up Axis option is set to "Z up"
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import LogInfo, ExecuteProcess
import os
from datetime import datetime
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    log_level = "info"
    
    # 创建日志文件路径（带时间戳）
    log_dir = os.path.join(os.getcwd(), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'mocap_optitrack_{timestamp}.log')
    
    ld = LaunchDescription()
    
    # 添加日志信息
    ld.add_action(LogInfo(msg=f'日志将保存到: {log_file}'))
    
    #Create the NatNet client node
    config = os.path.join(
        get_package_share_directory('mocap_optitrack_client'),
        'config',
        'natnetclient.yaml'
    )

    # 使用 ExecuteProcess 运行节点并重定向输出（使用 tee 同时输出到屏幕和文件）
    natnet_client = ExecuteProcess(
        cmd=[
            'bash', '-c',
            f'ros2 run mocap_optitrack_client mocap_optitrack_client '
            f'--ros-args --params-file {config} --log-level {log_level} '
        ],
        output='screen',
        shell=False
    )
#Create the world to base client
    # config = os.path.join(
    #     get_package_share_directory('mocap_optitrack_w2b'),
    #     'config',
    #     'world_to_base_z_up.yaml'
    # )
    # world_to_base = Node(
    #     package='mocap_optitrack_w2b',
    #     executable='mocap_optitrack_w2b',
    #     name='world_to_base',
    #     parameters = [config],
    #     arguments=['--ros-args', '--log-level', log_level]
    # )
    # #Create the inverse kinematics node
    # config = os.path.join(
    #     get_package_share_directory('mocap_optitrack_inv_kin'),
    #     'config',
    #     'inverse_kinematics.yaml'
    # )
    # inverse_kinematics = Node(
    #     package='mocap_optitrack_inv_kin',
    #     executable='mocap_optitrack_inv_kin',
    #     name='inverse_kinematics',
    #     parameters = [config],
    #     arguments=['--ros-args', '--log-level', log_level]
    # )
    #Add the nodes to the launch description and return it
    ld.add_action(natnet_client)
    # ld.add_action(world_to_base)
    # ld.add_action(inverse_kinematics)
    return ld