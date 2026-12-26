from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'tb3_vision_3d'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
        (os.path.join('share', package_name, 'models', 'tb3_rgbd'), glob('models/tb3_rgbd/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ZQM',
    maintainer_email='zqm@example.com',
    description='RGB-D 3D object detection ROS 2 package for TurtleBot3',
    license='MIT',
    entry_points={
        'console_scripts': [
            'detector_3d_node = tb3_vision_3d.detector_3d_node:main',
            'visual_servo_node = tb3_vision_3d.visual_servo_node:main',
        ],
    },
)
