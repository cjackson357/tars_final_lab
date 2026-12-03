import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'tars_final_lab'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
	(os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
	(os.path.join('share', package_name, 'models'), glob('models/*.xml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cam',
    maintainer_email='cjackson357',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
		'behavior_manager=tars_final_lab.behavior_manager:main',
		'drive_control=tars_final_lab.drive_control:main',
		'classifier_node=tars_final_lab.classifier_node:main',
        ],
    },
)
