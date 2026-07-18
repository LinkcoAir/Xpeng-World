from setuptools import find_packages, setup
package_name = 'xpworld_tracker'
setup(
    name=package_name, version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='XP World Team', maintainer_email='team@xpworld.dev',
    description='Multi-object tracking for XP World Mini', license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={'console_scripts': ['tracker_node = xpworld_tracker.tracker_node:main']},
)
