from setuptools import find_packages, setup
package_name = 'xpworld_cloud'
setup(
    name=package_name, version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='XP World Team', maintainer_email='team@xpworld.dev',
    description='Cloud sync for XP World Mini', license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ota_agent = xpworld_cloud.ota_agent:main',
            'cloud_uploader = xpworld_cloud.cloud_uploader:main',
        ],
    },
)
