#!/usr/bin/env python3

from catkin_pkg.python_setup import generate_distutils_setup
from setuptools import setup


setup(**generate_distutils_setup(
    packages=["zhihang_target_fusion"],
    package_dir={"": "src"},
))
