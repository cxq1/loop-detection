from setuptools import setup, Extension
import numpy

# Adding sources of the project
SOURCES = ["../cpp_utils/cloud/cloud.cpp",
           "grid_subsampling/grid_subsampling.cpp",
           "wrapper.cpp"]

module = Extension(name="grid_subsampling",
                   sources=SOURCES,
                   include_dirs=[numpy.get_include()],
                   extra_compile_args=['-std=c++11'])

setup(ext_modules=[module])
