cmake_minimum_required(VERSION 3.14)
project(polyfit_cpp)

set(CMAKE_CXX_STANDARD 17)

# Find Python3 first
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Set pybind11 to use FindPython
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)

pybind11_add_module(polyfit_cpp polyfit.cpp)

target_link_libraries(polyfit_cpp PRIVATE Eigen3::Eigen)
