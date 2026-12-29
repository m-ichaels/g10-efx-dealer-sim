cmake_minimum_required(VERSION 3.20)
project(g10core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# build.ps1 passes -DPython_EXECUTABLE=... and -Dpybind11_DIR=<python -m pybind11 --cmakedir>
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(g10core MODULE src/g10core.cpp)
target_include_directories(g10core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
  # /fp:precise and no /arch:AVX2 or /fp:contract: no fused multiply-add and no reassociation, so the arithmetic
  # rounds as the numba loop's does (see the header comment in include/g10/sim.hpp)
  target_compile_options(g10core PRIVATE /O2 /W3 /EHsc /permissive- /Zc:__cplusplus /utf-8 /fp:precise)
  target_compile_definitions(g10core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(g10core PRIVATE -O2 -Wall -Wextra -ffp-contract=off)
endif()

# the module is built in <build dir> and copied next to g10desk/core.py, which imports it as g10desk.g10core
set_target_properties(g10core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                                         RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(G10_COPY_TO "${CMAKE_CURRENT_SOURCE_DIR}/../g10desk" CACHE PATH "folder the built module is copied to ('' to skip)")
if(G10_COPY_TO)
  add_custom_command(TARGET g10core POST_BUILD
                     COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:g10core>" "${G10_COPY_TO}/"
                     COMMENT "copy $<TARGET_FILE_NAME:g10core> to ${G10_COPY_TO}")
endif()
