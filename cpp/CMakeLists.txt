cmake_minimum_required(VERSION 3.16)
project(mcpricer_native CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(MCPRICER_NATIVE_ARCH "Tune for the build machine's CPU (-march=native)" ON)
option(MCPRICER_FAST_MATH "Allow vectorised exp/log/sin/cos (-ffast-math)" ON)

find_package(Threads REQUIRED)

add_library(mcpricer_engine INTERFACE)
target_include_directories(mcpricer_engine INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mcpricer_engine INTERFACE Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mcpricer_engine INTERFACE -Wall -Wextra)
  if(MCPRICER_NATIVE_ARCH)
    target_compile_options(mcpricer_engine INTERFACE -march=native)
  endif()
  if(MCPRICER_FAST_MATH)
    target_compile_options(mcpricer_engine INTERFACE -ffast-math)
  endif()
endif()

# Shared library used by mcpricer.native (ctypes).
add_library(mcpricer_native SHARED src/capi.cpp)
target_link_libraries(mcpricer_native PRIVATE mcpricer_engine)

add_executable(mcpricer_bench src/bench.cpp)
target_link_libraries(mcpricer_bench PRIVATE mcpricer_engine)
