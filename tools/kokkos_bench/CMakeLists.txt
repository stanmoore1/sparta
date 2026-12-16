# Kernel-launch micro benchmark for the split Kokkos move, see README
cmake_minimum_required(VERSION 3.16)
project(sparta_kokkos_bench CXX)
find_package(Kokkos REQUIRED)
add_executable(launch_latency launch_latency.cpp)
target_link_libraries(launch_latency Kokkos::kokkos)
