cmake_minimum_required(VERSION 3.16)
project(AgentZKFHE_B2_NoiseScheme2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SEAL_INSTALL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/SEAL/install")
list(APPEND CMAKE_PREFIX_PATH "${SEAL_INSTALL_DIR}")
find_package(SEAL 4.1 REQUIRED)

add_executable(bench_noise_scheme2 bench_noise_scheme2.cpp)
target_link_libraries(bench_noise_scheme2 PRIVATE SEAL::seal)
target_compile_options(bench_noise_scheme2 PRIVATE -O3 -march=native -Wall -Wextra)