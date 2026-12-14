cmake_minimum_required(VERSION 3.16)
project(AgentZKFHE_B3_DBCS_CSSC LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(SEAL_INSTALL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/SEAL/install")
list(APPEND CMAKE_PREFIX_PATH "${SEAL_INSTALL_DIR}")
find_package(SEAL 4.1 REQUIRED)

add_executable(bench_static_dp_cssc bench_static_dp_cssc.cpp)
target_link_libraries(bench_static_dp_cssc PRIVATE SEAL::seal)
target_compile_options(bench_static_dp_cssc PRIVATE -O3 -march=native -Wall -Wextra)

add_executable(bench_dynamic_ablation bench_dynamic_ablation.cpp)
target_link_libraries(bench_dynamic_ablation PRIVATE SEAL::seal)
target_compile_options(bench_dynamic_ablation PRIVATE -O3 -march=native -Wall -Wextra)