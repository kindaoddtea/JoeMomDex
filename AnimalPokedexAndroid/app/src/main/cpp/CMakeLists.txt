cmake_minimum_required(VERSION 3.22.1)

project("pokedex_native")

add_library(
    pokedex_native
    SHARED
    similarity.cpp
)

find_library(log-lib log)

target_compile_options(pokedex_native PRIVATE
    -O3 -ffast-math
    -march=armv8.2-a+fp16+dotprod)

target_link_options(pokedex_native PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384")

target_link_libraries(
    pokedex_native
    ${log-lib}
    c++_static
    c++abi
)



