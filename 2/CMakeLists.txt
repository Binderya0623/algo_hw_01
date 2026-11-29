cmake_minimum_required(VERSION 3.12)
project(lipton_tarjan_separator CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT MSVC)
  add_compile_options(-Wall -Wextra)
endif()

add_library(lt STATIC src/planar.cpp src/separator.cpp src/generators.cpp src/planarity.cpp)
target_include_directories(lt PUBLIC src)

add_executable(lt_bench src/bench.cpp)
target_link_libraries(lt_bench lt)
add_executable(lt_separator src/lt_separator.cpp)
target_link_libraries(lt_separator lt)
add_executable(test_separator tests/test_separator.cpp)
target_link_libraries(test_separator lt)

enable_testing()
add_test(NAME separator COMMAND test_separator 200)
