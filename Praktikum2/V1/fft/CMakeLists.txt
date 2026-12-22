cmake_minimum_required(VERSION 3.16)
project(PP_FFT VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

# All sources under src/ except main.cpp form an OBJECT library, so that statically
# registered backends are never dropped by the linker.
file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
list(REMOVE_ITEM CORE_SOURCES ${CMAKE_SOURCE_DIR}/src/main.cpp)
add_library(fftcore OBJECT ${CORE_SOURCES})
target_include_directories(fftcore PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party)

string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
target_compile_definitions(fftcore PUBLIC
  FFTAPP_VERSION="${PROJECT_VERSION}"
  FFTAPP_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
  FFTAPP_FLAGS="${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}"
  FFTAPP_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

# The generator must be bit-reproducible: never contract a*b+c into FMA there.
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/generator.cpp ${CMAKE_SOURCE_DIR}/src/rng.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")

# OpenMP is required (the *_omp backends and the thread count in meta.json/CSV use it).
find_package(OpenMP REQUIRED)
target_link_libraries(fftcore PUBLIC OpenMP::OpenMP_CXX)

add_executable(fftapp ${CMAKE_SOURCE_DIR}/src/main.cpp)
target_link_libraries(fftapp PRIVATE fftcore)

enable_testing()
file(GLOB TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/test_*.cpp)
foreach(t ${TEST_SOURCES})
  get_filename_component(tname ${t} NAME_WE)
  add_executable(${tname} ${t})
  target_link_libraries(${tname} PRIVATE fftcore)
  target_include_directories(${tname} PRIVATE ${CMAKE_SOURCE_DIR}/tests)
  add_test(NAME ${tname} COMMAND ${tname} WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
endforeach()
