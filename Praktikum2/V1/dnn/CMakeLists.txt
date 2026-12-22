cmake_minimum_required(VERSION 3.16)
project(DNN LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenMP REQUIRED)


# Both implementations are built side by side:
#   src/include          (sequential version, students' starting point) -> build/DNN_app,     libDNN.{so,a}
#   src_omp/include_omp  (OpenMP version)                                -> build/DNN_app_omp, libDNN_omp.{so,a}
# dnn_add_variant(<suffix>): suffix '' selects src/include, otherwise src_<suffix>/include_<suffix>.
function(dnn_add_variant suffix)
    if(suffix STREQUAL "")
        set(src "src")
        set(inc "include")
        set(sfx "")
    else()
        set(src "src_${suffix}")
        set(inc "include_${suffix}")
        set(sfx "_${suffix}")
    endif()

    set(libsrc
            ${src}/lib/activation/Sigmoid.cpp
            ${src}/lib/activation/ScaledSigmoid.cpp
            ${src}/lib/activation/ReLU.cpp
            ${src}/lib/activation/LeakyReLU.cpp
            ${src}/lib/loss/BinaryCrossEntropy.cpp
            ${src}/lib/Layer.cpp
            ${src}/lib/Network.cpp
            ${src}/lib/MathUtils.cpp
            ${src}/lib/IOUtils.cpp
    )

    add_library(dnn_objlib${sfx} OBJECT ${libsrc})
    target_link_libraries(dnn_objlib${sfx} PUBLIC OpenMP::OpenMP_CXX)
    set_target_properties(dnn_objlib${sfx} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(dnn_objlib${sfx} PUBLIC ${inc}/lib)

    add_library(DNN_so${sfx} SHARED)
    set_target_properties(DNN_so${sfx} PROPERTIES OUTPUT_NAME "DNN${sfx}")
    target_link_libraries(DNN_so${sfx} PUBLIC dnn_objlib${sfx})

    add_library(DNN_a${sfx} STATIC)
    set_target_properties(DNN_a${sfx} PROPERTIES OUTPUT_NAME "DNN${sfx}")
    target_link_libraries(DNN_a${sfx} PUBLIC dnn_objlib${sfx})

    add_executable(DNN_app${sfx} ${src}/app/main.cpp)
    target_link_libraries(DNN_app${sfx} PRIVATE DNN_so${sfx})
endfunction()

dnn_add_variant("")
dnn_add_variant("omp")

# Implementation the tests check: '' (src/include) or 'omp' (src_omp/include_omp).
# E.g. cmake -DDNN_VARIANT=omp ..
set(DNN_VARIANT "" CACHE STRING "Suffix of the implementation under test: '' (src) or 'omp'")
if(DNN_VARIANT STREQUAL "")
    set(DNN_SRC "src")
    set(DNN_INC "include")
else()
    set(DNN_SRC "src_${DNN_VARIANT}")
    set(DNN_INC "include_${DNN_VARIANT}")
endif()

# ---- Tests ----
# Implementation under test (directories containing lib/ and app/ resp. lib/).
set(DNN_TEST_SRC_DIR "${PROJECT_SOURCE_DIR}/${DNN_SRC}" CACHE PATH "Source directory of the implementation under test")
set(DNN_TEST_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/${DNN_INC}" CACHE PATH "Include directory of the implementation under test")

enable_testing()

# Compilation / interface check: `cmake --build build --target test_compilation` or `ctest -L interface`.
add_subdirectory(tests/compilation)

# Unit tests against the reference implementation: configure with -DDNN_BUILD_TESTS=ON.
option(DNN_BUILD_TESTS "Build the unit tests (fetches googletest)" OFF)
if(DNN_BUILD_TESTS)
    add_subdirectory(tests)
endif()
