# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.25)
cmake_policy(SET CMP0141 NEW)

project(cxxgpr
    VERSION 0.4.0
    DESCRIPTION "Exact Gaussian Process Regression library in C++23"
    LANGUAGES C CXX)

set(CXXGPR_VERSION "${PROJECT_VERSION}")
set(CXXGPR_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
file(MAKE_DIRECTORY "${CXXGPR_GENERATED_INCLUDE_DIR}/cxxgpr")

include(CTest)
include(GNUInstallDirs)
option(CXXGPR_BUILD_TESTS "Build cxxgpr unit and verification tests" ${PROJECT_IS_TOP_LEVEL})
option(CXXGPR_BUILD_CANARY "Build numeric canary executable" ${PROJECT_IS_TOP_LEVEL})
option(CXXGPR_BUILD_BENCHMARKS "Build Google Benchmark targets" OFF)
option(CXXGPR_BUILD_EXAMPLES "Build the documentation example programs under docs/examples" OFF)
option(CXXGPR_INSTALL "Generate CMake install targets for cxxgpr" ${PROJECT_IS_TOP_LEVEL})

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerPolicy)
include(ProjectOptions)
include(Dependencies)
include(AllocationAudit)

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_config.hpp.in"
    "${CXXGPR_GENERATED_INCLUDE_DIR}/cxxgpr/build_config.hpp"
    @ONLY
)

add_custom_target(cxxgpr_git_revision
    BYPRODUCTS "${CXXGPR_GENERATED_INCLUDE_DIR}/cxxgpr/git_revision.hpp"
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
        "-DOUTPUT=${CXXGPR_GENERATED_INCLUDE_DIR}/cxxgpr/git_revision.hpp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GitRevision.cmake"
    COMMENT "Updating cxxgpr git revision metadata"
    VERBATIM
)

# Dedicated x86-64 AVX-512 translation unit for runtime CPUID+XGETBV dispatch.
# Built in a separate OBJECT library without /arch:AVX2 (avoiding MSVC D9025)
# and kept free of shared C++ templates to eliminate COMDAT folding hazards.
set(CXXGPR_AVX512_OBJECTS "")
if(CXXGPR_ARCH_KEY STREQUAL "x64")
    add_library(cxxgpr_avx512 OBJECT
        src/kernel/simd_avx512.cpp
    )
    target_compile_features(cxxgpr_avx512 PRIVATE cxx_std_23)
    target_include_directories(cxxgpr_avx512 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    if(MSVC)
        target_compile_options(cxxgpr_avx512 PRIVATE
            /W4
            /WX
            /permissive-
            /utf-8
            /EHsc
            /fp:precise
            /arch:AVX512
        )
    else()
        target_compile_options(cxxgpr_avx512 PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Werror
            -Wconversion
            -Wsign-conversion
            -fno-fast-math
            -ffp-contract=off
            -mavx512f
            -mavx512dq
            -mavx512vl
            -mfma
            $<$<CXX_COMPILER_ID:Clang>:-Wno-defaulted-function-deleted>
        )
    endif()
    set(CXXGPR_AVX512_OBJECTS $<TARGET_OBJECTS:cxxgpr_avx512>)
endif()

# Public headers under include/cxxgpr/ stay free of nlohmann/json and OpenMP.
add_library(cxxgpr STATIC
    src/core/build_info.cpp
    src/core/checked.cpp
    src/core/error.cpp
    src/core/interval.cpp
    src/core/likelihood.cpp
    src/core/rng.cpp
    src/gpr/distance_predict.cpp
    src/gpr/distance_train.cpp
    src/gpr/gpr_engine.cpp
    src/kernel/compiled.cpp
    src/kernel/distance_compiled.cpp
    src/kernel/distance_spec.cpp
    src/kernel/distance_store.cpp
    src/kernel/distance_cache.cpp
    src/kernel/exp.cpp
    src/kernel/leaf_eval_cross.cpp
    src/kernel/leaf_eval_rfp.cpp
    src/kernel/leaf_params.cpp
    src/kernel/leaves.cpp
    src/kernel/spec.cpp
    src/linalg/blas_backend.cpp
    src/linalg/parallel.cpp
    src/linalg/rfp.cpp
    src/optimizer/bounds.cpp
    src/optimizer/fixed.cpp
    src/optimizer/fsa.cpp
    src/optimizer/nelder_mead.cpp
    src/persist/config_json.cpp
    src/persist/config_json_kernel.cpp
    src/persist/config_json_optimizer.cpp
    src/persist/config_json_transform.cpp
    src/persist/persist.cpp
    src/persist/persist_distance.cpp
    src/persist/safetensors.cpp
    src/persist/save_id.cpp
    src/precision/refine.cpp
    src/transform/columnwise.cpp
    src/transform/input.cpp
    src/transform/pipeline.cpp
    src/transform/target.cpp
    src/workspace/buffers.cpp
    src/workspace/inference.cpp
    src/workspace/leaf_cache.cpp
    src/workspace/mll.cpp
    ${CXXGPR_AVX512_OBJECTS}
)
add_library(cxxgpr::cxxgpr ALIAS cxxgpr)
add_dependencies(cxxgpr cxxgpr_git_revision)
cxxgpr_configure_target(cxxgpr)

# Public headers under include/cxxgpr/ are UTF-8 encoded; propagate /utf-8 to
# MSVC consumers so non-UTF-8 system locales (e.g., CP932) parse them cleanly.
target_compile_options(cxxgpr
    PUBLIC
        $<$<CXX_COMPILER_ID:MSVC>:/utf-8>
)

target_include_directories(cxxgpr
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CXXGPR_GENERATED_INCLUDE_DIR}
)

target_compile_definitions(cxxgpr
    PRIVATE
        CXXGPR_HAS_MKL=1
)

target_link_libraries(cxxgpr
    PRIVATE
        nlohmann_json::nlohmann_json
)
if(NOT "${CXXGPR_BLAS_TARGET}" STREQUAL "")
    target_link_libraries(cxxgpr PRIVATE "${CXXGPR_BLAS_TARGET}")
endif()
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(cxxgpr PRIVATE OpenMP::OpenMP_CXX)
endif()

if(CXXGPR_BUILD_CANARY)
    add_executable(cxxgpr_numeric_canary qa/numeric_canary/main.cpp)
    cxxgpr_configure_target(cxxgpr_numeric_canary)
    target_link_libraries(cxxgpr_numeric_canary PRIVATE cxxgpr)
endif()

if(CXXGPR_BUILD_TESTS AND BUILD_TESTING)
    add_subdirectory(tests)
endif()

if(CXXGPR_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(CXXGPR_BUILD_EXAMPLES)
    add_subdirectory(docs/examples)
endif()

if(CXXGPR_INSTALL)
    include(CMakePackageConfigHelpers)

    install(TARGETS cxxgpr
        EXPORT cxxgprTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/cxxgpr"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )

    install(EXPORT cxxgprTargets
        FILE cxxgprTargets.cmake
        NAMESPACE cxxgpr::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cxxgpr"
    )

    set(CXXGPR_HAS_OPENMP OFF)
    if(TARGET OpenMP::OpenMP_CXX)
        set(CXXGPR_HAS_OPENMP ON)
    endif()

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cxxgprConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/cxxgprConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cxxgpr"
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/cxxgprConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMinorVersion
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/cxxgprConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/cxxgprConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cxxgpr"
    )

    install(FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
        "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/cxxgpr"
    )
endif()
