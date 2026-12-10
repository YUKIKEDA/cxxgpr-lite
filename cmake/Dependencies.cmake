# SPDX-License-Identifier: Apache-2.0

find_package(nlohmann_json 3.12 CONFIG REQUIRED)
find_package(OpenMP COMPONENTS CXX)

if(CXXGPR_BUILD_TESTS OR CXXGPR_BUILD_CANARY)
    find_package(Eigen3 5.0 CONFIG REQUIRED)
    add_library(cxxgpr_eigen INTERFACE)
    add_library(cxxgpr::eigen ALIAS cxxgpr_eigen)
    target_link_libraries(cxxgpr_eigen INTERFACE Eigen3::Eigen)
    target_compile_definitions(cxxgpr_eigen INTERFACE
        EIGEN_MPL2_ONLY
        EIGEN_DONT_PARALLELIZE
    )
endif()

set(CXXGPR_ACTIVE_BLAS_BACKEND "MKL")
set(CXXGPR_BLAS_TARGET "")
set(CXXGPR_MKL_BUILD_ROOT "")
set(CXXGPR_MKL_DLL_DIR "")

if(UNIX AND NOT APPLE AND NOT DEFINED MKL_THREADING)
    set(MKL_THREADING "intel_thread" CACHE STRING "MKL threading layer")
endif()
if(NOT DEFINED MKL_INTERFACE_FULL)
    set(MKL_INTERFACE_FULL "intel_lp64" CACHE STRING "MKL interface layer")
endif()

# Prefer MKL on CMAKE_PREFIX_PATH (e.g., vcpkg's intel-mkl port) when MKL_ROOT
# was not explicitly passed by the caller; fall back to MKLROOT / standard
# oneAPI installation paths otherwise.
if(NOT DEFINED MKL_ROOT OR "${MKL_ROOT}" STREQUAL "")
    find_package(MKL CONFIG QUIET)
endif()

if(NOT MKL_FOUND)
    if(NOT DEFINED MKL_ROOT AND DEFINED ENV{MKLROOT} AND NOT "$ENV{MKLROOT}" STREQUAL "")
        set(MKL_ROOT "$ENV{MKLROOT}" CACHE PATH "Intel oneMKL root directory")
    elseif(NOT DEFINED MKL_ROOT AND WIN32 AND EXISTS "C:/Program Files (x86)/Intel/oneAPI/mkl/latest")
        set(MKL_ROOT "C:/Program Files (x86)/Intel/oneAPI/mkl/latest" CACHE PATH "Intel oneMKL root directory")
    elseif(NOT DEFINED MKL_ROOT AND UNIX AND NOT APPLE AND EXISTS "/opt/intel/oneapi/mkl/latest")
        set(MKL_ROOT "/opt/intel/oneapi/mkl/latest" CACHE PATH "Intel oneMKL root directory")
    endif()
    find_package(MKL CONFIG REQUIRED)
endif()

set(CXXGPR_BLAS_TARGET "MKL::MKL")
if(DEFINED MKL_ROOT AND NOT "${MKL_ROOT}" STREQUAL "")
    set(CXXGPR_MKL_BUILD_ROOT "${MKL_ROOT}")
    if(WIN32 AND EXISTS "${MKL_ROOT}/bin")
        set(CXXGPR_MKL_DLL_DIR "${MKL_ROOT}/bin")
    endif()
endif()

message(STATUS "cxxgpr BLAS backend: MKL (interface=${MKL_INTERFACE_FULL}, root=${MKL_ROOT})")
