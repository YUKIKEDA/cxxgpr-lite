# SPDX-License-Identifier: Apache-2.0

find_package(nlohmann_json 3.12 CONFIG REQUIRED)
find_package(OpenMP COMPONENTS CXX)


set(CXXGPR_ACTIVE_BLAS_BACKEND "MKL")
set(CXXGPR_MKL_BUILD_ROOT "")
set(CXXGPR_MKL_DLL_DIR "")

if(UNIX AND NOT APPLE AND NOT DEFINED MKL_THREADING)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR "gomp" IN_LIST OpenMP_CXX_LIB_NAMES)
        set(MKL_THREADING "gnu_thread" CACHE STRING "MKL threading layer")
    else()
        set(MKL_THREADING "intel_thread" CACHE STRING "MKL threading layer")
    endif()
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

set(CXXGPR_WINDOWS_RUNTIME_DLL_DIRS "")
if(DEFINED MKL_ROOT AND NOT "${MKL_ROOT}" STREQUAL "")
    set(CXXGPR_MKL_BUILD_ROOT "${MKL_ROOT}")
    if(WIN32 AND EXISTS "${MKL_ROOT}/bin")
        set(CXXGPR_MKL_DLL_DIR "${MKL_ROOT}/bin")
    endif()
endif()

if(WIN32)
    set(_cxxgpr_dll_candidates "")
    if(DEFINED MKL_ROOT AND NOT "${MKL_ROOT}" STREQUAL "")
        list(APPEND _cxxgpr_dll_candidates
            "${MKL_ROOT}/bin"
            "${MKL_ROOT}/redist/intel64"
            "${MKL_ROOT}/../../compiler/latest/bin"
            "${MKL_ROOT}/../../compiler/latest/windows/redist/intel64_win/compiler"
        )
    endif()
    if(DEFINED VCPKG_INSTALLED_DIR AND NOT "${VCPKG_INSTALLED_DIR}" STREQUAL ""
       AND DEFINED VCPKG_TARGET_TRIPLET AND NOT "${VCPKG_TARGET_TRIPLET}" STREQUAL "")
        list(APPEND _cxxgpr_dll_candidates
            "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/bin"
        )
    endif()
    foreach(_dir IN LISTS _cxxgpr_dll_candidates)
        if(EXISTS "${_dir}")
            get_filename_component(_real_dir "${_dir}" REALPATH)
            list(APPEND CXXGPR_WINDOWS_RUNTIME_DLL_DIRS "${_real_dir}")
        endif()
    endforeach()
    list(REMOVE_DUPLICATES CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
    if("${CXXGPR_MKL_DLL_DIR}" STREQUAL "" AND CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
        list(GET CXXGPR_WINDOWS_RUNTIME_DLL_DIRS 0 CXXGPR_MKL_DLL_DIR)
    endif()
endif()

message(STATUS "cxxgpr BLAS backend: MKL (interface=${MKL_INTERFACE_FULL}, threading=${MKL_THREADING}, root=${MKL_ROOT})")
