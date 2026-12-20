# SPDX-License-Identifier: Apache-2.0
# Example programs included verbatim by the user documentation (docs/ja).
#
# Two ways to build:
#   1. In-tree:     cmake ... -DCXXGPR_BUILD_EXAMPLES=ON   (top-level project, registers CTest tests)
#   2. Stand-alone: cmake -S docs/examples -B <dir> -DCMAKE_PREFIX_PATH=<install prefix>
#      (consumes the installed package exactly like a user project would)
if(NOT PROJECT_NAME STREQUAL "cxxgpr")
    cmake_minimum_required(VERSION 3.25)
    project(cxxgpr_examples LANGUAGES CXX)
    if(MSVC AND NOT DEFINED CMAKE_CXX23_STANDARD_COMPILE_OPTION)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("/std:c++23" _cxxgpr_examples_has_std_cxx23)
        if(_cxxgpr_examples_has_std_cxx23)
            set(CMAKE_CXX23_STANDARD_COMPILE_OPTION "/std:c++23")
            set(CMAKE_CXX23_EXTENSION_COMPILE_OPTION "/std:c++23")
        else()
            set(CMAKE_CXX23_STANDARD_COMPILE_OPTION "/std:c++23preview")
            set(CMAKE_CXX23_EXTENSION_COMPILE_OPTION "/std:c++23preview")
        endif()
    endif()
    include(CTest)
    find_package(cxxgpr CONFIG REQUIRED)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)

    if(WIN32 AND NOT CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
        set(_cxxgpr_example_dll_candidates "")
        if(DEFINED MKL_ROOT AND NOT "${MKL_ROOT}" STREQUAL "")
            list(APPEND _cxxgpr_example_dll_candidates
                "${MKL_ROOT}/bin"
                "${MKL_ROOT}/redist/intel64"
                "${MKL_ROOT}/../../compiler/latest/bin"
                "${MKL_ROOT}/../../compiler/latest/windows/redist/intel64_win/compiler"
            )
        endif()
        set(_cxxgpr_example_prefixes ${CMAKE_PREFIX_PATH})
        if(DEFINED ENV{CMAKE_PREFIX_PATH} AND NOT "$ENV{CMAKE_PREFIX_PATH}" STREQUAL "")
            file(TO_CMAKE_PATH "$ENV{CMAKE_PREFIX_PATH}" _cxxgpr_env_prefixes)
            list(APPEND _cxxgpr_example_prefixes ${_cxxgpr_env_prefixes})
        endif()
        foreach(_prefix IN LISTS _cxxgpr_example_prefixes)
            if(NOT "${_prefix}" STREQUAL "")
                list(APPEND _cxxgpr_example_dll_candidates "${_prefix}/bin")
            endif()
        endforeach()
        foreach(_dir IN LISTS _cxxgpr_example_dll_candidates)
            if(EXISTS "${_dir}")
                get_filename_component(_real_dir "${_dir}" REALPATH)
                list(APPEND CXXGPR_WINDOWS_RUNTIME_DLL_DIRS "${_real_dir}")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
    endif()
endif()

# Every docs/examples/*.cpp becomes one executable and one CTest test that must exit with status 0.
file(GLOB CXXGPR_EXAMPLE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
foreach(_src IN LISTS CXXGPR_EXAMPLE_SOURCES)
    get_filename_component(_name "${_src}" NAME_WE)
    add_executable(cxxgpr_example_${_name} "${_src}")
    set_target_properties(cxxgpr_example_${_name} PROPERTIES OUTPUT_NAME "${_name}")
    target_compile_features(cxxgpr_example_${_name} PRIVATE cxx_std_23)
    target_link_libraries(cxxgpr_example_${_name} PRIVATE cxxgpr::cxxgpr)
    if(MSVC)
        target_compile_options(cxxgpr_example_${_name} PRIVATE /W4 /WX /permissive- /utf-8 /EHsc)
    else()
        target_compile_options(cxxgpr_example_${_name} PRIVATE -Wall -Wextra -Wpedantic -Werror $<$<CXX_COMPILER_ID:Clang>:-Wno-defaulted-function-deleted>)
    endif()
    add_test(NAME example.${_name} COMMAND $<TARGET_FILE:cxxgpr_example_${_name}>)
    set_tests_properties(example.${_name} PROPERTIES LABELS "integration;examples" TIMEOUT 120
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    if(WIN32 AND CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
        foreach(_dll_dir IN LISTS CXXGPR_WINDOWS_RUNTIME_DLL_DIRS)
            set_property(TEST example.${_name} APPEND PROPERTY
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_dll_dir}"
            )
        endforeach()
    endif()
endforeach()
