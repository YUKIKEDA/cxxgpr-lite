# SPDX-License-Identifier: Apache-2.0
function(cxxgpr_configure_target target)
    cmake_parse_arguments(ARG "" "X86_ISA" "" ${ARGN})
    get_target_property(_target_type ${target} TYPE)
    if(_target_type STREQUAL "OBJECT_LIBRARY")
        target_compile_features(${target} PRIVATE cxx_std_23)
    else()
        target_compile_features(${target} PUBLIC cxx_std_23)
    endif()
    target_compile_definitions(${target} PRIVATE
        CXXGPR_BUILD_CONFIGURATION="$<CONFIG>"
    )
    set(_x86_isa "${CXXGPR_X86_ISA}")
    if(DEFINED ARG_X86_ISA AND NOT "${ARG_X86_ISA}" STREQUAL "")
        set(_x86_isa "${ARG_X86_ISA}")
    endif()
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4
            /WX
            /permissive-
            /utf-8
            /EHsc
            /fp:precise
            /bigobj
        )
        if(CXXGPR_ARCH_KEY STREQUAL "x64")
            if(_x86_isa STREQUAL "AVX512")
                target_compile_options(${target} PRIVATE /arch:AVX512)
            elseif(_x86_isa STREQUAL "AVX2")
                target_compile_options(${target} PRIVATE /arch:AVX2)
            endif()
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Werror
            -Wconversion
            -Wsign-conversion
            -fno-fast-math
            -ffp-contract=off
            $<$<CXX_COMPILER_ID:Clang>:-Wno-defaulted-function-deleted>
        )
        if(CXXGPR_ARCH_KEY STREQUAL "x64")
            if(_x86_isa STREQUAL "AVX512")
                target_compile_options(${target} PRIVATE -mavx512f -mavx512dq -mavx512vl -mfma)
            elseif(_x86_isa STREQUAL "AVX2")
                target_compile_options(${target} PRIVATE -mavx2 -mfma)
            endif()
        endif()
    endif()
endfunction()
