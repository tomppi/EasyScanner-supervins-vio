# GLSL -> SPIR-V at build time via glslangValidator or Android NDK glslc, embedded as C++ headers
# defining `k_<name>_spv[]`. No runtime shader compilation.
function(pocketsplat_embed_shaders TARGET)
    find_program(POCKETSPLAT_GLSLANG glslangValidator
        HINTS ENV VULKAN_SDK
        PATH_SUFFIXES Bin bin)
    set(POCKETSPLAT_GLSLC "")
    if(NOT POCKETSPLAT_GLSLANG)
        if(CMAKE_ANDROID_NDK)
            set(_ndk_glslc "${CMAKE_ANDROID_NDK}/shader-tools/linux-x86_64/glslc")
            if(EXISTS "${_ndk_glslc}")
                set(POCKETSPLAT_GLSLC "${_ndk_glslc}")
            endif()
        endif()
        if(NOT POCKETSPLAT_GLSLC)
            find_program(POCKETSPLAT_GLSLC glslc HINTS ENV VULKAN_SDK PATH_SUFFIXES Bin bin REQUIRED)
        endif()
    endif()
    set(_embed_py "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/embed_spv_header.py")
    set(_out_dir ${CMAKE_CURRENT_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${_out_dir})
    foreach(_shader IN LISTS ARGN)
        get_filename_component(_name ${_shader} NAME)
        string(REPLACE "." "_" _ident ${_name})
        set(_header ${_out_dir}/${_ident}.spv.h)
        if(POCKETSPLAT_GLSLANG)
            add_custom_command(
                OUTPUT ${_header}
                COMMAND ${POCKETSPLAT_GLSLANG} -V --target-env vulkan1.3 --quiet
                        --vn k_${_ident}_spv -o ${_header} ${CMAKE_CURRENT_SOURCE_DIR}/${_shader}
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${_shader}
                COMMENT "GLSL -> SPIR-V (glslang): ${_name}")
        else()
            set(_spv ${_out_dir}/${_ident}.spv)
            add_custom_command(
                OUTPUT ${_header}
                COMMAND ${POCKETSPLAT_GLSLC} --target-env=vulkan1.3 -O
                        ${CMAKE_CURRENT_SOURCE_DIR}/${_shader} -o ${_spv}
                COMMAND python3 ${_embed_py} ${_spv} ${_header} k_${_ident}_spv
                DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${_shader} ${_embed_py}
                COMMENT "GLSL -> SPIR-V (glslc): ${_name}")
        endif()
        target_sources(${TARGET} PRIVATE ${_header})
    endforeach()
    target_include_directories(${TARGET} PRIVATE ${_out_dir})
endfunction()
