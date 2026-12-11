# pocketsplat-android — JNI bridge + Android Vulkan 1.3 host over splatcore/splatrender.
cmake_minimum_required(VERSION 3.22)
project(pocketsplat-android LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(POCKETSPLAT_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(POCKETSPLAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(POCKETSPLAT_BUILD_PALETTEBENCH OFF CACHE BOOL "" FORCE)
set(POCKETSPLAT_BUILD_RENDER ON CACHE BOOL "" FORCE)
set(POCKETSPLAT_BUILD_DESKTOP OFF CACHE BOOL "" FORCE)
get_filename_component(POCKETSPLAT_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../upstream ABSOLUTE)
add_subdirectory(${POCKETSPLAT_ROOT} pocketsplat)

add_library(pocketsplat SHARED
    android_host.cpp
    jni_bridge.cpp)
target_link_libraries(pocketsplat PRIVATE
    splatrender splatcore glm::glm
    android log
    pocketsplat_warnings)
