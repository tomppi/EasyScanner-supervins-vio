cmake_minimum_required(VERSION 3.22)
# OpenCV's Prefab package (libopencv_java4) is built against the shared C++ runtime.
set(ANDROID_STL c++_shared)
project(splatcore CXX C)

set(CMAKE_CXX_STANDARD 17)

# Compile GLSL to SPIR-V with the NDK's glslc, then embed it as a C array.
set(GLSLC "${CMAKE_ANDROID_NDK}/shader-tools/linux-x86_64/glslc")
set(SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GENERATED_DIR}")

set(EMBED_PY "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.py")

function(embed_shader name out_var)
    set(spv "${GENERATED_DIR}/${name}.spv")
    set(hdr "${GENERATED_DIR}/${name}_spv.h")
    add_custom_command(
        OUTPUT "${hdr}"
        COMMAND "${GLSLC}" -O --target-env=vulkan1.3 -I"${SHADER_DIR}" "${SHADER_DIR}/${name}.comp" -o "${spv}"
        COMMAND python3 "${EMBED_PY}" "${spv}" "${hdr}" "${name}_spv"
        DEPENDS "${SHADER_DIR}/${name}.comp" "${SHADER_DIR}/shared_camera.glsl" "${EMBED_PY}"
        COMMENT "Compiling and embedding Vulkan 1.3 shader ${name}"
        VERBATIM
    )
    set(${out_var} "${hdr}" PARENT_SCOPE)
endfunction()

embed_shader(smoke SMOKE_HDR)
embed_shader(splat_clear SPLAT_CLEAR_HDR)
embed_shader(splat_project SPLAT_PROJECT_HDR)
embed_shader(splat_sort SPLAT_SORT_HDR)
embed_shader(splat_composite SPLAT_COMPOSITE_HDR)
embed_shader(splat_train_forward SPLAT_TRAIN_FORWARD_HDR)
embed_shader(splat_train_backward SPLAT_TRAIN_BACKWARD_HDR)
embed_shader(splat_adam SPLAT_ADAM_HDR)
embed_shader(splat_cam_adam SPLAT_CAM_ADAM_HDR)
embed_shader(resplat_flash_sdpa RESPLAT_FLASH_SDPA_HDR)
embed_shader(resplat_gsplat_raster RESPLAT_GSPLAT_RASTER_HDR)

add_custom_target(shaders DEPENDS
    "${SMOKE_HDR}" "${SPLAT_CLEAR_HDR}" "${SPLAT_PROJECT_HDR}" "${SPLAT_SORT_HDR}" "${SPLAT_COMPOSITE_HDR}"
    "${SPLAT_TRAIN_FORWARD_HDR}" "${SPLAT_TRAIN_BACKWARD_HDR}" "${SPLAT_ADAM_HDR}" "${SPLAT_CAM_ADAM_HDR}"
    "${RESPLAT_FLASH_SDPA_HDR}" "${RESPLAT_GSPLAT_RASTER_HDR}")

add_custom_target(resplat_shaders DEPENDS
    "${RESPLAT_FLASH_SDPA_HDR}" "${RESPLAT_GSPLAT_RASTER_HDR}")

# ---------------------------------------------------------------------------
# Vendored Parallax SfM core (GPL-3.0-or-later). OpenCV comes from the AAR's
# Prefab package; the JNI bridge above is ours.
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED CONFIG)

set(EASYSCAN_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../easyscanapp/src/main/cpp")
set(EASYSCAN_JNILIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../easyscanapp/src/main/jniLibs/arm64-v8a")
set(EIGEN3_INCLUDE_DIR "${EASYSCAN_CPP_DIR}/openvins/thirdparty")

# ---------------------------------------------------------------------------
# Vendored PoseLib v2.0.5 (BSD-3-Clause, Eigen-only LO-RANSAC & minimal solvers).
# Replaces OpenCV RANSAC in Parallax for two-view relative pose, homography, and PnP.
# ---------------------------------------------------------------------------
set(POSELIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/poselib")
add_library(poselib STATIC
    "${POSELIB_DIR}/PoseLib/solvers/gp3p.cc"
    "${POSELIB_DIR}/PoseLib/solvers/gp4ps.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p1p2ll.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p2p1ll.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p2p2pl.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p3ll.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p3p.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p3p_lambdatwist.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p4pf.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p5lp_radial.cc"
    "${POSELIB_DIR}/PoseLib/solvers/p6lp.cc"
    "${POSELIB_DIR}/PoseLib/solvers/ugp2p.cc"
    "${POSELIB_DIR}/PoseLib/solvers/ugp3ps.cc"
    "${POSELIB_DIR}/PoseLib/solvers/up1p2pl.cc"
    "${POSELIB_DIR}/PoseLib/solvers/up2p.cc"
    "${POSELIB_DIR}/PoseLib/solvers/up1p1ll.cc"
    "${POSELIB_DIR}/PoseLib/solvers/up4pl.cc"
    "${POSELIB_DIR}/PoseLib/solvers/ugp4pl.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_upright_3pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_upright_planar_2pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_upright_planar_3pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_8pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_5pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_7pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/relpose_6pt_focal.cc"
    "${POSELIB_DIR}/PoseLib/solvers/gen_relpose_upright_4pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/gen_relpose_5p1pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/gen_relpose_6pt.cc"
    "${POSELIB_DIR}/PoseLib/solvers/homography_4pt.cc"
    "${POSELIB_DIR}/PoseLib/misc/qep.cc"
    "${POSELIB_DIR}/PoseLib/misc/univariate.cc"
    "${POSELIB_DIR}/PoseLib/misc/essential.cc"
    "${POSELIB_DIR}/PoseLib/misc/re3q3.cc"
    "${POSELIB_DIR}/PoseLib/misc/colmap_models.cc"
    "${POSELIB_DIR}/PoseLib/misc/decompositions.cc"
    "${POSELIB_DIR}/PoseLib/robust.cc"
    "${POSELIB_DIR}/PoseLib/robust/ransac.cc"
    "${POSELIB_DIR}/PoseLib/robust/bundle.cc"
    "${POSELIB_DIR}/PoseLib/robust/utils.cc"
    "${POSELIB_DIR}/PoseLib/robust/sampling.cc"
    "${POSELIB_DIR}/PoseLib/robust/estimators/absolute_pose.cc"
    "${POSELIB_DIR}/PoseLib/robust/estimators/relative_pose.cc"
    "${POSELIB_DIR}/PoseLib/robust/estimators/hybrid_pose.cc"
    "${POSELIB_DIR}/PoseLib/robust/estimators/homography.cc")
target_include_directories(poselib PUBLIC "${POSELIB_DIR}" "${EIGEN3_INCLUDE_DIR}")
target_compile_definitions(poselib PUBLIC MAX_STURM_RECURSION_DEPTH_LIMIT=300 COLMAP_SRC_UTIL_ALIGNMENT_H_)
target_compile_options(poselib PRIVATE -O3 -fvisibility=hidden -Wno-sign-compare -Wno-unused-parameter -Wno-unused-variable)

add_library(parallaxcore SHARED
    live.cpp
    probe.cpp
    jni_bridge.cpp
    parallax/core/features.cpp
    parallax/core/geometry.cpp
    parallax/core/ba.cpp
    parallax/core/sfm.cpp
    parallax/core/diffmvs.cpp
    parallax/core/dense.cpp
    parallax/core/io.cpp
    resplat/resplat_engine.cpp
    resplat/resplat_vulkan.cpp)
add_dependencies(parallaxcore resplat_shaders)
target_include_directories(parallaxcore PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/parallax"
    "${CMAKE_CURRENT_SOURCE_DIR}/parallax/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/resplat"
    "${GENERATED_DIR}"
    "${EASYSCAN_CPP_DIR}/tflite_headers"
    "${EASYSCAN_CPP_DIR}/qnn_tflite")
target_compile_options(parallaxcore PRIVATE -O3 -fvisibility=hidden -Wno-unused-parameter)
target_link_libraries(parallaxcore
    poselib
    OpenCV::opencv_java4
    "${EASYSCAN_JNILIBS_DIR}/libtensorflowlite_jni.so"
    "${EASYSCAN_JNILIBS_DIR}/libQnnTFLiteDelegate.so"
    vulkan android log jnigraphics dl)

