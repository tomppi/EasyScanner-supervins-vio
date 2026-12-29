cmake_minimum_required(VERSION 3.22)
project(sptflite C CXX)

set(TFLITE_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/arm64-v8a/libtensorflowlite_jni.so)
set(QNN_DELEGATE_LIB ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/arm64-v8a/libQnnTFLiteDelegate.so)

add_library(sptflite SHARED sp_tflite.cpp)
target_include_directories(sptflite PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tflite_headers ${CMAKE_CURRENT_SOURCE_DIR}/qnn_tflite)
target_compile_definitions(sptflite PRIVATE NDEBUG)
target_compile_options(sptflite PRIVATE -O3 -ffast-math -std=c++17)
target_link_libraries(sptflite ${TFLITE_LIB} ${QNN_DELEGATE_LIB} log android dl)

add_library(lgtflite SHARED lg_tflite.cpp)
target_include_directories(lgtflite PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tflite_headers ${CMAKE_CURRENT_SOURCE_DIR}/qnn_tflite)
target_compile_definitions(lgtflite PRIVATE NDEBUG)
target_compile_options(lgtflite PRIVATE -O3 -ffast-math -std=c++17)
target_link_libraries(lgtflite ${TFLITE_LIB} ${QNN_DELEGATE_LIB} log android dl)

set(CMAKE_CXX_STANDARD 17)

# ---------------- SuperVINS VIO (SuperPoint + LightGlue front-end + Ceres sliding-window backend) ----------------
set(SUPERVINS ${CMAKE_CURRENT_SOURCE_DIR}/supervins)
set(THIRDPARTY ${CMAKE_CURRENT_SOURCE_DIR}/openvins/thirdparty)
if(NOT DEFINED CERES_ANDROID_DIR)
  if(DEFINED ENV{CERES_ANDROID_DIR})
    set(CERES_ANDROID_DIR $ENV{CERES_ANDROID_DIR})
  elseif(EXISTS ${THIRDPARTY}/ceres/lib/libceres.a)
    set(CERES_ANDROID_DIR ${THIRDPARTY}/ceres)
  else()
    set(CERES_ANDROID_DIR /root/src/ceres-android-src/install)
  endif()
endif()

file(GLOB SUPERVINS_SRC
  ${SUPERVINS}/estimator/*.cpp
  ${SUPERVINS}/factor/*.cpp
  ${SUPERVINS}/initial/*.cpp
  ${SUPERVINS}/utility/*.cpp
)

# ---------------- PoseLib v2.0.5 (BSD-3-Clause, shared with :splatproto) ----------------
set(POSELIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../splatproto/src/main/cpp/thirdparty/poselib")
add_library(poselib_vio STATIC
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
  "${POSELIB_DIR}/PoseLib/robust/estimators/homography.cc"
)
set_target_properties(poselib_vio PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(poselib_vio PUBLIC "${POSELIB_DIR}" "${THIRDPARTY}")
target_compile_definitions(poselib_vio PUBLIC MAX_STURM_RECURSION_DEPTH_LIMIT=300 COLMAP_SRC_UTIL_ALIGNMENT_H_)
target_compile_definitions(poselib_vio PRIVATE NDEBUG)
target_compile_options(poselib_vio PRIVATE -O3 -fvisibility=hidden -Wno-sign-compare -Wno-unused-parameter -Wno-unused-variable)

add_library(supervins_core STATIC ${SUPERVINS_SRC})
set_target_properties(supervins_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_definitions(supervins_core PRIVATE __ANDROID__ NDEBUG)
target_compile_options(supervins_core PRIVATE
  -O3 -fexceptions -frtti -Wno-unused-parameter
  -include ${SUPERVINS}/estimator/ros_stub.h
)
target_include_directories(supervins_core PRIVATE
  ${SUPERVINS}/estimator
  ${SUPERVINS}/utility
  ${SUPERVINS}/initial
  ${SUPERVINS}/factor
  ${THIRDPARTY}
  ${THIRDPARTY}/Eigen
  ${THIRDPARTY}/opencv_include
  ${CERES_ANDROID_DIR}/include
  ${CERES_ANDROID_DIR}/include/ceres/internal/miniglog
)
target_link_libraries(supervins_core PUBLIC poselib_vio)

# ---------------- Vulkan 1.3 (SPIR-V 1.6) Compute Shaders (VkComputeHub) ----------------
set(VK_GLSLC "${CMAKE_ANDROID_NDK}/shader-tools/linux-x86_64/glslc")
set(VK_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(VK_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${VK_GENERATED_DIR}")
set(VK_EMBED_PY "${CMAKE_CURRENT_SOURCE_DIR}/../../../../splatproto/src/main/cpp/embed_spirv.py")

function(embed_vk_compute_shader name out_var)
  set(spv "${VK_GENERATED_DIR}/${name}.spv")
  set(hdr "${VK_GENERATED_DIR}/${name}_spv.h")
  add_custom_command(
    OUTPUT "${hdr}"
    COMMAND "${VK_GLSLC}" -O --target-env=vulkan1.3 "${VK_SHADER_DIR}/${name}.comp" -o "${spv}"
    COMMAND python3 "${VK_EMBED_PY}" "${spv}" "${hdr}" "${name}_spv"
    DEPENDS "${VK_SHADER_DIR}/${name}.comp" "${VK_EMBED_PY}"
    COMMENT "Compiling and embedding Vulkan 1.3 compute shader ${name}"
    VERBATIM
  )
  set(${out_var} "${hdr}" PARENT_SCOPE)
endfunction()

embed_vk_compute_shader(mnn64_batch MNN64_BATCH_SPV_HDR)
embed_vk_compute_shader(mnn128_batch MNN128_BATCH_SPV_HDR)
embed_vk_compute_shader(zncc_batch ZNCC_BATCH_SPV_HDR)
embed_vk_compute_shader(bilat_q8 BILAT_Q8_SPV_HDR)
embed_vk_compute_shader(stereo_rect_pyr STEREO_RECT_PYR_SPV_HDR)
embed_vk_compute_shader(pyr_down PYR_DOWN_SPV_HDR)
embed_vk_compute_shader(pyr_lk PYR_LK_SPV_HDR)
embed_vk_compute_shader(uw_plane_gate UW_PLANE_GATE_SPV_HDR)
embed_vk_compute_shader(laser_ridge_filter LASER_RIDGE_FILTER_SPV_HDR)
embed_vk_compute_shader(voxel_normals VOXEL_NORMALS_SPV_HDR)
embed_vk_compute_shader(voxel_normals_smooth VOXEL_NORMALS_SMOOTH_SPV_HDR)
add_custom_target(vk_compute_shaders DEPENDS
  "${MNN64_BATCH_SPV_HDR}"
  "${MNN128_BATCH_SPV_HDR}"
  "${ZNCC_BATCH_SPV_HDR}"
  "${BILAT_Q8_SPV_HDR}"
  "${STEREO_RECT_PYR_SPV_HDR}"
  "${PYR_DOWN_SPV_HDR}"
  "${PYR_LK_SPV_HDR}"
  "${UW_PLANE_GATE_SPV_HDR}"
  "${LASER_RIDGE_FILTER_SPV_HDR}"
  "${VOXEL_NORMALS_SPV_HDR}"
  "${VOXEL_NORMALS_SMOOTH_SPV_HDR}"
)

file(GLOB DBOW3_SRC ${CMAKE_CURRENT_SOURCE_DIR}/dbow3/*.cpp)
list(APPEND DBOW3_SRC ${CMAKE_CURRENT_SOURCE_DIR}/dbow3/quicklz.c)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/dbow3/quicklz.c PROPERTIES LANGUAGE C)

add_library(supervins_jni SHARED
  ${DBOW3_SRC}
  ${CMAKE_CURRENT_SOURCE_DIR}/supervins_frontend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_stereo_pipeline.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_backend_worker.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_pose_interpolator.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_offline_ba_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_tuning_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vio_system_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/loop_db_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/tag_tracker_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/stereo_laser_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/rig_calib_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/raco_tflite.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/offline_raco_aliked_lg.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/fastsam_tflite.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/vk_compute_hub.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/flight_log.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/native_live_pipeline_jni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/native_laser_sweep_loop_closer.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/native_laser_plane_solvers.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/native_laser_exporter.cpp
)
add_dependencies(supervins_jni vk_compute_shaders)
set_target_properties(supervins_jni PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_compile_definitions(supervins_jni PRIVATE __ANDROID__ NDEBUG)
target_compile_options(supervins_jni PRIVATE
  -O3 -Wno-unused-parameter
  $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>
  $<$<COMPILE_LANGUAGE:CXX>:-frtti>
  $<$<COMPILE_LANGUAGE:CXX>:-include>
  $<$<COMPILE_LANGUAGE:CXX>:${SUPERVINS}/estimator/ros_stub.h>
)
target_include_directories(supervins_jni PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${VK_GENERATED_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/tflite_headers
  ${CMAKE_CURRENT_SOURCE_DIR}/qnn_tflite
  ${CMAKE_CURRENT_SOURCE_DIR}/dbow3
  ${SUPERVINS}
  ${SUPERVINS}/estimator
  ${SUPERVINS}/utility
  ${SUPERVINS}/initial
  ${SUPERVINS}/factor
  ${THIRDPARTY}
  ${THIRDPARTY}/Eigen
  ${THIRDPARTY}/opencv_include
  ${CERES_ANDROID_DIR}/include
  ${CERES_ANDROID_DIR}/include/ceres/internal/miniglog
)

add_library(ceres_android STATIC IMPORTED)
set_target_properties(ceres_android PROPERTIES IMPORTED_LOCATION ${CERES_ANDROID_DIR}/lib/libceres.a)

add_library(lib_opencv SHARED IMPORTED)
set_target_properties(lib_opencv PROPERTIES IMPORTED_LOCATION ${THIRDPARTY}/opencv_lib/arm64-v8a/libopencv_vio4.so)

target_link_libraries(supervins_jni
  supervins_core
  lib_opencv
  ceres_android
  sptflite
  lgtflite
  ${TFLITE_LIB}
  ${QNN_DELEGATE_LIB}
  vulkan
  log
  android
  dl
)

# ---------------- Off-heap native TSDF + Marching Cubes + Direct GPU VBO upload ----------------
add_library(livemesh_jni SHARED live_tsdf_jni.cpp)
target_compile_definitions(livemesh_jni PRIVATE NDEBUG)
target_compile_options(livemesh_jni PRIVATE -O3 -std=c++17)
target_link_libraries(livemesh_jni GLESv3 log android)

# ---------------- Native Screened Poisson Surface Reconstruction + Density Trimming ----------------
add_library(poisson_jni SHARED poisson_jni.cpp)
target_include_directories(poisson_jni PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(poisson_jni PRIVATE __ANDROID__ NDEBUG)
target_compile_options(poisson_jni PRIVATE -O3 -std=c++17 -fexceptions -frtti -Wno-unused-parameter -Wno-sign-compare)
target_link_libraries(poisson_jni log android dl)

# ---------------- Qualcomm AI Hub CREStereo stereo depth (TFLite + QNN HTP NPU) ----------------
add_library(crestereotflite SHARED crestereo_tflite.cpp)
target_compile_definitions(crestereotflite PRIVATE NDEBUG)
target_include_directories(crestereotflite PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/tflite_headers
  ${CMAKE_CURRENT_SOURCE_DIR}/qnn_tflite
  ${THIRDPARTY}/opencv_include
)
target_compile_options(crestereotflite PRIVATE -O3 -std=c++17)
target_link_libraries(crestereotflite ${TFLITE_LIB} ${QNN_DELEGATE_LIB} lib_opencv log android dl)

# ---------------- Post-Processing Laser Stripe Segmentation CNN (TFLite + QNN HTP HMX NPU) ----------------
add_library(lasercnntflite SHARED laser_cnn_tflite.cpp)
target_compile_definitions(lasercnntflite PRIVATE NDEBUG)
target_include_directories(lasercnntflite PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/tflite_headers
  ${CMAKE_CURRENT_SOURCE_DIR}/qnn_tflite
)
target_compile_options(lasercnntflite PRIVATE -O3 -std=c++17)
target_link_libraries(lasercnntflite ${TFLITE_LIB} ${QNN_DELEGATE_LIB} log android dl)
