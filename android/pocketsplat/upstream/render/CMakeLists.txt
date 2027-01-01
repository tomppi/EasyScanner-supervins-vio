# splatrender — Vulkan 1.3 renderer library (vkutil layer + splat pipeline)
add_library(splatrender STATIC
    src/conformance.cpp
    src/conformance_probe.cpp
    src/palette_assigner.cpp
    src/radix_sort.cpp
    src/splat_renderer.cpp
    src/vk_buffer.cpp
    src/vk_context.cpp
    src/vk_descriptors.cpp
    src/vk_frame.cpp
    src/vk_pipeline.cpp
    src/vk_swapchain.cpp
    src/vk_timer.cpp
    src/vma_impl.cpp)
pocketsplat_embed_shaders(splatrender
    shaders/splat_chunk_cull.comp
    shaders/splat_prepare_indirect.comp
    shaders/splat_preprocess.comp
    shaders/splat_preprocess16.comp
    shaders/splat_reproject.comp
    shaders/splat_pick.comp
    shaders/splat_sorted_copy.comp
    shaders/splat.vert
    shaders/splat.frag
    shaders/point_cloud.vert
    shaders/point_cloud.frag
    shaders/point_pick.comp
    shaders/radix_upsweep.comp
    shaders/radix_upsweep16.comp
    shaders/radix_spine.comp
    shaders/radix_downsweep.comp
    shaders/radix_downsweep16.comp
    shaders/radix_downsweep_mask.comp
    shaders/radix_downsweep_staged.comp
    shaders/palette_assign.comp
    shaders/palette_assign_tiled.comp
    shaders/palette_assign_vec4.comp
    shaders/palette_assign_lanes.comp
    shaders/palette_assign_fast.comp
    shaders/subgroup_probe.comp)

target_include_directories(splatrender PUBLIC include)
target_compile_definitions(splatrender PUBLIC VK_NO_PROTOTYPES)
target_link_libraries(splatrender
    PUBLIC splatcore volk vk-bootstrap::vk-bootstrap GPUOpen::VulkanMemoryAllocator
    PRIVATE pocketsplat_warnings glm::glm)

if(NOT ANDROID)
    # Standalone sort correctness test + benchmark (ADR-0004). Needs a GPU; registered with ctest so
    # sort changes cannot merge silently on the dev machine.
    add_executable(sortbench sortbench/main.cpp)
    target_link_libraries(sortbench PRIVATE splatrender pocketsplat_warnings)
    if(POCKETSPLAT_BUILD_TESTS)
        add_test(NAME sortbench_correctness COMMAND sortbench --validation --iters 3)
        add_test(NAME sortbench_correctness_staged COMMAND sortbench --validation --iters 3 --scatter staged)
    endif()
    # SH1 palette assignment on the GPU against the CPU kernel (Phase 10): identity self-test (ctest,
    # needs a GPU - CI excludes ^gpu_) and timing of the final assignment / e-means training.
    add_executable(palettegpu palettegpu/main.cpp)
    target_link_libraries(palettegpu PRIVATE splatrender pocketsplat_warnings)
    if(POCKETSPLAT_BUILD_TESTS)
        add_test(NAME gpu_palette_assign_identity COMMAND palettegpu --self-test --validation)
    endif()
    # Cross-vendor conformance probe (Phase 12): splatrender::run_probe as a headless executable.
    add_executable(pocketsplat-probe probe/main.cpp)
    target_link_libraries(pocketsplat-probe PRIVATE splatrender pocketsplat_warnings)
    if(POCKETSPLAT_BUILD_TESTS)
        # Synthetic scenes only (no test data): sort variants, subgroup probe, chiral gate, renders.
        add_test(NAME gpu_conformance_probe
            COMMAND pocketsplat-probe --validation --sizes 100000,1000000 --out ${CMAKE_BINARY_DIR}/probe)
    endif()
endif()
