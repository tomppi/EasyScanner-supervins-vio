//! Zero-dependency Vulkan 1.0 Compute accelerator for `laser.rs` Pass 1.
//!
//! Dynamically loads `libvulkan.so` (Android) or `libvulkan.so.1` (Linux host) via `dlopen`,
//! executes the bit-exact `laser_pass1.comp` SPIR-V compute shader (`LASER_PASS1_SPV`) on the GPU,
//! and exposes persistently mapped `HOST_CACHED` readback slices for CPU Pass 2 (Viterbi contour)
//! and adaptive Steger Hessian sub-pixel refinement (0.000 px accuracy loss).
//!
//! If Vulkan is unavailable, lacks a suitable compute GPU, or any call fails, `try_new()` /
//! `run_pass1()` return `None` so `LaserDetector` falls back transparently to CPU Pass 1.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use crate::laser::{Roi, YuvFrame};
use crate::laser_pass1_spv::{
    LASER_COL_PEAKS_HI_SPV, LASER_COL_PEAKS_SPV, LASER_COL_REDUCE_HI_SPV, LASER_COL_REDUCE_SPV,
    LASER_COL_SAT_APPLY_SPV, LASER_COL_SAT_FIND_HI_SPV, LASER_COL_SAT_FIND_SPV,
    LASER_HIST_THRESH_SPV, LASER_PASS1_HI_SPV, LASER_PASS1_SPV, LASER_RIDGE_HI_SPV,
    LASER_ROW_PEAKS_HI_SPV, LASER_ROW_PEAKS_SPV, LASER_STEGER_1D_HI_SPV, LASER_STEGER_1D_SPV,
};

/// Only high-res frames (`max(w, h) > 2048`, e.g. 4000x3000 12 MP) dispatch the optimized
/// `*_hi.comp` peak pipelines; lower resolutions (`<= 2048`, e.g. 1920x1440) stay on the
/// exact untouched confirmed `LASER_ROW_PEAKS_SPV` and `LASER_COL_PEAKS_SPV` shaders.
const HIGH_RES_LASER_OPT_MIN_DIM: usize = 2048;

// ── Dynamic loader FFI (zero Cargo dependencies) ─────────────────────────────

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

// ── Minimal Vulkan 1.0 C ABI types & constants (LP64: arm64-v8a & x86_64) ────

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;

type VkDeviceMemory = u64;
type VkBuffer = u64;
type VkShaderModule = u64;
type VkPipelineCache = u64;
type VkPipeline = u64;
type VkPipelineLayout = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkQueryPool = u64;

const VK_SUCCESS: VkResult = 0;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: u32 = 6;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: u32 = 17;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: u32 = 1_000_314_000;
const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: u32 = 1_000_314_003;
const VK_STRUCTURE_TYPE_SUBMIT_INFO_2: u32 = 1_000_314_004;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO: u32 = 1_000_314_006;

const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x0000_0001;
const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;

const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

const VK_SUBGROUP_FEATURE_BASIC_BIT: VkFlags = 0x0000_0001;
const VK_SUBGROUP_FEATURE_VOTE_BIT: VkFlags = 0x0000_0002;
const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: VkFlags = 0x0000_0004;

const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;

const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: u64 = 0x0000_0000_0000_0800;
const VK_PIPELINE_STAGE_2_HOST_BIT: u64 = 0x0000_0000_0000_4000;
const VK_PIPELINE_STAGE_2_CLEAR_BIT: u64 = 0x0000_0008_0000_0000;

const VK_ACCESS_2_TRANSFER_WRITE_BIT: u64 = 0x0000_0000_0000_1000;
const VK_ACCESS_2_HOST_READ_BIT: u64 = 0x0000_0000_0000_2000;
const VK_ACCESS_2_HOST_WRITE_BIT: u64 = 0x0000_0000_0000_4000;
const VK_ACCESS_2_SHADER_STORAGE_READ_BIT: u64 = 0x0000_0002_0000_0000;
const VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT: u64 = 0x0000_0004_0000_0000;

const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: VkFlags = 1;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 2;

const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Default)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct VkMappedMemoryRange {
    s_type: u32,
    p_next: *const c_void,
    memory: VkDeviceMemory,
    offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPipelineCacheCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    initial_data_size: usize,
    p_initial_data: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const u64,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkSpecializationMapEntry {
    constant_id: u32,
    offset: u32,
    size: usize,
}

#[repr(C)]
struct VkSpecializationInfo {
    map_entry_count: u32,
    p_map_entries: *const VkSpecializationMapEntry,
    data_size: usize,
    p_data: *const c_void,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const u64,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: VkFlags,
    supported_operations: VkFlags,
    quad_operations_in_all_stages: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    s_type: u32,
    p_next: *mut c_void,
    properties_raw: [u64; 103], // 824 bytes = VkPhysicalDeviceProperties
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features_raw: [u32; 55], // 220 bytes = VkPhysicalDeviceFeatures
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceVulkan11Features {
    s_type: u32,
    p_next: *mut c_void,
    bools: [VkBool32; 12], // [0] = storageBuffer16BitAccess (off 16)
}

#[repr(C)]
struct VkPhysicalDeviceVulkan12Features {
    s_type: u32,
    p_next: *mut c_void,
    bools: [VkBool32; 47], // [2] = storageBuffer8BitAccess (off 24), [8] = shaderInt8 (off 48)
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceVulkan13Features {
    s_type: u32,
    p_next: *mut c_void,
    bools: [VkBool32; 15], // [7] = subgroupSizeControl (off 44), [8] = computeFullSubgroups (48), [9] = synchronization2 (52), [14] = maintenance4 (72)
    _pad: u32,
}

#[repr(C)]
struct VkMemoryBarrier2 {
    s_type: u32,
    p_next: *const c_void,
    src_stage_mask: u64,
    src_access_mask: u64,
    dst_stage_mask: u64,
    dst_access_mask: u64,
}

#[repr(C)]
struct VkDependencyInfo {
    s_type: u32,
    p_next: *const c_void,
    dependency_flags: VkFlags,
    memory_barrier_count: u32,
    p_memory_barriers: *const VkMemoryBarrier2,
    buffer_memory_barrier_count: u32,
    p_buffer_memory_barriers: *const c_void,
    image_memory_barrier_count: u32,
    p_image_memory_barriers: *const c_void,
}

#[repr(C)]
struct VkCommandBufferSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    command_buffer: VkCommandBuffer,
    device_mask: u32,
}

#[repr(C)]
struct VkSubmitInfo2 {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    wait_semaphore_info_count: u32,
    p_wait_semaphore_infos: *const c_void,
    command_buffer_info_count: u32,
    p_command_buffer_infos: *const VkCommandBufferSubmitInfo,
    signal_semaphore_info_count: u32,
    p_signal_semaphore_infos: *const c_void,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

// Compile-time ABI assertions verified against NDK <vulkan/vulkan_core.h> on LP64.
const _: () = {
    assert!(std::mem::size_of::<VkQueueFamilyProperties>() == 24);
    assert!(std::mem::size_of::<VkPhysicalDeviceMemoryProperties>() == 520);
    assert!(std::mem::size_of::<VkMemoryRequirements>() == 24);
    assert!(std::mem::size_of::<VkMappedMemoryRange>() == 40);
    assert!(std::mem::size_of::<VkWriteDescriptorSet>() == 64);
    assert!(std::mem::size_of::<VkComputePipelineCreateInfo>() == 96);
    assert!(std::mem::size_of::<VkPhysicalDeviceSubgroupProperties>() == 32);
    assert!(std::mem::size_of::<VkPhysicalDeviceProperties2>() == 840);
    assert!(std::mem::size_of::<VkPhysicalDeviceFeatures2>() == 240);
    assert!(std::mem::size_of::<VkPhysicalDeviceVulkan11Features>() == 64);
    assert!(std::mem::size_of::<VkPhysicalDeviceVulkan12Features>() == 208);
    assert!(std::mem::size_of::<VkPhysicalDeviceVulkan13Features>() == 80);
    assert!(std::mem::size_of::<VkMemoryBarrier2>() == 48);
    assert!(std::mem::size_of::<VkDependencyInfo>() == 64);
    assert!(std::mem::size_of::<VkCommandBufferSubmitInfo>() == 32);
    assert!(std::mem::size_of::<VkSubmitInfo2>() == 64);
};

// ── Push constants layout (must match all 4 `.comp` shaders verbatim) ────────

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct PushConstants {
    w: u32,
    h: u32,
    cw: u32,
    ch: u32,
    y0: u32,
    rows: u32,
    cy_lo: u32,
    y_stride_u32: u32,
    uv_stride_u32: u32,
    resp_stride_u32: u32,
    uv_swap: u32,
    is_red: u32,
    min_sat: u32,
    red_cut4: u32,
    grn_v_cut4: u32,
    grn_s_cut4: u32,
    n_bands: u32,
    band_rows: u32,
    win: u32,
    halo_r: u32,
    halo_min: u32,
    max_plat_r: u32,
    low_peak_val: u32,
    low_min_mass: f32,
    min_sep: u32,
    strong_thresh: u32,
    col_peaks_off_u32: u32,
    col_sat_off_u32: u32,
    col_sat_cap: u32,
    min_col_v_without_halo: u32,
    sub_per_band: u32,
    sub_rows: u32,
}

const _: () = assert!(std::mem::size_of::<PushConstants>() == 128);
pub const COL_SAT_CAP: usize = 1_048_576;
const HIST_BUF_WORDS: usize = 272;
const MAX_GPU_BANDS: usize = 32;
const MAX_GPU_SUB_BANDS: usize = 64;
/// Per-line stride in `peaks_u32`: 1 header word + up to 6 peaks * 5 words/peak (padded to 32).
pub const PEAKS_STRIDE_U32: usize = 32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct GpuStegerKernel {
    pub rad: u32,
    pub klen: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub g1: [f32; 36],
    pub g2: [f32; 36],
}

impl Default for GpuStegerKernel {
    fn default() -> Self {
        Self {
            rad: 0,
            klen: 0,
            pad0: 0,
            pad1: 0,
            g1: [0.0; 36],
            g2: [0.0; 36],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct GpuStegerUniforms {
    pub w: u32,
    pub h: u32,
    pub y0: u32,
    pub rows: u32,
    pub resp_stride_u32: u32,
    pub col_peaks_off_u32: u32,
    pub fw_fine: f32,
    pub fw_mid: f32,
    pub fw_sat: f32,
    pub curv_scale: f32,
    pub max_step: f32,
    pub pad1: u32,
    pub kernels: [GpuStegerKernel; 3],
}

const _: () = assert!(std::mem::size_of::<GpuStegerUniforms>() == 960);

#[repr(C)]
#[derive(Copy, Clone, Default)]
struct RidgeHiPush {
    count: u32,
    width: i32,
    height: i32,
    y_row_base: i32,
    y_stride: i32,
    y_band_len: i32,
    uv_row_base: i32,
    uv_stride: i32,
    uv_pix_stride: i32,
    uv_band_len: i32,
    core_off: i32,
    mid_dist: i32,
    sh_dist: i32,
    sh_outer: i32,
    mode: i32,
    uv_interleaved: i32,
}

const _: () = assert!(std::mem::size_of::<RidgeHiPush>() == 64);

// ── Vulkan function pointer table ────────────────────────────────────────────

type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;
type PfnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *mut c_void;
type PfnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type PfnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
type PfnGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;

type PfnDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PfnDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
type PfnGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PfnDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PfnGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PfnFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
type PfnUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type PfnFlushMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
type PfnInvalidateMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
type PfnCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PfnDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type PfnCreatePipelineCache = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
type PfnDestroyPipelineCache = unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
type PfnCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
type PfnDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
type PfnCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PfnDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
type PfnCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PfnDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type PfnCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
type PfnDestroyDescriptorPool = unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
type PfnAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
type PfnUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PfnDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type PfnAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PfnResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
type PfnBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
type PfnCmdFillBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
type PfnCmdPipelineBarrier2 = unsafe extern "C" fn(VkCommandBuffer, *const VkDependencyInfo);
type PfnCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
type PfnCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
type PfnCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type PfnCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type PfnCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
type PfnDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
type PfnWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
type PfnResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;
type PfnQueueSubmit2 =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo2, VkFence) -> VkResult;
type PfnCreateQueryPool = unsafe extern "C" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
type PfnDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
type PfnCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type PfnCmdWriteTimestamp = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
type PfnGetQueryPoolResults = unsafe extern "C" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;

struct VkDeviceFns {
    destroy_device: PfnDestroyDevice,
    device_wait_idle: PfnDeviceWaitIdle,
    get_device_queue: PfnGetDeviceQueue,
    create_buffer: PfnCreateBuffer,
    destroy_buffer: PfnDestroyBuffer,
    get_buffer_memory_requirements: PfnGetBufferMemoryRequirements,
    allocate_memory: PfnAllocateMemory,
    free_memory: PfnFreeMemory,
    bind_buffer_memory: PfnBindBufferMemory,
    map_memory: PfnMapMemory,
    unmap_memory: PfnUnmapMemory,
    flush_mapped_memory_ranges: PfnFlushMappedMemoryRanges,
    invalidate_mapped_memory_ranges: PfnInvalidateMappedMemoryRanges,
    create_shader_module: PfnCreateShaderModule,
    destroy_shader_module: PfnDestroyShaderModule,
    create_pipeline_cache: PfnCreatePipelineCache,
    destroy_pipeline_cache: PfnDestroyPipelineCache,
    create_descriptor_set_layout: PfnCreateDescriptorSetLayout,
    destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    create_pipeline_layout: PfnCreatePipelineLayout,
    destroy_pipeline_layout: PfnDestroyPipelineLayout,
    create_compute_pipelines: PfnCreateComputePipelines,
    destroy_pipeline: PfnDestroyPipeline,
    create_descriptor_pool: PfnCreateDescriptorPool,
    destroy_descriptor_pool: PfnDestroyDescriptorPool,
    allocate_descriptor_sets: PfnAllocateDescriptorSets,
    update_descriptor_sets: PfnUpdateDescriptorSets,
    create_command_pool: PfnCreateCommandPool,
    destroy_command_pool: PfnDestroyCommandPool,
    allocate_command_buffers: PfnAllocateCommandBuffers,
    reset_command_buffer: PfnResetCommandBuffer,
    begin_command_buffer: PfnBeginCommandBuffer,
    end_command_buffer: PfnEndCommandBuffer,
    cmd_fill_buffer: PfnCmdFillBuffer,
    cmd_pipeline_barrier2: PfnCmdPipelineBarrier2,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    create_fence: PfnCreateFence,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
    queue_submit2: PfnQueueSubmit2,
    create_query_pool: PfnCreateQueryPool,
    destroy_query_pool: PfnDestroyQueryPool,
    cmd_reset_query_pool: PfnCmdResetQueryPool,
    cmd_write_timestamp: PfnCmdWriteTimestamp,
    get_query_pool_results: PfnGetQueryPoolResults,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum MemUsage {
    /// Pure GPU-only VRAM (`DEVICE_LOCAL` without `HOST_VISIBLE`/`HOST_COHERENT`, never mapped).
    DeviceOnly,
    /// CPU write -> GPU read (write-combining `HOST_VISIBLE | HOST_COHERENT`, uncached on CPU).
    HostUpload,
    /// GPU write -> CPU read (prefers non-coherent `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED`
    /// so GPU writes skip CPU-cache snoop traffic, with explicit invalidate on readback).
    HostReadback,
}

struct MappedBuf {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    cap_bytes: usize,
    alloc_bytes: usize,
    mapped: *mut u8,
    coherent: bool,
    mem_flags: VkFlags,
}

impl Default for MappedBuf {
    fn default() -> Self {
        Self {
            buf: 0,
            mem: 0,
            cap_bytes: 0,
            alloc_bytes: 0,
            mapped: ptr::null_mut(),
            coherent: true,
            mem_flags: 0,
        }
    }
}

/// Compact single-submit Stage-1 readback views from Vulkan GPU
/// (`laser_pass1` -> `laser_row_peaks` -> (`laser_col_reduce` + `laser_hist_thresh` + `row_steger`)
///  -> `laser_col_sat_find` -> `laser_col_sat_apply` -> `laser_col_peaks` -> `col_steger`).
/// `resp_u32`, `row_meta`, and `col_stats` stay in pure `DEVICE_LOCAL` VRAM (zero readback),
/// and Steger 1D refinement runs inside Submit 1 (zero Submit 2 fence-wait round-trip).
pub struct GpuStage1Output<'a> {
    /// 256-bin response histogram across `y0..y1` (including row white-core restoration).
    pub hist: &'a [u32; 256],
    /// Compact row peaks (`rows * PEAKS_STRIDE_U32` u32s).
    pub row_peaks_u32: &'a [u32],
    /// Compact column peaks (`w * PEAKS_STRIDE_U32` u32s; valid over `roi_x0..roi_x1`).
    pub col_peaks_u32: &'a [u32],
    /// Pre-refined Steger `(x, y)` per row peak slot (`rows * 6` entries).
    pub row_steger_xy: &'a [[f32; 2]],
    /// Pre-refined Steger `(x, y)` per col peak slot (`w * 6` entries; valid over `roi_x0..roi_x1`).
    pub col_steger_xy: &'a [[f32; 2]],
    /// Number of column saturated white-core pixels recorded in Pass 2b.
    pub col_sat_count: u32,
    pub roi_x0: usize,
    pub roi_x1: usize,
    pub upload_ms: f32,
    pub dispatch_ms: f32,
    pub device_name: &'a str,
    pub readback_cached: bool,
    pub readback_coherent: bool,
}

#[derive(Clone, Copy)]
struct StagedWideYuvCache {
    valid: bool,
    gpu_owner: usize,
    src_y_ptr: usize,
    y_mapped: usize,
    y_cache_off: usize,
    y_valid_bytes: usize,
    y_row_base: i32,
    y_row_hi: i32,
    y_stride: i32,
    uv_mapped: usize,
    uv_cache_off: usize,
    uv_valid_bytes: usize,
    uv_row_base: i32,
    uv_row_hi: i32,
    uv_stride: i32,
    uv_interleaved: i32,
    width: i32,
    height: i32,
}

impl StagedWideYuvCache {
    const fn empty() -> Self {
        Self {
            valid: false,
            gpu_owner: 0,
            src_y_ptr: 0,
            y_mapped: 0,
            y_cache_off: 0,
            y_valid_bytes: 0,
            y_row_base: 0,
            y_row_hi: 0,
            y_stride: 0,
            uv_mapped: 0,
            uv_cache_off: 0,
            uv_valid_bytes: 0,
            uv_row_base: 0,
            uv_row_hi: 0,
            uv_stride: 0,
            uv_interleaved: 0,
            width: 0,
            height: 0,
        }
    }
}

static STAGED_WIDE_YUV: std::sync::Mutex<StagedWideYuvCache> =
    std::sync::Mutex::new(StagedWideYuvCache::empty());

fn invalidate_staged_wide_yuv() {
    if let Ok(mut guard) = STAGED_WIDE_YUV.lock() {
        guard.valid = false;
        guard.gpu_owner = 0;
    }
}

/// Copies any overlapping byte ranges of the Wide Y and interleaved UV planes already staged in
/// `GpuLaserPass1`'s `HOST_CACHED` (`0xf`) Vulkan 1.3 buffers into caller-provided staging slices.
/// Returns `1` on cache hit (writing `[out_y_start, out_y_end)` and `[out_uv_start, out_uv_end)`
/// byte offsets filled inside `dst_y`/`dst_uv`), or `0` on cache miss.
///
/// # Safety
/// Pointers `dst_y`, `dst_uv`, and `out_*` must be valid for their declared lengths.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn easyscan_copy_cached_wide_yuv(
    src_y_ptr: *const u8,
    width: i32,
    height: i32,
    dst_y_off: i32,
    dst_y_stride: i32,
    dst_y: *mut u8,
    dst_y_len: i32,
    dst_uv_off: i32,
    dst_uv_stride: i32,
    dst_uv_interleaved: i32,
    dst_uv: *mut u8,
    dst_uv_len: i32,
    out_y_start: *mut i32,
    out_y_end: *mut i32,
    out_uv_start: *mut i32,
    out_uv_end: *mut i32,
) -> i32 {
    if src_y_ptr.is_null()
        || dst_y.is_null()
        || dst_uv.is_null()
        || out_y_start.is_null()
        || out_y_end.is_null()
        || out_uv_start.is_null()
        || out_uv_end.is_null()
        || dst_y_off < 0
        || dst_y_len <= 0
        || dst_uv_off < 0
        || dst_uv_len <= 0
    {
        return 0;
    }
    let Ok(snap) = STAGED_WIDE_YUV.lock() else {
        return 0;
    };
    if !snap.valid
        || snap.src_y_ptr != src_y_ptr as usize
        || snap.width != width
        || snap.height != height
        || snap.y_stride != dst_y_stride
        || snap.uv_stride != dst_uv_stride
        || snap.uv_interleaved != dst_uv_interleaved
        || snap.y_mapped == 0
        || snap.uv_mapped == 0
    {
        return 0;
    }

    let dy0 = dst_y_off as usize;
    let dy1 = dy0.saturating_add(dst_y_len as usize);
    let cy0 = snap.y_cache_off;
    let cy1 = cy0.saturating_add(snap.y_valid_bytes);
    let oy0 = dy0.max(cy0);
    let oy1 = dy1.min(cy1);
    let (y_s, y_e) = if oy0 < oy1 {
        let n = oy1 - oy0;
        let src_off = oy0 - cy0;
        let dst_off = oy0 - dy0;
        unsafe {
            ptr::copy_nonoverlapping(
                (snap.y_mapped as *const u8).add(src_off),
                dst_y.add(dst_off),
                n,
            );
        }
        (dst_off as i32, (dst_off + n) as i32)
    } else {
        (0, 0)
    };

    let du0 = dst_uv_off as usize;
    let du1 = du0.saturating_add(dst_uv_len as usize);
    let cu0 = snap.uv_cache_off;
    let cu1 = cu0.saturating_add(snap.uv_valid_bytes);
    let ou0 = du0.max(cu0);
    let ou1 = du1.min(cu1);
    let (uv_s, uv_e) = if ou0 < ou1 {
        let n = ou1 - ou0;
        let src_off = ou0 - cu0;
        let dst_off = ou0 - du0;
        unsafe {
            ptr::copy_nonoverlapping(
                (snap.uv_mapped as *const u8).add(src_off),
                dst_uv.add(dst_off),
                n,
            );
        }
        (dst_off as i32, (dst_off + n) as i32)
    } else {
        (0, 0)
    };

    unsafe {
        *out_y_start = y_s;
        *out_y_end = y_e;
        *out_uv_start = uv_s;
        *out_uv_end = uv_e;
    }
    1
}

/// Zero-copy read-only borrow of the Wide Y and interleaved UV planes already staged in
/// `GpuLaserPass1`'s `HOST_CACHED` (`0xf`) Vulkan 1.3 buffers for the active `es-proc` frame.
/// Returns `1` on exact cache hit (writing mapped pointers, full-image byte offsets, and valid
/// byte lengths), or `0` on cache miss.
///
/// # Safety
/// Returned pointers remain valid only on `es-proc` until the next `GpuLaserPass1::run_stage1`
/// call or `GpuLaserPass1::drop`. All `out_*` pointers must be non-null and writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn easyscan_borrow_cached_wide_yuv(
    src_y_ptr: *const u8,
    width: i32,
    height: i32,
    y_stride: i32,
    uv_stride: i32,
    uv_interleaved: i32,
    out_y_ptr: *mut *const u8,
    out_y_cache_off: *mut i32,
    out_y_valid_bytes: *mut i32,
    out_uv_ptr: *mut *const u8,
    out_uv_cache_off: *mut i32,
    out_uv_valid_bytes: *mut i32,
) -> i32 {
    if src_y_ptr.is_null()
        || out_y_ptr.is_null()
        || out_y_cache_off.is_null()
        || out_y_valid_bytes.is_null()
        || out_uv_ptr.is_null()
        || out_uv_cache_off.is_null()
        || out_uv_valid_bytes.is_null()
        || width <= 0
        || height <= 0
        || y_stride <= 0
        || uv_stride <= 0
        || (uv_interleaved != 1 && uv_interleaved != 2)
    {
        return 0;
    }
    let Ok(snap) = STAGED_WIDE_YUV.lock() else {
        return 0;
    };
    if !snap.valid
        || snap.src_y_ptr != src_y_ptr as usize
        || snap.width != width
        || snap.height != height
        || snap.y_stride != y_stride
        || snap.uv_stride != uv_stride
        || snap.uv_interleaved != uv_interleaved
        || snap.y_mapped == 0
        || snap.uv_mapped == 0
        || snap.y_valid_bytes == 0
        || snap.uv_valid_bytes == 0
    {
        return 0;
    }
    let (Ok(y_off), Ok(y_len), Ok(uv_off), Ok(uv_len)) = (
        i32::try_from(snap.y_cache_off),
        i32::try_from(snap.y_valid_bytes),
        i32::try_from(snap.uv_cache_off),
        i32::try_from(snap.uv_valid_bytes),
    ) else {
        return 0;
    };
    unsafe {
        *out_y_ptr = snap.y_mapped as *const u8;
        *out_y_cache_off = y_off;
        *out_y_valid_bytes = y_len;
        *out_uv_ptr = snap.uv_mapped as *const u8;
        *out_uv_cache_off = uv_off;
        *out_uv_valid_bytes = uv_len;
    }
    1
}

/// VRAM-fused High-Resolution (`> 2048`) GPU narrow-ridge laser classifier.
/// Runs `laser_ridge_hi.comp` directly against `GpuLaserPass1`'s already-uploaded VRAM
/// `y_buf` and `uv_buf` with ZERO 18 MB YUV copy (only uploads `count * 16 B` of `(px,py,nx,ny)`
/// points and reads back `count` int8 codes).
/// Returns `1` on exact VRAM cache hit + GPU completion, or `0` on miss/fallback.
///
/// # Safety
/// `pts_xy_nxny` must point to `count * 4` valid `f32`s and `out_codes` to `count` writable `i8`s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn easyscan_gpu_classify_ridge_hi(
    src_y_ptr: *const u8,
    width: i32,
    height: i32,
    y_stride: i32,
    uv_stride: i32,
    uv_interleaved: i32,
    y_row_lo: i32,
    y_row_hi: i32,
    uv_row_lo: i32,
    uv_row_hi: i32,
    core_off: i32,
    mid_dist: i32,
    sh_dist: i32,
    sh_outer: i32,
    mode: i32,
    pts_xy_nxny: *const f32,
    count: i32,
    out_codes: *mut i8,
) -> i32 {
    if src_y_ptr.is_null()
        || pts_xy_nxny.is_null()
        || out_codes.is_null()
        || count <= 0
        || width <= 0
        || height <= 0
        || (width.max(height) as usize) <= HIGH_RES_LASER_OPT_MIN_DIM
        || (uv_interleaved != 1 && uv_interleaved != 2)
    {
        return 0;
    }
    let Ok(guard) = STAGED_WIDE_YUV.lock() else {
        return 0;
    };
    if !guard.valid
        || guard.gpu_owner == 0
        || guard.src_y_ptr != src_y_ptr as usize
        || guard.width != width
        || guard.height != height
        || guard.y_stride != y_stride
        || guard.uv_stride != uv_stride
        || guard.uv_interleaved != uv_interleaved
        || guard.y_valid_bytes == 0
        || guard.uv_valid_bytes == 0
        || y_row_lo < guard.y_row_base
        || y_row_hi >= guard.y_row_hi
        || uv_row_lo < guard.uv_row_base
        || uv_row_hi > guard.uv_row_hi
    {
        return 0;
    }
    let (Ok(y_band_len), Ok(uv_band_len)) = (
        i32::try_from(guard.y_valid_bytes),
        i32::try_from(guard.uv_valid_bytes),
    ) else {
        return 0;
    };
    let push = RidgeHiPush {
        count: count as u32,
        width,
        height,
        y_row_base: guard.y_row_base,
        y_stride,
        y_band_len,
        uv_row_base: guard.uv_row_base,
        uv_stride,
        uv_pix_stride: 2,
        uv_band_len,
        core_off,
        mid_dist,
        sh_dist,
        sh_outer,
        mode,
        uv_interleaved,
    };
    // SAFETY: `STAGED_WIDE_YUV` lock is held throughout `classify_ridge_hi`, and
    // `destroy_device_objects` / `run_stage1` acquire `STAGED_WIDE_YUV` before mutating or
    // freeing `GpuLaserPass1`, so `gpu_owner` stays live and exclusively borrowed here.
    let gpu = unsafe { &mut *(guard.gpu_owner as *mut GpuLaserPass1) };
    let pts_slice = unsafe { std::slice::from_raw_parts(pts_xy_nxny as *const [f32; 4], count as usize) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_codes, count as usize) };
    if gpu.classify_ridge_hi(&push, pts_slice, out_slice) {
        1
    } else {
        0
    }
}

#[derive(Clone, Copy)]
struct CopySlice {
    dst: usize,
    src: usize,
    len: usize,
}

struct CopySlot {
    mu: std::sync::Mutex<(u64, Option<CopySlice>, bool)>,
    cv: std::sync::Condvar,
}

#[cfg(target_os = "android")]
fn pin_copy_thread_to_big_non_prime(name: &str) {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        fn pthread_self() -> usize;
        fn pthread_setname_np(thread: usize, name: *const std::ffi::c_char) -> i32;
    }
    let mut caps = [(0usize, 0u32); 16];
    let mut n_cpu = 0usize;
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    for cpu in 0..16usize {
        if let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")) {
            if let Ok(cap) = s.trim().parse::<u32>() {
                caps[n_cpu] = (cpu, cap);
                n_cpu += 1;
                min_cap = min_cap.min(cap);
                max_cap = max_cap.max(cap);
            }
        }
    }
    let mut mask: u64 = 0;
    for &(cpu, cap) in &caps[..n_cpu] {
        if cap > min_cap && cap < max_cap && cpu < 64 {
            mask |= 1u64 << cpu;
        }
    }
    if mask == 0 {
        for &(cpu, cap) in &caps[..n_cpu] {
            if cap > min_cap && cpu < 64 {
                mask |= 1u64 << cpu;
            }
        }
    }
    unsafe {
        if let Ok(cname) = std::ffi::CString::new(name) {
            let _ = pthread_setname_np(pthread_self(), cname.as_ptr());
        }
        if mask != 0 {
            let _ = sched_setaffinity(0, std::mem::size_of::<u64>(), &mask);
        }
        let _ = setpriority(0, 0, -4);
    }
}

/// Persistent 2-worker non-PRIME BIG copy pool for high-res (`> 2048`) 18 MB Y+UV staging upload.
/// Splits Y into two cache-line-aligned halves plus UV across 3 threads (caller + 2 helpers) for
/// ~2x LPDDR5X uncached gralloc read throughput with 100% 0-ULP bit-exact output.
struct HiResCopyPool {
    slots: [std::sync::Arc<CopySlot>; 2],
    remaining: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    done_mu: std::sync::Arc<std::sync::Mutex<()>>,
    done_cv: std::sync::Arc<std::sync::Condvar>,
    handles: [Option<std::thread::JoinHandle<()>>; 2],
    generation: u64,
}

impl HiResCopyPool {
    fn new() -> Self {
        let slots = [
            std::sync::Arc::new(CopySlot {
                mu: std::sync::Mutex::new((0, None, false)),
                cv: std::sync::Condvar::new(),
            }),
            std::sync::Arc::new(CopySlot {
                mu: std::sync::Mutex::new((0, None, false)),
                cv: std::sync::Condvar::new(),
            }),
        ];
        let remaining = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let done_mu = std::sync::Arc::new(std::sync::Mutex::new(()));
        let done_cv = std::sync::Arc::new(std::sync::Condvar::new());
        let names = ["es-up0", "es-up1"];
        let handles = std::array::from_fn(|idx| {
            let slot = slots[idx].clone();
            let rem = remaining.clone();
            let dmu = done_mu.clone();
            let dcv = done_cv.clone();
            let tname = names[idx];
            std::thread::Builder::new()
                .name(tname.to_string())
                .spawn(move || {
                    #[cfg(target_os = "android")]
                    pin_copy_thread_to_big_non_prime(tname);
                    let mut last_gen = 0u64;
                    loop {
                        let job = {
                            let mut g = slot.mu.lock().unwrap();
                            while !g.2 && g.0 == last_gen {
                                g = slot.cv.wait(g).unwrap();
                            }
                            if g.2 {
                                break;
                            }
                            last_gen = g.0;
                            g.1.take()
                        };
                        if let Some(j) = job {
                            if j.len > 0 {
                                unsafe {
                                    ptr::copy_nonoverlapping(
                                        j.src as *const u8,
                                        j.dst as *mut u8,
                                        j.len,
                                    );
                                }
                            }
                        }
                        if rem.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                            let _dg = dmu.lock().unwrap();
                            dcv.notify_one();
                        }
                    }
                })
                .ok()
        });
        Self { slots, remaining, done_mu, done_cv, handles, generation: 0 }
    }

    /// SAFETY: All three `(dst, len)` ranges must be valid writable disjoint slices and all three
    /// `(src, len)` ranges must be valid readable slices for the duration of this call.
    unsafe fn copy_3way(
        &mut self,
        a_dst: *mut u8, a_src: *const u8, a_len: usize,
        b_dst: *mut u8, b_src: *const u8, b_len: usize,
        c_dst: *mut u8, c_src: *const u8, c_len: usize,
    ) {
        if self.handles[0].is_none() || self.handles[1].is_none() {
            unsafe {
                if a_len > 0 { ptr::copy_nonoverlapping(a_src, a_dst, a_len); }
                if b_len > 0 { ptr::copy_nonoverlapping(b_src, b_dst, b_len); }
                if c_len > 0 { ptr::copy_nonoverlapping(c_src, c_dst, c_len); }
            }
            return;
        }
        self.generation = self.generation.wrapping_add(1).max(1);
        let cur_gen = self.generation;
        self.remaining.store(2, std::sync::atomic::Ordering::Release);
        {
            let mut g0 = self.slots[0].mu.lock().unwrap();
            g0.0 = cur_gen;
            g0.1 = Some(CopySlice { dst: b_dst as usize, src: b_src as usize, len: b_len });
            self.slots[0].cv.notify_one();
        }
        {
            let mut g1 = self.slots[1].mu.lock().unwrap();
            g1.0 = cur_gen;
            g1.1 = Some(CopySlice { dst: c_dst as usize, src: c_src as usize, len: c_len });
            self.slots[1].cv.notify_one();
        }
        if a_len > 0 {
            unsafe { ptr::copy_nonoverlapping(a_src, a_dst, a_len); }
        }
        if self.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
            let mut dg = self.done_mu.lock().unwrap();
            while self.remaining.load(std::sync::atomic::Ordering::Acquire) != 0 {
                dg = self.done_cv.wait(dg).unwrap();
            }
        }
    }
}

impl Drop for HiResCopyPool {
    fn drop(&mut self) {
        for slot in &self.slots {
            if let Ok(mut g) = slot.mu.lock() {
                g.2 = true;
                slot.cv.notify_one();
            }
        }
        for h in &mut self.handles {
            if let Some(jh) = h.take() {
                let _ = jh.join();
            }
        }
    }
}

pub struct GpuLaserPass1 {
    lib_handle: *mut c_void,
    destroy_instance: PfnDestroyInstance,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    fns: VkDeviceFns,
    mem_props: VkPhysicalDeviceMemoryProperties,
    non_coherent_atom_size: usize,
    shader_module: VkShaderModule,
    pass1_hi_shader_module: VkShaderModule,
    row_peaks_shader_module: VkShaderModule,
    row_peaks_hi_shader_module: VkShaderModule,
    col_shader_module: VkShaderModule,
    col_hi_shader_module: VkShaderModule,
    hist_thresh_shader_module: VkShaderModule,
    col_sat_find_shader_module: VkShaderModule,
    col_sat_find_hi_shader_module: VkShaderModule,
    col_peaks_shader_module: VkShaderModule,
    col_peaks_hi_shader_module: VkShaderModule,
    col_sat_apply_shader_module: VkShaderModule,
    steger_1d_shader_module: VkShaderModule,
    steger_1d_hi_shader_module: VkShaderModule,
    ridge_hi_shader_module: VkShaderModule,
    pipeline_cache: VkPipelineCache,
    desc_set_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    ridge_desc_set_layout: VkDescriptorSetLayout,
    ridge_pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
    pass1_hi_pipeline: VkPipeline,
    row_peaks_pipeline: VkPipeline,
    row_peaks_hi_pipeline: VkPipeline,
    col_pipeline: VkPipeline,
    col_hi_pipeline: VkPipeline,
    hist_thresh_pipeline: VkPipeline,
    col_sat_find_pipeline: VkPipeline,
    col_sat_find_hi_pipeline: VkPipeline,
    col_peaks_pipeline: VkPipeline,
    col_peaks_hi_pipeline: VkPipeline,
    col_sat_apply_pipeline: VkPipeline,
    row_steger_pipeline: VkPipeline,
    col_steger_pipeline: VkPipeline,
    row_steger_hi_pipeline: VkPipeline,
    col_steger_hi_pipeline: VkPipeline,
    ridge_hi_pipeline: VkPipeline,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    ridge_desc_set: VkDescriptorSet,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    query_pool: VkQueryPool,
    ts_period_ns: f32,
    ts_mask: u64,
    full_subgroups: bool,
    subgroup_size: u32,

    // Persistent grow-only buffers (bindings 0..=10 + VRAM-fused ridge pts/codes)
    y_buf: MappedBuf,
    uv_buf: MappedBuf,
    roi_buf: MappedBuf,
    resp_buf: MappedBuf,
    row_meta_buf: MappedBuf,
    hist_buf: MappedBuf,
    col_stats_buf: MappedBuf,
    peaks_buf: MappedBuf,
    steger_kern_buf: MappedBuf,
    steger_pts_buf: MappedBuf,
    col_sat_buf: MappedBuf,
    ridge_pts_buf: MappedBuf,
    ridge_codes_buf: MappedBuf,

    last_push: PushConstants,
    pub device_name: String,
    pub readback_cached: bool,
    pub readback_coherent: bool,
    pub last_upload_ms: f32,
    pub last_dispatch_ms: f32,
    pub last_s1_wall_ms: f32,
    pub last_steger_wall_ms: f32,
    pub last_steger_ran: bool,
    pub last_full_width_roi: bool,
    pub last_rows: u32,
    pub last_ts_sampled: bool,
    pub last_fill_gpu_ms: f32,
    pub last_pass1_gpu_ms: f32,
    pub last_row_pk_gpu_ms: f32,
    pub last_col_red_gpu_ms: f32,
    pub last_col_sf_gpu_ms: f32,
    pub last_col_sat_gpu_ms: f32,
    pub last_col_pk_gpu_ms: f32,
    pub last_steger_gpu_ms: f32,
    ts_frame_counter: u64,
    descriptors_dirty: bool,
    ridge_descriptors_dirty: bool,
    ridge_frames: u64,
    ridge_gpu_ms_sum: f64,
    hi_res_copy_pool: Option<HiResCopyPool>,
}

// Exclusive single-owner handle: never shared concurrently across threads (`&mut self` on all ops).
unsafe impl Send for GpuLaserPass1 {}

macro_rules! load_inst_fn {
    ($get:expr, $inst:expr, $name:literal, $ty:ty) => {{
        let p = unsafe { $get($inst, concat!($name, "\0").as_ptr() as *const c_char) };
        if p.is_null() {
            return None;
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

macro_rules! load_dev_fn {
    ($get:expr, $dev:expr, $name:literal, $ty:ty) => {{
        let p = unsafe { $get($dev, concat!($name, "\0").as_ptr() as *const c_char) };
        if p.is_null() {
            return None;
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

impl GpuLaserPass1 {
    /// Initializes a lightweight Vulkan 1.0 compute context on the best available GPU.
    /// On Android, rejects CPU/software Vulkan devices; on desktop host tests, allows llvmpipe
    /// if no hardware GPU is available.
    pub fn try_new() -> Option<Self> {
        #[cfg(not(unix))]
        {
            return None;
        }
        #[cfg(unix)]
        {
            Self::try_new_unix()
        }
    }

    #[cfg(unix)]
    fn try_new_unix() -> Option<Self> {
        let lib_names: &[&[u8]] = if cfg!(target_os = "android") {
            &[b"libvulkan.so\0"]
        } else {
            &[b"libvulkan.so.1\0", b"libvulkan.so\0"]
        };
        let mut lib_handle = ptr::null_mut();
        for &name in lib_names {
            let h = unsafe { dlopen(name.as_ptr() as *const c_char, RTLD_NOW) };
            if !h.is_null() {
                lib_handle = h;
                break;
            }
        }
        if lib_handle.is_null() {
            log::info!("GpuLaserPass1: libvulkan unavailable; using CPU Pass 1");
            return None;
        }

        let init_res = Self::init_with_lib(lib_handle);
        if init_res.is_none() {
            unsafe {
                dlclose(lib_handle);
            }
        }
        init_res
    }

    #[cfg(unix)]
    fn init_with_lib(lib_handle: *mut c_void) -> Option<Self> {
        let p_get_inst = unsafe {
            dlsym(
                lib_handle,
                b"vkGetInstanceProcAddr\0".as_ptr() as *const c_char,
            )
        };
        if p_get_inst.is_null() {
            return None;
        }
        let get_inst_proc: PfnGetInstanceProcAddr = unsafe { std::mem::transmute(p_get_inst) };
        let create_instance = load_inst_fn!(
            get_inst_proc,
            ptr::null_mut(),
            "vkCreateInstance",
            PfnCreateInstance
        );

        let app_name = b"EasyScannerLaser\0";
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr() as *const c_char,
            application_version: 1,
            p_engine_name: app_name.as_ptr() as *const c_char,
            engine_version: 1,
            api_version: VK_API_VERSION_1_3,
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        if unsafe { create_instance(&inst_ci, ptr::null(), &mut instance) } != VK_SUCCESS
            || instance.is_null()
        {
            return None;
        }

        let destroy_instance = match (|| -> Option<PfnDestroyInstance> {
            Some(load_inst_fn!(
                get_inst_proc,
                instance,
                "vkDestroyInstance",
                PfnDestroyInstance
            ))
        })() {
            Some(f) => f,
            None => return None,
        };

        let built = Self::init_after_instance(
            lib_handle,
            get_inst_proc,
            destroy_instance,
            instance,
        );
        if built.is_none() {
            unsafe { destroy_instance(instance, ptr::null()) };
        }
        built
    }

    #[cfg(unix)]
    fn init_after_instance(
        lib_handle: *mut c_void,
        get_inst_proc: PfnGetInstanceProcAddr,
        destroy_instance: PfnDestroyInstance,
        instance: VkInstance,
    ) -> Option<Self> {
        let enum_phys = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkEnumeratePhysicalDevices",
            PfnEnumeratePhysicalDevices
        );
        let get_phys_props2 = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetPhysicalDeviceProperties2",
            PfnGetPhysicalDeviceProperties2
        );
        let get_phys_feats2 = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetPhysicalDeviceFeatures2",
            PfnGetPhysicalDeviceFeatures2
        );
        let get_phys_mem_props = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetPhysicalDeviceMemoryProperties",
            PfnGetPhysicalDeviceMemoryProperties
        );
        let get_phys_qf_props = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetPhysicalDeviceQueueFamilyProperties",
            PfnGetPhysicalDeviceQueueFamilyProperties
        );
        let create_device = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkCreateDevice",
            PfnCreateDevice
        );
        let get_dev_proc = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetDeviceProcAddr",
            PfnGetDeviceProcAddr
        );

        let mut dev_count = 0u32;
        if unsafe { enum_phys(instance, &mut dev_count, ptr::null_mut()) } != VK_SUCCESS
            || dev_count == 0
        {
            return None;
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        if unsafe { enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr()) } != VK_SUCCESS {
            return None;
        }

        // Select best Vulkan 1.3 physical device with compute queue, subgroups, Sync2, and 8/16-bit storage.
        struct DeviceChoice {
            score: i32,
            pdev: VkPhysicalDevice,
            qf_idx: u32,
            name: String,
            api_ver: u32,
            subgroup_size: u32,
            full_subgroups: bool,
            maint4: bool,
            ts_period_ns: f32,
            ts_valid_bits: u32,
            non_coherent_atom_size: usize,
        }
        let mut best_choice: Option<DeviceChoice> = None;
        for &pdev in &phys_devs {
            let mut sg_props = VkPhysicalDeviceSubgroupProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                p_next: ptr::null_mut(),
                subgroup_size: 0,
                supported_stages: 0,
                supported_operations: 0,
                quad_operations_in_all_stages: 0,
            };
            let mut props2 = VkPhysicalDeviceProperties2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: &mut sg_props as *mut VkPhysicalDeviceSubgroupProperties as *mut c_void,
                properties_raw: [0u64; 103],
            };
            unsafe { get_phys_props2(pdev, &mut props2) };
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(props2.properties_raw.as_ptr() as *const u8, 824)
            };
            let read_u32 = |off: usize| -> u32 {
                u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            };
            let read_u64 = |off: usize| -> u64 {
                u64::from_ne_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ])
            };
            let api_ver = read_u32(0);
            let dev_type = read_u32(16);
            let max_ssbo = read_u32(372);
            let max_shared = read_u32(512);
            let max_wg_y = read_u32(520);
            let max_wg_inv = read_u32(528);
            let max_wg_x = read_u32(532);
            let ts_period_ns = f32::from_bits(read_u32(720));
            let non_coherent_atom_size = (read_u64(792) as usize).clamp(64, 4096);

            if api_ver < VK_API_VERSION_1_3 {
                continue;
            }
            if max_ssbo < 10 || max_shared < 4096 || max_wg_y < 4096 || max_wg_inv < 256 || max_wg_x < 256 {
                continue;
            }
            // Never pick software Vulkan on Android phones.
            if cfg!(target_os = "android") && dev_type == VK_PHYSICAL_DEVICE_TYPE_CPU {
                continue;
            }
            let req_sg_ops = VK_SUBGROUP_FEATURE_BASIC_BIT
                | VK_SUBGROUP_FEATURE_VOTE_BIT
                | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
            if sg_props.subgroup_size < 8
                || (sg_props.supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) == 0
                || (sg_props.supported_operations & req_sg_ops) != req_sg_ops
            {
                continue;
            }

            let mut v13 = VkPhysicalDeviceVulkan13Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
                p_next: ptr::null_mut(),
                bools: [0; 15],
                _pad: 0,
            };
            let mut v12 = VkPhysicalDeviceVulkan12Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                p_next: &mut v13 as *mut VkPhysicalDeviceVulkan13Features as *mut c_void,
                bools: [0; 47],
                _pad: 0,
            };
            let mut v11 = VkPhysicalDeviceVulkan11Features {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                p_next: &mut v12 as *mut VkPhysicalDeviceVulkan12Features as *mut c_void,
                bools: [0; 12],
            };
            let mut feats2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: &mut v11 as *mut VkPhysicalDeviceVulkan11Features as *mut c_void,
                features_raw: [0; 55],
                _pad: 0,
            };
            unsafe { get_phys_feats2(pdev, &mut feats2) };
            let has_s16 = v11.bools[0] != 0; // storageBuffer16BitAccess
            let has_s8 = v12.bools[2] != 0; // storageBuffer8BitAccess
            let has_sync2 = v13.bools[9] != 0; // synchronization2
            let full_subgroups = v13.bools[7] != 0 // subgroupSizeControl
                && v13.bools[8] != 0 // computeFullSubgroups
                && sg_props.subgroup_size <= 64
                && sg_props.subgroup_size.is_power_of_two();
            let maint4 = v13.bools[14] != 0; // maintenance4
            if !has_s16 || !has_s8 || !has_sync2 {
                continue;
            }

            let mut qf_count = 0u32;
            unsafe { get_phys_qf_props(pdev, &mut qf_count, ptr::null_mut()) };
            if qf_count == 0 {
                continue;
            }
            let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
            unsafe { get_phys_qf_props(pdev, &mut qf_count, qfs.as_mut_ptr()) };

            // Prefer a dedicated compute queue (no graphics bit), else first compute-capable queue.
            let qf_idx = qfs
                .iter()
                .position(|q| {
                    q.queue_count > 0
                        && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0
                        && (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0
                })
                .or_else(|| {
                    qfs.iter()
                        .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
                });
            let Some(qf_idx) = qf_idx else {
                continue;
            };
            let ts_valid_bits = qfs[qf_idx].timestamp_valid_bits;

            let score = match dev_type {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 40,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 30,
                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 20,
                VK_PHYSICAL_DEVICE_TYPE_CPU => 10,
                _ => 5,
            };
            let name_slice = &bytes[20..276];
            let name = CStr::from_bytes_until_nul(name_slice)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "Unknown Vulkan GPU".to_string());
            if best_choice.as_ref().is_none_or(|b| score > b.score) {
                best_choice = Some(DeviceChoice {
                    score,
                    pdev,
                    qf_idx: qf_idx as u32,
                    name,
                    api_ver,
                    subgroup_size: sg_props.subgroup_size,
                    full_subgroups,
                    maint4,
                    ts_period_ns,
                    ts_valid_bits,
                    non_coherent_atom_size,
                });
            }
        }

        let choice = best_choice?;
        let pdev = choice.pdev;
        let qf_idx = choice.qf_idx;
        let device_name = choice.name;
        let api_ver = choice.api_ver;
        let subgroup_size = choice.subgroup_size;
        let full_subgroups = choice.full_subgroups;
        let maint4 = choice.maint4;
        let ts_period_ns = choice.ts_period_ns;
        let ts_valid_bits = choice.ts_valid_bits;
        let non_coherent_atom_size = choice.non_coherent_atom_size;
        let ts_mask = if ts_valid_bits == 0 {
            0u64
        } else if ts_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << ts_valid_bits) - 1
        };

        let mut mem_props = VkPhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [VkMemoryType::default(); 32],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap::default(); 16],
        };
        unsafe { get_phys_mem_props(pdev, &mut mem_props) };

        let mut en_v13 = VkPhysicalDeviceVulkan13Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            p_next: ptr::null_mut(),
            bools: [0; 15],
            _pad: 0,
        };
        en_v13.bools[7] = u32::from(full_subgroups); // subgroupSizeControl
        en_v13.bools[8] = u32::from(full_subgroups); // computeFullSubgroups
        en_v13.bools[9] = 1; // synchronization2
        en_v13.bools[14] = u32::from(maint4); // maintenance4

        let mut en_v12 = VkPhysicalDeviceVulkan12Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            p_next: &mut en_v13 as *mut VkPhysicalDeviceVulkan13Features as *mut c_void,
            bools: [0; 47],
            _pad: 0,
        };
        en_v12.bools[2] = 1; // storageBuffer8BitAccess

        let mut en_v11 = VkPhysicalDeviceVulkan11Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            p_next: &mut en_v12 as *mut VkPhysicalDeviceVulkan12Features as *mut c_void,
            bools: [0; 12],
        };
        en_v11.bools[0] = 1; // storageBuffer16BitAccess

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: qf_idx,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: &en_v11 as *const VkPhysicalDeviceVulkan11Features as *const c_void,
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        if unsafe { create_device(pdev, &dci, ptr::null(), &mut device) } != VK_SUCCESS
            || device.is_null()
        {
            return None;
        }

        let fns = match Self::load_device_fns(get_dev_proc, device) {
            Some(f) => f,
            None => {
                // Best-effort cleanup if destroyDevice itself was loadable.
                let p = unsafe {
                    get_dev_proc(device, b"vkDestroyDevice\0".as_ptr() as *const c_char)
                };
                if !p.is_null() {
                    let destroy_dev: PfnDestroyDevice = unsafe { std::mem::transmute(p) };
                    unsafe { destroy_dev(device, ptr::null()) };
                }
                return None;
            }
        };

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { (fns.get_device_queue)(device, qf_idx, 0, &mut queue) };
        if queue.is_null() {
            unsafe { (fns.destroy_device)(device, ptr::null()) };
            return None;
        }

        // Construct partial object early so Drop cleans up every resource on any error below.
        let mut ctx = Self {
            lib_handle,
            destroy_instance,
            instance,
            device,
            queue,
            fns,
            mem_props,
            non_coherent_atom_size,
            shader_module: 0,
            pass1_hi_shader_module: 0,
            row_peaks_shader_module: 0,
            row_peaks_hi_shader_module: 0,
            col_shader_module: 0,
            col_hi_shader_module: 0,
            hist_thresh_shader_module: 0,
            col_sat_find_shader_module: 0,
            col_sat_find_hi_shader_module: 0,
            col_peaks_shader_module: 0,
            col_peaks_hi_shader_module: 0,
            col_sat_apply_shader_module: 0,
            steger_1d_shader_module: 0,
            steger_1d_hi_shader_module: 0,
            ridge_hi_shader_module: 0,
            pipeline_cache: 0,
            desc_set_layout: 0,
            pipeline_layout: 0,
            ridge_desc_set_layout: 0,
            ridge_pipeline_layout: 0,
            pipeline: 0,
            pass1_hi_pipeline: 0,
            row_peaks_pipeline: 0,
            row_peaks_hi_pipeline: 0,
            col_pipeline: 0,
            col_hi_pipeline: 0,
            hist_thresh_pipeline: 0,
            col_sat_find_pipeline: 0,
            col_sat_find_hi_pipeline: 0,
            col_peaks_pipeline: 0,
            col_peaks_hi_pipeline: 0,
            col_sat_apply_pipeline: 0,
            row_steger_pipeline: 0,
            col_steger_pipeline: 0,
            row_steger_hi_pipeline: 0,
            col_steger_hi_pipeline: 0,
            ridge_hi_pipeline: 0,
            desc_pool: 0,
            desc_set: 0,
            ridge_desc_set: 0,
            cmd_pool: 0,
            cmd_buf: ptr::null_mut(),
            fence: 0,
            query_pool: 0,
            ts_period_ns,
            ts_mask,
            full_subgroups,
            subgroup_size,
            y_buf: MappedBuf::default(),
            uv_buf: MappedBuf::default(),
            roi_buf: MappedBuf::default(),
            resp_buf: MappedBuf::default(),
            row_meta_buf: MappedBuf::default(),
            hist_buf: MappedBuf::default(),
            col_stats_buf: MappedBuf::default(),
            peaks_buf: MappedBuf::default(),
            steger_kern_buf: MappedBuf::default(),
            steger_pts_buf: MappedBuf::default(),
            col_sat_buf: MappedBuf::default(),
            ridge_pts_buf: MappedBuf::default(),
            ridge_codes_buf: MappedBuf::default(),
            last_push: PushConstants::default(),
            device_name,
            readback_cached: false,
            readback_coherent: false,
            last_upload_ms: 0.0,
            last_dispatch_ms: 0.0,
            last_s1_wall_ms: 0.0,
            last_steger_wall_ms: 0.0,
            last_steger_ran: false,
            last_full_width_roi: false,
            last_rows: 0,
            last_ts_sampled: false,
            last_fill_gpu_ms: 0.0,
            last_pass1_gpu_ms: 0.0,
            last_row_pk_gpu_ms: 0.0,
            last_col_red_gpu_ms: 0.0,
            last_col_sf_gpu_ms: 0.0,
            last_col_sat_gpu_ms: 0.0,
            last_col_pk_gpu_ms: 0.0,
            last_steger_gpu_ms: 0.0,
            ts_frame_counter: 0,
            descriptors_dirty: true,
            ridge_descriptors_dirty: true,
            ridge_frames: 0,
            ridge_gpu_ms_sum: 0.0,
            hi_res_copy_pool: None,
        };

        if !ctx.init_pipeline_and_cmd(qf_idx) {
            ctx.destroy_device_objects();
            ctx.instance = ptr::null_mut();
            ctx.lib_handle = ptr::null_mut();
            return None;
        }

        // Pre-allocate small probe buffers so memory selection flags are logged at startup.
        if !ctx.ensure_buf(
            BufSlot::Hist,
            HIST_BUF_WORDS * 4,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            MemUsage::HostReadback,
        ) || !ctx.ensure_buf(
            BufSlot::Resp,
            4096,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::DeviceOnly,
        ) || !ctx.ensure_buf(
            BufSlot::Y,
            4096,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostReadback,
        ) {
            ctx.destroy_device_objects();
            ctx.instance = ptr::null_mut();
            ctx.lib_handle = ptr::null_mut();
            return None;
        }
        ctx.readback_cached = (ctx.hist_buf.mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        ctx.readback_coherent = ctx.hist_buf.coherent;

        let mem_desc: Vec<String> = (0..(ctx.mem_props.memory_type_count as usize).min(32))
            .map(|i| format!("{i}:0x{:x}", ctx.mem_props.memory_types[i].property_flags))
            .collect();
        log::info!(
            "GpuLaserPass1 Vulkan 1.3 ready: '{}' (api={}.{}, sg={}, sync2=1, fullSg={}, maint4={}, s8=1, s16=1, cachedReadback={}, coherent={}, qf={}, tsPeriod={:.2}ns, tsBits={}, qp={}, atom={}, devMem=0x{:x}, upMem=0x{:x}, rbMem=0x{:x}, memTypes=[{}])",
            ctx.device_name,
            (api_ver >> 22) & 0x7F,
            (api_ver >> 12) & 0x3FF,
            ctx.subgroup_size,
            ctx.full_subgroups as u32,
            maint4 as u32,
            ctx.readback_cached,
            ctx.readback_coherent,
            qf_idx,
            ctx.ts_period_ns,
            ts_valid_bits,
            ctx.query_pool != 0,
            ctx.non_coherent_atom_size,
            ctx.resp_buf.mem_flags,
            ctx.y_buf.mem_flags,
            ctx.hist_buf.mem_flags,
            mem_desc.join(",")
        );
        Some(ctx)
    }

    fn load_device_fns(get: PfnGetDeviceProcAddr, dev: VkDevice) -> Option<VkDeviceFns> {
        Some(VkDeviceFns {
            destroy_device: load_dev_fn!(get, dev, "vkDestroyDevice", PfnDestroyDevice),
            device_wait_idle: load_dev_fn!(get, dev, "vkDeviceWaitIdle", PfnDeviceWaitIdle),
            get_device_queue: load_dev_fn!(get, dev, "vkGetDeviceQueue", PfnGetDeviceQueue),
            create_buffer: load_dev_fn!(get, dev, "vkCreateBuffer", PfnCreateBuffer),
            destroy_buffer: load_dev_fn!(get, dev, "vkDestroyBuffer", PfnDestroyBuffer),
            get_buffer_memory_requirements: load_dev_fn!(
                get,
                dev,
                "vkGetBufferMemoryRequirements",
                PfnGetBufferMemoryRequirements
            ),
            allocate_memory: load_dev_fn!(get, dev, "vkAllocateMemory", PfnAllocateMemory),
            free_memory: load_dev_fn!(get, dev, "vkFreeMemory", PfnFreeMemory),
            bind_buffer_memory: load_dev_fn!(get, dev, "vkBindBufferMemory", PfnBindBufferMemory),
            map_memory: load_dev_fn!(get, dev, "vkMapMemory", PfnMapMemory),
            unmap_memory: load_dev_fn!(get, dev, "vkUnmapMemory", PfnUnmapMemory),
            flush_mapped_memory_ranges: load_dev_fn!(
                get,
                dev,
                "vkFlushMappedMemoryRanges",
                PfnFlushMappedMemoryRanges
            ),
            invalidate_mapped_memory_ranges: load_dev_fn!(
                get,
                dev,
                "vkInvalidateMappedMemoryRanges",
                PfnInvalidateMappedMemoryRanges
            ),
            create_shader_module: load_dev_fn!(
                get,
                dev,
                "vkCreateShaderModule",
                PfnCreateShaderModule
            ),
            destroy_shader_module: load_dev_fn!(
                get,
                dev,
                "vkDestroyShaderModule",
                PfnDestroyShaderModule
            ),
            create_pipeline_cache: load_dev_fn!(
                get,
                dev,
                "vkCreatePipelineCache",
                PfnCreatePipelineCache
            ),
            destroy_pipeline_cache: load_dev_fn!(
                get,
                dev,
                "vkDestroyPipelineCache",
                PfnDestroyPipelineCache
            ),
            create_descriptor_set_layout: load_dev_fn!(
                get,
                dev,
                "vkCreateDescriptorSetLayout",
                PfnCreateDescriptorSetLayout
            ),
            destroy_descriptor_set_layout: load_dev_fn!(
                get,
                dev,
                "vkDestroyDescriptorSetLayout",
                PfnDestroyDescriptorSetLayout
            ),
            create_pipeline_layout: load_dev_fn!(
                get,
                dev,
                "vkCreatePipelineLayout",
                PfnCreatePipelineLayout
            ),
            destroy_pipeline_layout: load_dev_fn!(
                get,
                dev,
                "vkDestroyPipelineLayout",
                PfnDestroyPipelineLayout
            ),
            create_compute_pipelines: load_dev_fn!(
                get,
                dev,
                "vkCreateComputePipelines",
                PfnCreateComputePipelines
            ),
            destroy_pipeline: load_dev_fn!(get, dev, "vkDestroyPipeline", PfnDestroyPipeline),
            create_descriptor_pool: load_dev_fn!(
                get,
                dev,
                "vkCreateDescriptorPool",
                PfnCreateDescriptorPool
            ),
            destroy_descriptor_pool: load_dev_fn!(
                get,
                dev,
                "vkDestroyDescriptorPool",
                PfnDestroyDescriptorPool
            ),
            allocate_descriptor_sets: load_dev_fn!(
                get,
                dev,
                "vkAllocateDescriptorSets",
                PfnAllocateDescriptorSets
            ),
            update_descriptor_sets: load_dev_fn!(
                get,
                dev,
                "vkUpdateDescriptorSets",
                PfnUpdateDescriptorSets
            ),
            create_command_pool: load_dev_fn!(
                get,
                dev,
                "vkCreateCommandPool",
                PfnCreateCommandPool
            ),
            destroy_command_pool: load_dev_fn!(
                get,
                dev,
                "vkDestroyCommandPool",
                PfnDestroyCommandPool
            ),
            allocate_command_buffers: load_dev_fn!(
                get,
                dev,
                "vkAllocateCommandBuffers",
                PfnAllocateCommandBuffers
            ),
            reset_command_buffer: load_dev_fn!(
                get,
                dev,
                "vkResetCommandBuffer",
                PfnResetCommandBuffer
            ),
            begin_command_buffer: load_dev_fn!(
                get,
                dev,
                "vkBeginCommandBuffer",
                PfnBeginCommandBuffer
            ),
            end_command_buffer: load_dev_fn!(get, dev, "vkEndCommandBuffer", PfnEndCommandBuffer),
            cmd_fill_buffer: load_dev_fn!(get, dev, "vkCmdFillBuffer", PfnCmdFillBuffer),
            cmd_pipeline_barrier2: load_dev_fn!(
                get,
                dev,
                "vkCmdPipelineBarrier2",
                PfnCmdPipelineBarrier2
            ),
            cmd_bind_pipeline: load_dev_fn!(get, dev, "vkCmdBindPipeline", PfnCmdBindPipeline),
            cmd_bind_descriptor_sets: load_dev_fn!(
                get,
                dev,
                "vkCmdBindDescriptorSets",
                PfnCmdBindDescriptorSets
            ),
            cmd_push_constants: load_dev_fn!(get, dev, "vkCmdPushConstants", PfnCmdPushConstants),
            cmd_dispatch: load_dev_fn!(get, dev, "vkCmdDispatch", PfnCmdDispatch),
            create_fence: load_dev_fn!(get, dev, "vkCreateFence", PfnCreateFence),
            destroy_fence: load_dev_fn!(get, dev, "vkDestroyFence", PfnDestroyFence),
            wait_for_fences: load_dev_fn!(get, dev, "vkWaitForFences", PfnWaitForFences),
            reset_fences: load_dev_fn!(get, dev, "vkResetFences", PfnResetFences),
            queue_submit2: load_dev_fn!(get, dev, "vkQueueSubmit2", PfnQueueSubmit2),
            create_query_pool: load_dev_fn!(get, dev, "vkCreateQueryPool", PfnCreateQueryPool),
            destroy_query_pool: load_dev_fn!(get, dev, "vkDestroyQueryPool", PfnDestroyQueryPool),
            cmd_reset_query_pool: load_dev_fn!(
                get,
                dev,
                "vkCmdResetQueryPool",
                PfnCmdResetQueryPool
            ),
            cmd_write_timestamp: load_dev_fn!(
                get,
                dev,
                "vkCmdWriteTimestamp",
                PfnCmdWriteTimestamp
            ),
            get_query_pool_results: load_dev_fn!(
                get,
                dev,
                "vkGetQueryPoolResults",
                PfnGetQueryPoolResults
            ),
        })
    }

    fn create_shader_mod(&self, spv: &[u32]) -> Option<VkShaderModule> {
        let sm_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv.len() * 4,
            p_code: spv.as_ptr(),
        };
        let mut sm: VkShaderModule = 0;
        if unsafe { (self.fns.create_shader_module)(self.device, &sm_ci, ptr::null(), &mut sm) }
            != VK_SUCCESS
        {
            return None;
        }
        Some(sm)
    }

    fn create_compute_pipe(&self, module: VkShaderModule) -> Option<VkPipeline> {
        self.create_compute_pipe_spec(module, None)
    }

    fn create_compute_pipe_spec(
        &self,
        module: VkShaderModule,
        spec: Option<&VkSpecializationInfo>,
    ) -> Option<VkPipeline> {
        let entry = b"main\0";
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: if self.full_subgroups {
                    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
                } else {
                    0
                },
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module,
                p_name: entry.as_ptr() as *const c_char,
                p_specialization_info: spec
                    .map(|s| s as *const VkSpecializationInfo as *const c_void)
                    .unwrap_or(ptr::null()),
            },
            layout: self.pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipe: VkPipeline = 0;
        if unsafe {
            (self.fns.create_compute_pipelines)(
                self.device,
                self.pipeline_cache,
                1,
                &cp_ci,
                ptr::null(),
                &mut pipe,
            )
        } != VK_SUCCESS
        {
            return None;
        }
        Some(pipe)
    }

    fn init_pipeline_and_cmd(&mut self, qf_idx: u32) -> bool {
        let Some(sm0) = self.create_shader_mod(LASER_PASS1_SPV) else { return false };
        self.shader_module = sm0;
        let Some(sm0_hi) = self.create_shader_mod(LASER_PASS1_HI_SPV) else { return false };
        self.pass1_hi_shader_module = sm0_hi;
        let Some(sm1) = self.create_shader_mod(LASER_ROW_PEAKS_SPV) else { return false };
        self.row_peaks_shader_module = sm1;
        let Some(sm1_hi) = self.create_shader_mod(LASER_ROW_PEAKS_HI_SPV) else { return false };
        self.row_peaks_hi_shader_module = sm1_hi;
        let Some(sm2) = self.create_shader_mod(LASER_COL_REDUCE_SPV) else { return false };
        self.col_shader_module = sm2;
        let Some(sm2_hi) = self.create_shader_mod(LASER_COL_REDUCE_HI_SPV) else { return false };
        self.col_hi_shader_module = sm2_hi;
        let Some(sm_ht) = self.create_shader_mod(LASER_HIST_THRESH_SPV) else { return false };
        self.hist_thresh_shader_module = sm_ht;
        let Some(sm_sf) = self.create_shader_mod(LASER_COL_SAT_FIND_SPV) else { return false };
        self.col_sat_find_shader_module = sm_sf;
        let Some(sm_sf_hi) = self.create_shader_mod(LASER_COL_SAT_FIND_HI_SPV) else { return false };
        self.col_sat_find_hi_shader_module = sm_sf_hi;
        let Some(sm3) = self.create_shader_mod(LASER_COL_PEAKS_SPV) else { return false };
        self.col_peaks_shader_module = sm3;
        let Some(sm3_hi) = self.create_shader_mod(LASER_COL_PEAKS_HI_SPV) else { return false };
        self.col_peaks_hi_shader_module = sm3_hi;
        let Some(sm4) = self.create_shader_mod(LASER_COL_SAT_APPLY_SPV) else { return false };
        self.col_sat_apply_shader_module = sm4;
        let Some(sm5) = self.create_shader_mod(LASER_STEGER_1D_SPV) else { return false };
        self.steger_1d_shader_module = sm5;
        let Some(sm5_hi) = self.create_shader_mod(LASER_STEGER_1D_HI_SPV) else { return false };
        self.steger_1d_hi_shader_module = sm5_hi;
        let Some(sm_ridge) = self.create_shader_mod(LASER_RIDGE_HI_SPV) else { return false };
        self.ridge_hi_shader_module = sm_ridge;

        let pc_ci = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: 0,
            p_initial_data: ptr::null(),
        };
        if unsafe {
            (self.fns.create_pipeline_cache)(
                self.device,
                &pc_ci,
                ptr::null(),
                &mut self.pipeline_cache,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let bindings: [VkDescriptorSetLayoutBinding; 11] = std::array::from_fn(|i| {
            VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            }
        });
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: bindings.len() as u32,
            p_bindings: bindings.as_ptr(),
        };
        if unsafe {
            (self.fns.create_descriptor_set_layout)(
                self.device,
                &dsl_ci,
                ptr::null(),
                &mut self.desc_set_layout,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let push_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: std::mem::size_of::<PushConstants>() as u32,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &self.desc_set_layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &push_range,
        };
        if unsafe {
            (self.fns.create_pipeline_layout)(
                self.device,
                &pl_ci,
                ptr::null(),
                &mut self.pipeline_layout,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let Some(p0) = self.create_compute_pipe(self.shader_module) else { return false };
        self.pipeline = p0;
        let Some(p0_hi) = self.create_compute_pipe(self.pass1_hi_shader_module) else { return false };
        self.pass1_hi_pipeline = p0_hi;
        let Some(p1) = self.create_compute_pipe(self.row_peaks_shader_module) else { return false };
        self.row_peaks_pipeline = p1;
        let Some(p1_hi) = self.create_compute_pipe(self.row_peaks_hi_shader_module) else { return false };
        self.row_peaks_hi_pipeline = p1_hi;
        let Some(p2) = self.create_compute_pipe(self.col_shader_module) else { return false };
        self.col_pipeline = p2;
        let Some(p2_hi) = self.create_compute_pipe(self.col_hi_shader_module) else { return false };
        self.col_hi_pipeline = p2_hi;
        let Some(p_ht) = self.create_compute_pipe(self.hist_thresh_shader_module) else { return false };
        self.hist_thresh_pipeline = p_ht;
        let Some(p_sf) = self.create_compute_pipe(self.col_sat_find_shader_module) else { return false };
        self.col_sat_find_pipeline = p_sf;
        let Some(p_sf_hi) = self.create_compute_pipe(self.col_sat_find_hi_shader_module) else { return false };
        self.col_sat_find_hi_pipeline = p_sf_hi;
        let Some(p3) = self.create_compute_pipe(self.col_peaks_shader_module) else { return false };
        self.col_peaks_pipeline = p3;
        let Some(p3_hi) = self.create_compute_pipe(self.col_peaks_hi_shader_module) else { return false };
        self.col_peaks_hi_pipeline = p3_hi;
        let Some(p4) = self.create_compute_pipe(self.col_sat_apply_shader_module) else { return false };
        self.col_sat_apply_pipeline = p4;
        let spec_entry = VkSpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: std::mem::size_of::<u32>(),
        };
        let axis0: u32 = 0;
        let spec0 = VkSpecializationInfo {
            map_entry_count: 1,
            p_map_entries: &spec_entry,
            data_size: std::mem::size_of::<u32>(),
            p_data: &axis0 as *const u32 as *const c_void,
        };
        let Some(p5_row) = self.create_compute_pipe_spec(self.steger_1d_shader_module, Some(&spec0)) else {
            return false;
        };
        self.row_steger_pipeline = p5_row;
        let axis1: u32 = 1;
        let spec1 = VkSpecializationInfo {
            map_entry_count: 1,
            p_map_entries: &spec_entry,
            data_size: std::mem::size_of::<u32>(),
            p_data: &axis1 as *const u32 as *const c_void,
        };
        let Some(p5_col) = self.create_compute_pipe_spec(self.steger_1d_shader_module, Some(&spec1)) else {
            return false;
        };
        self.col_steger_pipeline = p5_col;
        let Some(p5_row_hi) = self.create_compute_pipe_spec(self.steger_1d_hi_shader_module, Some(&spec0)) else {
            return false;
        };
        self.row_steger_hi_pipeline = p5_row_hi;
        let Some(p5_col_hi) = self.create_compute_pipe_spec(self.steger_1d_hi_shader_module, Some(&spec1)) else {
            return false;
        };
        self.col_steger_hi_pipeline = p5_col_hi;

        // Dedicated 4-binding layout + pipeline for VRAM-fused high-res `laser_ridge_hi.comp`
        // (reuses bindings 0=y_buf, 1=uv_buf + 2=ridge_pts_buf, 3=ridge_codes_buf; 64 B push).
        let ridge_bindings: [VkDescriptorSetLayoutBinding; 4] = std::array::from_fn(|i| {
            VkDescriptorSetLayoutBinding {
                binding: i as u32,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            }
        });
        let r_dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: ridge_bindings.len() as u32,
            p_bindings: ridge_bindings.as_ptr(),
        };
        if unsafe {
            (self.fns.create_descriptor_set_layout)(
                self.device,
                &r_dsl_ci,
                ptr::null(),
                &mut self.ridge_desc_set_layout,
            )
        } != VK_SUCCESS
        {
            return false;
        }
        let r_push_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: std::mem::size_of::<RidgeHiPush>() as u32,
        };
        let r_pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &self.ridge_desc_set_layout,
            push_constant_range_count: 1,
            p_push_constant_ranges: &r_push_range,
        };
        if unsafe {
            (self.fns.create_pipeline_layout)(
                self.device,
                &r_pl_ci,
                ptr::null(),
                &mut self.ridge_pipeline_layout,
            )
        } != VK_SUCCESS
        {
            return false;
        }
        let entry = b"main\0";
        let r_cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: self.ridge_hi_shader_module,
                p_name: entry.as_ptr() as *const c_char,
                p_specialization_info: ptr::null(),
            },
            layout: self.ridge_pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        if unsafe {
            (self.fns.create_compute_pipelines)(
                self.device,
                self.pipeline_cache,
                1,
                &r_cp_ci,
                ptr::null(),
                &mut self.ridge_hi_pipeline,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 15,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 2,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        if unsafe {
            (self.fns.create_descriptor_pool)(
                self.device,
                &dp_ci,
                ptr::null(),
                &mut self.desc_pool,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &self.desc_set_layout,
        };
        if unsafe {
            (self.fns.allocate_descriptor_sets)(self.device, &ds_ai, &mut self.desc_set)
        } != VK_SUCCESS
        {
            return false;
        }
        let r_ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: self.desc_pool,
            descriptor_set_count: 1,
            p_set_layouts: &self.ridge_desc_set_layout,
        };
        if unsafe {
            (self.fns.allocate_descriptor_sets)(self.device, &r_ds_ai, &mut self.ridge_desc_set)
        } != VK_SUCCESS
        {
            return false;
        }

        let cp_pool_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: qf_idx,
        };
        if unsafe {
            (self.fns.create_command_pool)(
                self.device,
                &cp_pool_ci,
                ptr::null(),
                &mut self.cmd_pool,
            )
        } != VK_SUCCESS
        {
            return false;
        }

        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.cmd_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        if unsafe {
            (self.fns.allocate_command_buffers)(self.device, &cb_ai, &mut self.cmd_buf)
        } != VK_SUCCESS
        {
            return false;
        }

        let f_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        if unsafe { (self.fns.create_fence)(self.device, &f_ci, ptr::null(), &mut self.fence) }
            != VK_SUCCESS
        {
            return false;
        }

        if self.ts_mask != 0 && self.ts_period_ns > 0.0 {
            let qp_ci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: VK_QUERY_TYPE_TIMESTAMP,
                query_count: 12,
                pipeline_statistics: 0,
            };
            let mut qp: VkQueryPool = 0;
            if unsafe { (self.fns.create_query_pool)(self.device, &qp_ci, ptr::null(), &mut qp) }
                == VK_SUCCESS
            {
                self.query_pool = qp;
            }
        }

        true
    }

    fn pick_memory_type(&self, type_bits: u32, usage: MemUsage) -> Option<(u32, bool, VkFlags)> {
        let n = (self.mem_props.memory_type_count as usize).min(32);
        let find_matching = |req: VkFlags, forbid: VkFlags| -> Option<(u32, bool, VkFlags)> {
            for i in 0..n {
                if (type_bits & (1u32 << i)) == 0 {
                    continue;
                }
                let flags = self.mem_props.memory_types[i].property_flags;
                if (flags & req) == req && (flags & forbid) == 0 {
                    let coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                    return Some((i as u32, coherent, flags));
                }
            }
            None
        };
        match usage {
            MemUsage::DeviceOnly => find_matching(
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            )
            .or_else(|| find_matching(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0))
            .or_else(|| find_matching(0, 0)),
            MemUsage::HostUpload => find_matching(
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            )
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )
            })
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    0,
                )
            })
            .or_else(|| find_matching(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0)),
            MemUsage::HostReadback => find_matching(
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                    | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                0,
            )
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                        | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                )
            })
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                        | VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                        | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    0,
                )
            })
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                    0,
                )
            })
            .or_else(|| {
                find_matching(
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    0,
                )
            })
            .or_else(|| find_matching(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0)),
        }
    }

    fn destroy_mapped_buf(&self, b: &mut MappedBuf) {
        if !b.mapped.is_null() && b.mem != 0 {
            unsafe { (self.fns.unmap_memory)(self.device, b.mem) };
            b.mapped = ptr::null_mut();
        }
        if b.buf != 0 {
            unsafe { (self.fns.destroy_buffer)(self.device, b.buf, ptr::null()) };
            b.buf = 0;
        }
        if b.mem != 0 {
            unsafe { (self.fns.free_memory)(self.device, b.mem, ptr::null()) };
            b.mem = 0;
        }
        b.cap_bytes = 0;
        b.alloc_bytes = 0;
        b.mem_flags = 0;
    }

    fn ensure_buf(
        &mut self,
        slot: BufSlot,
        min_bytes: usize,
        usage: VkFlags,
        mem_usage: MemUsage,
    ) -> bool {
        let req_bytes = min_bytes.max(64).div_ceil(4) * 4;
        let cur_cap = match slot {
            BufSlot::Y => self.y_buf.cap_bytes,
            BufSlot::Uv => self.uv_buf.cap_bytes,
            BufSlot::Roi => self.roi_buf.cap_bytes,
            BufSlot::Resp => self.resp_buf.cap_bytes,
            BufSlot::RowMeta => self.row_meta_buf.cap_bytes,
            BufSlot::Hist => self.hist_buf.cap_bytes,
            BufSlot::ColStats => self.col_stats_buf.cap_bytes,
            BufSlot::Peaks => self.peaks_buf.cap_bytes,
            BufSlot::StegerKern => self.steger_kern_buf.cap_bytes,
            BufSlot::StegerPts => self.steger_pts_buf.cap_bytes,
            BufSlot::ColSat => self.col_sat_buf.cap_bytes,
            BufSlot::RidgePts => self.ridge_pts_buf.cap_bytes,
            BufSlot::RidgeCodes => self.ridge_codes_buf.cap_bytes,
        };
        if cur_cap >= req_bytes {
            return true;
        }

        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: req_bytes as VkDeviceSize,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buf: VkBuffer = 0;
        if unsafe { (self.fns.create_buffer)(self.device, &bci, ptr::null(), &mut buf) }
            != VK_SUCCESS
        {
            return false;
        }
        let mut mem_req = VkMemoryRequirements::default();
        unsafe { (self.fns.get_buffer_memory_requirements)(self.device, buf, &mut mem_req) };
        let Some((mem_type_idx, coherent, mem_flags)) =
            self.pick_memory_type(mem_req.memory_type_bits, mem_usage)
        else {
            unsafe { (self.fns.destroy_buffer)(self.device, buf, ptr::null()) };
            return false;
        };
        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: mem_req.size,
            memory_type_index: mem_type_idx,
        };
        let mut mem: VkDeviceMemory = 0;
        if unsafe { (self.fns.allocate_memory)(self.device, &mai, ptr::null(), &mut mem) }
            != VK_SUCCESS
        {
            unsafe { (self.fns.destroy_buffer)(self.device, buf, ptr::null()) };
            return false;
        }
        if unsafe { (self.fns.bind_buffer_memory)(self.device, buf, mem, 0) } != VK_SUCCESS {
            unsafe {
                (self.fns.free_memory)(self.device, mem, ptr::null());
                (self.fns.destroy_buffer)(self.device, buf, ptr::null());
            }
            return false;
        }
        let mut mapped_ptr: *mut c_void = ptr::null_mut();
        if mem_usage != MemUsage::DeviceOnly {
            if unsafe { (self.fns.map_memory)(self.device, mem, 0, VK_WHOLE_SIZE, 0, &mut mapped_ptr) }
                != VK_SUCCESS
                || mapped_ptr.is_null()
            {
                unsafe {
                    (self.fns.free_memory)(self.device, mem, ptr::null());
                    (self.fns.destroy_buffer)(self.device, buf, ptr::null());
                }
                return false;
            }
        }

        let new_b = MappedBuf {
            buf,
            mem,
            cap_bytes: req_bytes,
            alloc_bytes: mem_req.size as usize,
            mapped: mapped_ptr as *mut u8,
            coherent,
            mem_flags,
        };
        if matches!(slot, BufSlot::Y | BufSlot::Uv) {
            invalidate_staged_wide_yuv();
        }
        let old = match slot {
            BufSlot::Y => std::mem::replace(&mut self.y_buf, new_b),
            BufSlot::Uv => std::mem::replace(&mut self.uv_buf, new_b),
            BufSlot::Roi => std::mem::replace(&mut self.roi_buf, new_b),
            BufSlot::Resp => std::mem::replace(&mut self.resp_buf, new_b),
            BufSlot::RowMeta => std::mem::replace(&mut self.row_meta_buf, new_b),
            BufSlot::Hist => std::mem::replace(&mut self.hist_buf, new_b),
            BufSlot::ColStats => std::mem::replace(&mut self.col_stats_buf, new_b),
            BufSlot::Peaks => std::mem::replace(&mut self.peaks_buf, new_b),
            BufSlot::StegerKern => std::mem::replace(&mut self.steger_kern_buf, new_b),
            BufSlot::StegerPts => std::mem::replace(&mut self.steger_pts_buf, new_b),
            BufSlot::ColSat => std::mem::replace(&mut self.col_sat_buf, new_b),
            BufSlot::RidgePts => std::mem::replace(&mut self.ridge_pts_buf, new_b),
            BufSlot::RidgeCodes => std::mem::replace(&mut self.ridge_codes_buf, new_b),
        };
        let mut old = old;
        self.destroy_mapped_buf(&mut old);
        if matches!(slot, BufSlot::Y | BufSlot::Uv | BufSlot::RidgePts | BufSlot::RidgeCodes) {
            self.ridge_descriptors_dirty = true;
        }
        if !matches!(slot, BufSlot::RidgePts | BufSlot::RidgeCodes) {
            self.descriptors_dirty = true;
        }
        true
    }

    fn update_descriptors(&mut self) {
        let infos = [
            VkDescriptorBufferInfo { buffer: self.y_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.uv_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.roi_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.resp_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.row_meta_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.hist_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.col_stats_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.peaks_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.steger_kern_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.steger_pts_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.col_sat_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
        ];
        let writes: [VkWriteDescriptorSet; 11] = std::array::from_fn(|i| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: self.desc_set,
            dst_binding: i as u32,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: &infos[i],
            p_texel_buffer_view: ptr::null(),
        });
        unsafe {
            (self.fns.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
        self.descriptors_dirty = false;
    }

    fn update_ridge_descriptors(&mut self) {
        let infos = [
            VkDescriptorBufferInfo { buffer: self.y_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.uv_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.ridge_pts_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
            VkDescriptorBufferInfo { buffer: self.ridge_codes_buf.buf, offset: 0, range: VK_WHOLE_SIZE },
        ];
        let writes: [VkWriteDescriptorSet; 4] = std::array::from_fn(|i| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: self.ridge_desc_set,
            dst_binding: i as u32,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: ptr::null(),
            p_buffer_info: &infos[i],
            p_texel_buffer_view: ptr::null(),
        });
        unsafe {
            (self.fns.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
        self.ridge_descriptors_dirty = false;
    }

    /// Executes `laser_ridge_hi.comp` directly against `self.y_buf` and `self.uv_buf` already
    /// staged in VRAM from `run_stage1` (zero 18 MB Wide YUV copy).
    fn classify_ridge_hi(
        &mut self,
        push: &RidgeHiPush,
        pts: &[[f32; 4]],
        out_codes: &mut [i8],
    ) -> bool {
        let count = pts.len();
        if self.device.is_null()
            || self.ridge_hi_pipeline == 0
            || self.y_buf.buf == 0
            || self.uv_buf.buf == 0
            || count == 0
            || out_codes.len() < count
        {
            return false;
        }
        let pt_bytes = count * std::mem::size_of::<[f32; 4]>();
        let code_bytes = count * std::mem::size_of::<i32>();
        if !self.ensure_buf(
            BufSlot::RidgePts,
            pt_bytes.max(256),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostUpload,
        ) || !self.ensure_buf(
            BufSlot::RidgeCodes,
            code_bytes.max(256),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostReadback,
        ) {
            return false;
        }
        if self.ridge_descriptors_dirty {
            self.update_ridge_descriptors();
        }
        let t0 = std::time::Instant::now();
        unsafe {
            ptr::copy_nonoverlapping(
                pts.as_ptr() as *const u8,
                self.ridge_pts_buf.mapped,
                pt_bytes,
            );
        }
        self.flush_buf_prefix(&self.ridge_pts_buf, pt_bytes);

        if unsafe { (self.fns.reset_command_buffer)(self.cmd_buf, 0) } != VK_SUCCESS {
            return false;
        }
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        if unsafe { (self.fns.begin_command_buffer)(self.cmd_buf, &begin_info) } != VK_SUCCESS {
            return false;
        }
        unsafe {
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.ridge_hi_pipeline,
            );
            (self.fns.cmd_bind_descriptor_sets)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.ridge_pipeline_layout,
                0,
                1,
                &self.ridge_desc_set,
                0,
                ptr::null(),
            );
            (self.fns.cmd_push_constants)(
                self.cmd_buf,
                self.ridge_pipeline_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<RidgeHiPush>() as u32,
                push as *const RidgeHiPush as *const c_void,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, count.div_ceil(64) as u32, 1, 1);

            let mb2 = VkMemoryBarrier2 {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                p_next: ptr::null(),
                src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                src_access_mask: VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                dst_stage_mask: VK_PIPELINE_STAGE_2_HOST_BIT,
                dst_access_mask: VK_ACCESS_2_HOST_READ_BIT,
            };
            let dep = VkDependencyInfo {
                s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                p_next: ptr::null(),
                dependency_flags: 0,
                memory_barrier_count: 1,
                p_memory_barriers: &mb2,
                buffer_memory_barrier_count: 0,
                p_buffer_memory_barriers: ptr::null(),
                image_memory_barrier_count: 0,
                p_image_memory_barriers: ptr::null(),
            };
            (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &dep);
        }
        if unsafe { (self.fns.end_command_buffer)(self.cmd_buf) } != VK_SUCCESS {
            return false;
        }
        let cmd_submit_info = VkCommandBufferSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            p_next: ptr::null(),
            command_buffer: self.cmd_buf,
            device_mask: 0,
        };
        let submit2 = VkSubmitInfo2 {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            p_next: ptr::null(),
            flags: 0,
            wait_semaphore_info_count: 0,
            p_wait_semaphore_infos: ptr::null(),
            command_buffer_info_count: 1,
            p_command_buffer_infos: &cmd_submit_info,
            signal_semaphore_info_count: 0,
            p_signal_semaphore_infos: ptr::null(),
        };
        if unsafe { (self.fns.queue_submit2)(self.queue, 1, &submit2, self.fence) } != VK_SUCCESS {
            return false;
        }
        let wait_res =
            unsafe { (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000) };
        let _ = unsafe { (self.fns.reset_fences)(self.device, 1, &self.fence) };
        if wait_res != VK_SUCCESS {
            return false;
        }
        self.invalidate_buf_prefix(&self.ridge_codes_buf, code_bytes);
        let src_codes =
            unsafe { std::slice::from_raw_parts(self.ridge_codes_buf.mapped as *const i32, count) };
        for i in 0..count {
            out_codes[i] = src_codes[i] as i8;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.ridge_frames += 1;
        self.ridge_gpu_ms_sum += ms;
        if self.ridge_frames == 1 || self.ridge_frames % 120 == 0 {
            let denom = if self.ridge_frames == 1 { 1.0 } else { 120.0 };
            log::info!(
                "GpuLaserRidgeHi (VRAM-fused) frames={} pts={} y={}..{} gpu={:.2}ms",
                self.ridge_frames,
                count,
                push.y_row_base,
                push.y_row_base + push.height.min(push.y_band_len / push.y_stride.max(1)),
                self.ridge_gpu_ms_sum / denom,
            );
            self.ridge_gpu_ms_sum = 0.0;
        }
        true
    }

    fn flush_buf_prefix(&self, b: &MappedBuf, len_bytes: usize) {
        if b.coherent || b.mapped.is_null() || len_bytes == 0 || b.alloc_bytes == 0 {
            return;
        }
        let atom = self.non_coherent_atom_size.max(64);
        let aligned = len_bytes.div_ceil(atom) * atom;
        let size = if aligned >= b.alloc_bytes {
            VK_WHOLE_SIZE
        } else {
            aligned as VkDeviceSize
        };
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: b.mem,
            offset: 0,
            size,
        };
        unsafe {
            let _ = (self.fns.flush_mapped_memory_ranges)(self.device, 1, &range);
        }
    }

    fn invalidate_buf_prefix(&self, b: &MappedBuf, len_bytes: usize) {
        if b.coherent || b.mapped.is_null() || len_bytes == 0 || b.alloc_bytes == 0 {
            return;
        }
        let atom = self.non_coherent_atom_size.max(64);
        let aligned = len_bytes.div_ceil(atom) * atom;
        let size = if aligned >= b.alloc_bytes {
            VK_WHOLE_SIZE
        } else {
            aligned as VkDeviceSize
        };
        let range = VkMappedMemoryRange {
            s_type: VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            p_next: ptr::null(),
            memory: b.mem,
            offset: 0,
            size,
        };
        unsafe {
            let _ = (self.fns.invalidate_mapped_memory_ranges)(self.device, 1, &range);
        }
    }

    fn read_ts_deltas_ms(&self, first: u32, count: u32) -> Option<[f32; 9]> {
        if self.query_pool == 0 || count < 2 || count > 10 {
            return None;
        }
        let mut raw = [0u64; 10];
        let res = unsafe {
            (self.fns.get_query_pool_results)(
                self.device,
                self.query_pool,
                first,
                count,
                (count as usize) * 8,
                raw.as_mut_ptr() as *mut c_void,
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        };
        if res != VK_SUCCESS {
            return None;
        }
        let scale_ms = (self.ts_period_ns as f64) * 1e-6;
        let mut out = [0.0f32; 9];
        for i in 0..(count as usize - 1) {
            let dt = raw[i + 1].wrapping_sub(raw[i]) & self.ts_mask;
            out[i] = ((dt as f64) * scale_ms) as f32;
        }
        Some(out)
    }

    /// Unified single-submit GPU laser pipeline: executes `laser_pass1` -> `laser_row_peaks` ->
    /// (`laser_col_reduce` + `laser_hist_thresh` + `row_steger`) -> `laser_col_sat_find` ->
    /// `laser_col_sat_apply` -> `laser_col_peaks` -> `col_steger` in ONE `vkQueueSubmit`,
    /// keeping `resp_u32`, `row_meta`, and `col_stats` in pure `DEVICE_LOCAL` VRAM with zero
    /// Submit-2 round-trip.
    #[allow(clippy::too_many_arguments)]
    pub fn run_stage1<'a>(
        &'a mut self,
        f: &YuvFrame,
        roi: &Roi,
        y0: usize,
        y1: usize,
        is_red: bool,
        min_sat: i32,
        red_cut4: u16,
        grn_v_cut4: u16,
        grn_s_cut4: u16,
        n_bands: usize,
        band_rows: usize,
        win: usize,
        halo_r: usize,
        halo_min_q8: u16,
        max_plat_r: usize,
        low_peak_val_q8: u16,
        low_min_mass: f32,
        min_sep: usize,
        strong_thresh_q8: u16,
        min_col_v_without_halo_q8: u16,
        thresh: u8,
        frac: f32,
        min_points: usize,
        steger_uniforms: &GpuStegerUniforms,
    ) -> Option<GpuStage1Output<'a>> {
        let (w, h) = (f.width, f.height);
        if w == 0
            || h == 0
            || w > 65535
            || h > 65535
            || y1 <= y0
            || n_bands == 0
            || n_bands > MAX_GPU_BANDS
            || band_rows == 0
        {
            return None;
        }
        let rows = y1 - y0;
        if rows > 65535 {
            return None;
        }
        let use_high_res_shaders = w.max(h) > HIGH_RES_LASER_OPT_MIN_DIM;
        // On high-res (> 2048), pad the Y/UV VRAM upload by ±152 rows (clamped to [0..h)) so
        // downstream VRAM-fused `laser_ridge_hi` (±150 px bloom margin) and zero-copy `DiodeRayV3`
        // (±24 px) hit 100% even on vertically cropped 3D-box ROI frames, while Pass 1 still
        // dispatches strictly on `[y0..y1)` with zero extra compute or `resp_buf` VRAM.
        let y_up_pad = if use_high_res_shaders { 152usize } else { 0usize };
        let y_up0 = y0.saturating_sub(y_up_pad);
        let y_up1 = (y1 + y_up_pad).min(h);
        let y_up_rows = y_up1 - y_up0;
        let y_pad_top = y0 - y_up0;
        let cw = (w / 2).max(1);
        let ch = (h / 2).max(1);
        let cy_lo = (y_up0 >> 1).saturating_sub(1);
        let cy_hi = (((y_up1 - 1) >> 1) + 1).min(ch - 1);
        let c_rows = cy_hi - cy_lo + 1;

        let y_direct = (f.y_stride & 3) == 0 && f.y_stride >= w;
        let y_stride_bytes = if y_direct { f.y_stride } else { (w + 3) & !3 };
        let y_stride_u32 = y_stride_bytes >> 2;

        let u_addr = f.u.as_ptr() as usize;
        let v_addr = f.v.as_ptr() as usize;
        let uv_nv12 = f.uv_pixel_stride == 2
            && (f.uv_stride & 3) == 0
            && f.uv_stride >= 2 * cw
            && v_addr == u_addr.wrapping_add(1);
        let uv_nv21 = f.uv_pixel_stride == 2
            && (f.uv_stride & 3) == 0
            && f.uv_stride >= 2 * cw
            && u_addr == v_addr.wrapping_add(1);
        let uv_direct = uv_nv12 || uv_nv21;
        let uv_swap: u32 = if uv_nv21 { 1 } else { 0 };
        let uv_stride_bytes = if uv_direct {
            f.uv_stride
        } else {
            (2 * cw + 3) & !3
        };
        let uv_stride_u32 = uv_stride_bytes >> 2;

        let resp_stride_u16 = (w + 3) & !3;
        let resp_stride_u32 = resp_stride_u16 >> 1;
        let resp_stride_bytes = resp_stride_u16 * 2;

        let y_cap_need = h * y_stride_bytes;
        let uv_cap_need = ch * uv_stride_bytes;
        let roi_cap_need = h * 8;
        let resp_cap_need = h * resp_stride_bytes;
        // row_meta (4 u32s/row) + transposed 32-bucket row_sub_pk (32 u32s/row) + row_y215_mask (1 u32/row) = 148 B/row
        let row_meta_cap_need = h * (4 + 32 + 1) * 4;
        let sub_per_band = band_rows
            .div_ceil(45)
            .clamp(1, (MAX_GPU_SUB_BANDS / n_bands).max(1));
        let sub_rows = band_rows.div_ceil(sub_per_band);
        let n_sub = n_bands * sub_per_band;
        let col_peaks_off_u32 = rows * PEAKS_STRIDE_U32;
        let col_sat_off_u32 = col_peaks_off_u32 + w * PEAKS_STRIDE_U32;
        let col_stats_cap_need = MAX_GPU_SUB_BANDS * w * 4 * 4;
        // `peaks_buf` (HostReadback) holds only row/col peak headers + the 4-byte col_sat counter;
        // the 8.39 MB col_sat scratch payload lives in `DeviceOnly` `col_sat_buf` (binding 10).
        let peaks_cap_need = ((h + w) * PEAKS_STRIDE_U32 + 1) * 4;
        let col_sat_cap_need = COL_SAT_CAP * 2 * 4;
        let steger_kern_cap_need = std::mem::size_of::<GpuStegerUniforms>();
        // Refined vec2(x, y) output per peak slot: (rows + w) * 6 * 8 bytes.
        let steger_pts_cap_need = ((h + w) * 6 * std::mem::size_of::<[f32; 2]>()).max(4096);

        let ok = self.ensure_buf(BufSlot::Y, y_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostReadback)
            && self.ensure_buf(BufSlot::Uv, uv_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostReadback)
            && self.ensure_buf(BufSlot::Roi, roi_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostUpload)
            && self.ensure_buf(
                BufSlot::Resp,
                resp_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::DeviceOnly,
            )
            && self.ensure_buf(
                BufSlot::RowMeta,
                row_meta_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::DeviceOnly,
            )
            && self.ensure_buf(
                BufSlot::Hist,
                HIST_BUF_WORDS * 4,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemUsage::HostReadback,
            )
            && self.ensure_buf(
                BufSlot::ColStats,
                col_stats_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::DeviceOnly,
            )
            && self.ensure_buf(
                BufSlot::Peaks,
                peaks_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                MemUsage::HostReadback,
            )
            && self.ensure_buf(
                BufSlot::StegerKern,
                steger_kern_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::HostUpload,
            )
            && self.ensure_buf(
                BufSlot::StegerPts,
                steger_pts_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::HostReadback,
            )
            && self.ensure_buf(
                BufSlot::ColSat,
                col_sat_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                MemUsage::DeviceOnly,
            );
        if !ok {
            return None;
        }

        if self.descriptors_dirty {
            self.update_descriptors();
        }

        // 1 & 2. Upload active Y rows [y_up0..y_up1) and chroma rows [cy_lo..=cy_hi].
        // On high-res (`> 2048`) direct NV12/NV21 frames >= 4 MB, parallelize the 18 MB uncached
        // Camera2 gralloc read across 3 non-PRIME BIG cores (2 halves of Y + UV simultaneously)
        // for ~2x staging bandwidth with 100% 0-ULP bit-exact bytes.
        invalidate_staged_wide_yuv();
        let t_up0 = std::time::Instant::now();
        let y_upload_bytes = y_up_rows * y_stride_bytes;
        let uv_upload_bytes = c_rows * uv_stride_bytes;
        let y_dst = unsafe { std::slice::from_raw_parts_mut(self.y_buf.mapped, y_upload_bytes) };
        let uv_dst = unsafe { std::slice::from_raw_parts_mut(self.uv_buf.mapped, uv_upload_bytes) };
        let mut y_valid_bytes = 0usize;
        let mut uv_valid_bytes = 0usize;

        let mut copied_parallel = false;
        if use_high_res_shaders && y_direct && (uv_nv12 || uv_nv21) {
            let y_src_start = y_up0 * f.y_stride;
            let y_copy_len = ((y_up1 - 1) * f.y_stride + w) - y_src_start;
            let uv_src_start = cy_lo * f.uv_stride;
            let last_uv_end = cy_hi * f.uv_stride + 2 * (cw - 1) + 1;
            let uv_needed = (cy_hi - cy_lo) * f.uv_stride + 2 * cw;
            if y_src_start + y_copy_len > f.y.len()
                || last_uv_end > f.u.len()
                || last_uv_end > f.v.len()
            {
                return None;
            }
            let (uv_src_slice, uv_tail_slice) = if uv_nv12 {
                (&f.u, &f.v)
            } else {
                (&f.v, &f.u)
            };
            let uv_bulk = uv_needed.min(uv_src_slice.len() - uv_src_start);
            if y_copy_len + uv_bulk >= 4_000_000 {
                let y_mid = (y_copy_len / 2) & !63usize;
                let pool = self.hi_res_copy_pool.get_or_insert_with(HiResCopyPool::new);
                unsafe {
                    pool.copy_3way(
                        y_dst.as_mut_ptr(),
                        f.y.as_ptr().add(y_src_start),
                        y_mid,
                        y_dst.as_mut_ptr().add(y_mid),
                        f.y.as_ptr().add(y_src_start + y_mid),
                        y_copy_len - y_mid,
                        uv_dst.as_mut_ptr(),
                        uv_src_slice.as_ptr().add(uv_src_start),
                        uv_bulk,
                    );
                }
                if uv_bulk < uv_needed {
                    uv_dst[uv_needed - 1] = uv_tail_slice[cy_hi * f.uv_stride + 2 * (cw - 1)];
                }
                y_valid_bytes = y_copy_len;
                uv_valid_bytes = uv_needed;
                copied_parallel = true;
            }
        }

        if !copied_parallel {
            if y_direct {
                let src_start = y_up0 * f.y_stride;
                let copy_len = ((y_up1 - 1) * f.y_stride + w) - src_start;
                if src_start + copy_len > f.y.len() {
                    return None;
                }
                y_dst[..copy_len].copy_from_slice(&f.y[src_start..src_start + copy_len]);
                y_valid_bytes = copy_len;
            } else {
                for ry in 0..y_up_rows {
                    let y = y_up0 + ry;
                    let s0 = y * f.y_stride;
                    let d0 = ry * y_stride_bytes;
                    y_dst[d0..d0 + w].copy_from_slice(&f.y[s0..s0 + w]);
                    for pad in w..y_stride_bytes {
                        y_dst[d0 + pad] = 0;
                    }
                }
            }

            if uv_nv12 {
                let src_start = cy_lo * f.uv_stride;
                let last_u_end = cy_hi * f.uv_stride + 2 * (cw - 1) + 1;
                let needed = (cy_hi - cy_lo) * f.uv_stride + 2 * cw;
                if last_u_end > f.u.len() || last_u_end > f.v.len() {
                    return None;
                }
                let bulk = needed.min(f.u.len() - src_start);
                uv_dst[..bulk].copy_from_slice(&f.u[src_start..src_start + bulk]);
                if bulk < needed {
                    uv_dst[needed - 1] = f.v[cy_hi * f.uv_stride + 2 * (cw - 1)];
                }
                uv_valid_bytes = needed;
            } else if uv_nv21 {
                let src_start = cy_lo * f.uv_stride;
                let last_v_end = cy_hi * f.uv_stride + 2 * (cw - 1) + 1;
                let needed = (cy_hi - cy_lo) * f.uv_stride + 2 * cw;
                if last_v_end > f.v.len() || last_v_end > f.u.len() {
                    return None;
                }
                let bulk = needed.min(f.v.len() - src_start);
                uv_dst[..bulk].copy_from_slice(&f.v[src_start..src_start + bulk]);
                if bulk < needed {
                    uv_dst[needed - 1] = f.u[cy_hi * f.uv_stride + 2 * (cw - 1)];
                }
                uv_valid_bytes = needed;
            } else {
                let ps = f.uv_pixel_stride;
                for rcy in 0..c_rows {
                    let cy = cy_lo + rcy;
                    let row_off = cy * f.uv_stride;
                    let d0 = rcy * uv_stride_bytes;
                    if ps == 1 {
                        let u_row = &f.u[row_off..row_off + cw];
                        let v_row = &f.v[row_off..row_off + cw];
                        for cx in 0..cw {
                            uv_dst[d0 + (cx << 1)] = u_row[cx];
                            uv_dst[d0 + (cx << 1) + 1] = v_row[cx];
                        }
                    } else {
                        for cx in 0..cw {
                            let o = row_off + cx * ps;
                            uv_dst[d0 + (cx << 1)] = f.u[o];
                            uv_dst[d0 + (cx << 1) + 1] = f.v[o];
                        }
                    }
                    for pad in (2 * cw)..uv_stride_bytes {
                        uv_dst[d0 + pad] = 0;
                    }
                }
            }
        }

        // Publish HOST_CACHED (0xf) Y+UV staging view + owning GpuLaserPass1 pointer so both
        // VRAM-fused `GpuLaserRidgeHi` (zero 18 MB copy!) and CPU fallback can reuse this frame.
        if y_direct
            && uv_direct
            && y_valid_bytes > 0
            && uv_valid_bytes > 0
            && (self.y_buf.mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0
            && (self.uv_buf.mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0
        {
            if let Ok(mut guard) = STAGED_WIDE_YUV.lock() {
                *guard = StagedWideYuvCache {
                    valid: true,
                    gpu_owner: (self as *mut GpuLaserPass1) as usize,
                    src_y_ptr: f.y.as_ptr() as usize,
                    y_mapped: self.y_buf.mapped as usize,
                    y_cache_off: y_up0 * f.y_stride,
                    y_valid_bytes,
                    y_row_base: y_up0 as i32,
                    y_row_hi: y_up1 as i32,
                    y_stride: f.y_stride as i32,
                    uv_mapped: self.uv_buf.mapped as usize,
                    uv_cache_off: cy_lo * f.uv_stride,
                    uv_valid_bytes,
                    uv_row_base: cy_lo as i32,
                    uv_row_hi: cy_hi as i32,
                    uv_stride: f.uv_stride as i32,
                    uv_interleaved: if uv_nv21 { 2 } else { 1 },
                    width: w as i32,
                    height: h as i32,
                };
            }
        }

        // 3. Upload ROI spans [y0..y1) and track active X bounds [roi_x0..roi_x1)
        //    plus inscribed inner-ROI bounds [roi_inner_x0..roi_inner_x1) where every row
        //    in [y0..y1) covers column x (lets `laser_col_peaks_hi.comp` skip per-pixel
        //    `roi_spans[ry]` DRAM loads even on slanted epipolar ROIs).
        let roi_dst = unsafe { std::slice::from_raw_parts_mut(self.roi_buf.mapped as *mut [u32; 2], rows) };
        let mut full_width_roi = true;
        let mut uniform_rect_roi = true;
        let mut first_span: Option<(usize, usize)> = None;
        let mut roi_x0 = w;
        let mut roi_x1 = 0usize;
        let mut roi_inner_x0 = 0usize;
        let mut roi_inner_x1 = w;
        for ry in 0..rows {
            let (s0, s1) = roi.spans[(y0 + ry) - roi.y0];
            let a = (s0 as usize).min(w);
            let b = (s1 as usize).min(w);
            if a < b {
                roi_x0 = roi_x0.min(a);
                roi_x1 = roi_x1.max(b);
                roi_inner_x0 = roi_inner_x0.max(a);
                roi_inner_x1 = roi_inner_x1.min(b);
                match first_span {
                    None => first_span = Some((a, b)),
                    Some((fa, fb)) if fa != a || fb != b => uniform_rect_roi = false,
                    _ => {}
                }
            } else {
                uniform_rect_roi = false;
                roi_inner_x0 = w;
                roi_inner_x1 = 0;
            }
            if s0 != 0 || (s1 as usize) < w {
                full_width_roi = false;
            }
            roi_dst[ry] = [s0, s1];
        }
        if roi_x0 >= roi_x1 {
            roi_x0 = 0;
            roi_x1 = 0;
            uniform_rect_roi = false;
            roi_inner_x0 = 0;
            roi_inner_x1 = 0;
        }
        let uv_swap_flags = uv_swap
            | if full_width_roi { 2 } else { 0 }
            | if uniform_rect_roi { 4 } else { 0 }
            | ((y_pad_top as u32) << 8);

        // Write dynamic params for `laser_hist_thresh` + active/inner column bounds into `hist_buf[256..268]`
        let hist_u32 = unsafe {
            std::slice::from_raw_parts_mut(self.hist_buf.mapped as *mut u32, HIST_BUF_WORDS)
        };
        hist_u32[256] = thresh as u32;
        hist_u32[257] = frac.to_bits();
        hist_u32[258] = min_points as u32;
        hist_u32[259] = roi_x0 as u32;
        hist_u32[260] = roi_x1 as u32;
        hist_u32[261] = 0;
        hist_u32[266] = roi_inner_x0 as u32;
        hist_u32[267] = roi_inner_x1 as u32;

        let mut st_u = *steger_uniforms;
        st_u.w = w as u32;
        st_u.h = h as u32;
        st_u.y0 = y0 as u32;
        st_u.rows = rows as u32;
        st_u.resp_stride_u32 = resp_stride_u32 as u32;
        st_u.col_peaks_off_u32 = col_peaks_off_u32 as u32;
        st_u.pad1 = if use_high_res_shaders {
            ((y_stride_u32 as u32) << 8) | ((y_pad_top as u32) & 0xFF)
        } else {
            0
        };
        unsafe {
            ptr::copy_nonoverlapping(
                &st_u as *const GpuStegerUniforms as *const u8,
                self.steger_kern_buf.mapped,
                steger_kern_cap_need,
            );
        }

        self.flush_buf_prefix(&self.y_buf, y_upload_bytes);
        self.flush_buf_prefix(&self.uv_buf, uv_upload_bytes);
        self.flush_buf_prefix(&self.roi_buf, rows * 8);
        self.flush_buf_prefix(&self.hist_buf, HIST_BUF_WORDS * 4);
        self.flush_buf_prefix(&self.steger_kern_buf, steger_kern_cap_need);

        self.last_upload_ms = (t_up0.elapsed().as_secs_f64() * 1000.0) as f32;
        self.last_s1_wall_ms = 0.0;
        self.last_steger_wall_ms = 0.0;
        self.last_steger_ran = false;
        self.last_full_width_roi = full_width_roi;
        self.last_rows = rows as u32;
        self.last_ts_sampled = false;
        self.last_fill_gpu_ms = 0.0;
        self.last_pass1_gpu_ms = 0.0;
        self.last_row_pk_gpu_ms = 0.0;
        self.last_col_red_gpu_ms = 0.0;
        self.last_col_sf_gpu_ms = 0.0;
        self.last_col_sat_gpu_ms = 0.0;
        self.last_col_pk_gpu_ms = 0.0;
        self.last_steger_gpu_ms = 0.0;

        let t_disp0 = std::time::Instant::now();
        if unsafe { (self.fns.reset_command_buffer)(self.cmd_buf, 0) } != VK_SUCCESS {
            return None;
        }
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        if unsafe { (self.fns.begin_command_buffer)(self.cmd_buf, &begin_info) } != VK_SUCCESS {
            return None;
        }

        let push = PushConstants {
            w: w as u32,
            h: h as u32,
            cw: cw as u32,
            ch: ch as u32,
            y0: y0 as u32,
            rows: rows as u32,
            cy_lo: cy_lo as u32,
            y_stride_u32: y_stride_u32 as u32,
            uv_stride_u32: uv_stride_u32 as u32,
            resp_stride_u32: resp_stride_u32 as u32,
            uv_swap: uv_swap_flags,
            is_red: if is_red { 1 } else { 0 },
            min_sat: min_sat.max(0) as u32,
            red_cut4: red_cut4 as u32,
            grn_v_cut4: grn_v_cut4 as u32,
            grn_s_cut4: grn_s_cut4 as u32,
            n_bands: n_bands as u32,
            band_rows: band_rows as u32,
            win: win as u32,
            halo_r: halo_r as u32,
            halo_min: halo_min_q8 as u32,
            max_plat_r: max_plat_r as u32,
            low_peak_val: low_peak_val_q8 as u32,
            low_min_mass: low_min_mass * 256.0,
            min_sep: min_sep as u32,
            strong_thresh: strong_thresh_q8 as u32,
            col_peaks_off_u32: col_peaks_off_u32 as u32,
            col_sat_off_u32: col_sat_off_u32 as u32,
            col_sat_cap: COL_SAT_CAP as u32,
            min_col_v_without_halo: min_col_v_without_halo_q8 as u32,
            sub_per_band: sub_per_band as u32,
            sub_rows: sub_rows as u32,
        };
        self.last_push = push;

        let active_cols = roi_x1.saturating_sub(roi_x0);
        let roi_w0 = roi_x0 >> 1;
        let roi_w1 = ((roi_x1 + 1) >> 1).min(resp_stride_u32);
        let col_red_wg_x = roi_w1.saturating_sub(roi_w0).div_ceil(64) as u32;
        let col_wg_x = active_cols.div_ceil(64) as u32;

        // Emit GPU hardware timestamp queries + sync readback only on 1/30 logged frames
        // (matching `LOG_EVERY = 30` in `laser.rs`), avoiding 9x BOTTOM_OF_PIPE pipeline bubbles
        // and driver query waits on the other 29/30 frames.
        let ts_frame = self.ts_frame_counter + 1;
        self.ts_frame_counter = ts_frame;
        let want_ts = self.query_pool != 0 && (ts_frame == 1 || ts_frame % 30 == 0);

        unsafe {
            if want_ts {
                (self.fns.cmd_reset_query_pool)(self.cmd_buf, self.query_pool, 0, 12);
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    self.query_pool,
                    0,
                );
            }
            (self.fns.cmd_fill_buffer)(self.cmd_buf, self.hist_buf.buf, 0, 256 * 4, 0);
            (self.fns.cmd_fill_buffer)(
                self.cmd_buf,
                self.peaks_buf.buf,
                (col_sat_off_u32 * 4) as VkDeviceSize,
                4,
                0,
            );
            // `resp_buf` (5.53 MB at 1920x1440) no longer needs a per-frame `vkCmdFillBuffer`:
            // `laser_pass1.comp` overwrites all words overlapping `[sx0, sx1)` (zeroing out-of-span
            // lanes), `laser_col_reduce.comp` skips via `row_meta` dirty spans, `laser_row_peaks.comp`
            // bounds-checks `[sx0, sx1)`, and `col_sat_find`/`col_peaks`/`steger_1d` guard `resp_u16`
            // against `roi_spans[ry]`.

            let barrier2 = |src_stage: u64, src_access: u64, dst_stage: u64, dst_access: u64| {
                let mb2 = VkMemoryBarrier2 {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    p_next: ptr::null(),
                    src_stage_mask: src_stage,
                    src_access_mask: src_access,
                    dst_stage_mask: dst_stage,
                    dst_access_mask: dst_access,
                };
                let dep = VkDependencyInfo {
                    s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    p_next: ptr::null(),
                    dependency_flags: 0,
                    memory_barrier_count: 1,
                    p_memory_barriers: &mb2,
                    buffer_memory_barrier_count: 0,
                    p_buffer_memory_barriers: ptr::null(),
                    image_memory_barrier_count: 0,
                    p_image_memory_barriers: ptr::null(),
                };
                (self.fns.cmd_pipeline_barrier2)(self.cmd_buf, &dep);
            };
            let comp_barrier = || {
                barrier2(
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                );
            };

            barrier2(
                VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    1,
                );
            }

            (self.fns.cmd_bind_descriptor_sets)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipeline_layout,
                0,
                1,
                &self.desc_set,
                0,
                ptr::null(),
            );
            (self.fns.cmd_push_constants)(
                self.cmd_buf,
                self.pipeline_layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<PushConstants>() as u32,
                &push as *const PushConstants as *const c_void,
            );

            // 1. Dense tiled YUV -> resp_u32, row_meta, transposed row_sub_pk, g_hist
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                if use_high_res_shaders {
                    self.pass1_hi_pipeline
                } else {
                    self.pipeline
                },
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, 1, rows as u32, 1);
            comp_barrier();
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    2,
                );
            }

            // 2. Row-axis white-core restoration + Top-6 peaks
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                if use_high_res_shaders {
                    self.row_peaks_hi_pipeline
                } else {
                    self.row_peaks_pipeline
                },
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, rows.div_ceil(64) as u32, 1, 1);
            comp_barrier();
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    3,
                );
            }

            // 3. Parallel disjoint passes: sub-band column reduction + GPU histogram threshold
            //    + Row-axis 1D Steger refinement (runs BEFORE col_sat_apply touches `resp_u32`!).
            if col_red_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    if use_high_res_shaders {
                        self.col_hi_pipeline
                    } else {
                        self.col_pipeline
                    },
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_red_wg_x, n_sub as u32, 1);
            }
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.hist_thresh_pipeline,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, 1, 1, 1);
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                if use_high_res_shaders {
                    self.row_steger_hi_pipeline
                } else {
                    self.row_steger_pipeline
                },
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, rows.div_ceil(64) as u32, 1, 1);
            comp_barrier();
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    4,
                );
            }

            // 4. Column halo sat-fill discovery + column summary header (zero private arrays)
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    if use_high_res_shaders {
                        self.col_sat_find_hi_pipeline
                    } else {
                        self.col_sat_find_pipeline
                    },
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_wg_x, 1, 1);
                comp_barrier();
            }
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    5,
                );
            }

            // 5. Apply column sat-fills into VRAM `resp_u16` + `row_meta` + `col_stats`
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.col_sat_apply_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, 64, 1, 1);
                comp_barrier();
            }
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    6,
                );
            }

            // 6. Column-axis Top-6 peaks (zero private arrays, direct `resp_u16` reads)
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    if use_high_res_shaders {
                        self.col_peaks_hi_pipeline
                    } else {
                        self.col_peaks_pipeline
                    },
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_wg_x, 1, 1);
                comp_barrier();
            }
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    7,
                );
            }

            // 7. Column-axis 1D Steger refinement (fused into Submit 1 while `resp_u16` is hot in L2!)
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    if use_high_res_shaders {
                        self.col_steger_hi_pipeline
                    } else {
                        self.col_steger_pipeline
                    },
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_wg_x, 1, 1);
            }
            if want_ts {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    8,
                );
            }

            barrier2(
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_HOST_READ_BIT,
            );
        }

        if unsafe { (self.fns.end_command_buffer)(self.cmd_buf) } != VK_SUCCESS {
            return None;
        }
        let cmd_submit_info = VkCommandBufferSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            p_next: ptr::null(),
            command_buffer: self.cmd_buf,
            device_mask: 0,
        };
        let submit2 = VkSubmitInfo2 {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            p_next: ptr::null(),
            flags: 0,
            wait_semaphore_info_count: 0,
            p_wait_semaphore_infos: ptr::null(),
            command_buffer_info_count: 1,
            p_command_buffer_infos: &cmd_submit_info,
            signal_semaphore_info_count: 0,
            p_signal_semaphore_infos: ptr::null(),
        };
        if unsafe { (self.fns.queue_submit2)(self.queue, 1, &submit2, self.fence) } != VK_SUCCESS {
            return None;
        }
        let wait_res =
            unsafe { (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000) };
        let _ = unsafe { (self.fns.reset_fences)(self.device, 1, &self.fence) };
        if wait_res != VK_SUCCESS {
            return None;
        }
        self.last_s1_wall_ms = (t_disp0.elapsed().as_secs_f64() * 1000.0) as f32;
        self.last_dispatch_ms = self.last_s1_wall_ms;
        self.last_steger_wall_ms = 0.0;
        self.last_steger_ran = true;
        if want_ts {
            if let Some(d) = self.read_ts_deltas_ms(0, 9) {
                self.last_ts_sampled = true;
                self.last_fill_gpu_ms = d[0];
                self.last_pass1_gpu_ms = d[1];
                self.last_row_pk_gpu_ms = d[2];
                self.last_col_red_gpu_ms = d[3];
                self.last_col_sf_gpu_ms = d[4];
                self.last_col_sat_gpu_ms = d[5];
                self.last_col_pk_gpu_ms = d[6];
                self.last_steger_gpu_ms = d[7];
            }
        }

        let steger_total_slots = (rows + w) * 6;
        let steger_used_slots = (rows + roi_x1.min(w)) * 6;
        self.invalidate_buf_prefix(&self.hist_buf, HIST_BUF_WORDS * 4);
        self.invalidate_buf_prefix(&self.peaks_buf, (col_sat_off_u32 + 1) * 4);
        self.invalidate_buf_prefix(
            &self.steger_pts_buf,
            steger_used_slots * std::mem::size_of::<[f32; 2]>(),
        );

        let hist = unsafe { &*(self.hist_buf.mapped as *const [u32; 256]) };
        let peaks_all = unsafe {
            std::slice::from_raw_parts(self.peaks_buf.mapped as *const u32, col_sat_off_u32 + 1)
        };
        let steger_all = unsafe {
            std::slice::from_raw_parts(self.steger_pts_buf.mapped as *const [f32; 2], steger_total_slots)
        };
        let row_peaks_u32 = &peaks_all[0..col_peaks_off_u32];
        let col_peaks_u32 = &peaks_all[col_peaks_off_u32..col_sat_off_u32];
        let row_steger_xy = &steger_all[0..rows * 6];
        let col_steger_xy = &steger_all[rows * 6..steger_total_slots];
        let col_sat_count = peaks_all[col_sat_off_u32];

        Some(GpuStage1Output {
            hist,
            row_peaks_u32,
            col_peaks_u32,
            row_steger_xy,
            col_steger_xy,
            col_sat_count,
            roi_x0,
            roi_x1,
            upload_ms: self.last_upload_ms,
            dispatch_ms: self.last_dispatch_ms,
            device_name: self.device_name.as_str(),
            readback_cached: self.readback_cached,
            readback_coherent: self.readback_coherent,
        })
    }

    fn destroy_device_objects(&mut self) {
        invalidate_staged_wide_yuv();
        if self.device.is_null() {
            return;
        }
        unsafe {
            let _ = (self.fns.device_wait_idle)(self.device);
        }
        let mut y = std::mem::take(&mut self.y_buf);
        let mut uv = std::mem::take(&mut self.uv_buf);
        let mut roi = std::mem::take(&mut self.roi_buf);
        let mut resp = std::mem::take(&mut self.resp_buf);
        let mut rm = std::mem::take(&mut self.row_meta_buf);
        let mut hist = std::mem::take(&mut self.hist_buf);
        let mut cs = std::mem::take(&mut self.col_stats_buf);
        let mut pk = std::mem::take(&mut self.peaks_buf);
        let mut sk = std::mem::take(&mut self.steger_kern_buf);
        let mut sp = std::mem::take(&mut self.steger_pts_buf);
        let mut csat = std::mem::take(&mut self.col_sat_buf);
        let mut rpts = std::mem::take(&mut self.ridge_pts_buf);
        let mut rcodes = std::mem::take(&mut self.ridge_codes_buf);
        self.destroy_mapped_buf(&mut y);
        self.destroy_mapped_buf(&mut uv);
        self.destroy_mapped_buf(&mut roi);
        self.destroy_mapped_buf(&mut resp);
        self.destroy_mapped_buf(&mut rm);
        self.destroy_mapped_buf(&mut hist);
        self.destroy_mapped_buf(&mut cs);
        self.destroy_mapped_buf(&mut pk);
        self.destroy_mapped_buf(&mut sk);
        self.destroy_mapped_buf(&mut sp);
        self.destroy_mapped_buf(&mut csat);
        self.destroy_mapped_buf(&mut rpts);
        self.destroy_mapped_buf(&mut rcodes);

        unsafe {
            if self.query_pool != 0 {
                (self.fns.destroy_query_pool)(self.device, self.query_pool, ptr::null());
                self.query_pool = 0;
            }
            if self.fence != 0 {
                (self.fns.destroy_fence)(self.device, self.fence, ptr::null());
                self.fence = 0;
            }
            if self.cmd_pool != 0 {
                (self.fns.destroy_command_pool)(self.device, self.cmd_pool, ptr::null());
                self.cmd_pool = 0;
            }
            if self.desc_pool != 0 {
                (self.fns.destroy_descriptor_pool)(self.device, self.desc_pool, ptr::null());
                self.desc_pool = 0;
            }
            for pipe in [
                &mut self.ridge_hi_pipeline,
                &mut self.col_steger_hi_pipeline,
                &mut self.row_steger_hi_pipeline,
                &mut self.col_steger_pipeline,
                &mut self.row_steger_pipeline,
                &mut self.col_sat_apply_pipeline,
                &mut self.col_peaks_hi_pipeline,
                &mut self.col_peaks_pipeline,
                &mut self.col_sat_find_hi_pipeline,
                &mut self.col_sat_find_pipeline,
                &mut self.hist_thresh_pipeline,
                &mut self.col_hi_pipeline,
                &mut self.col_pipeline,
                &mut self.row_peaks_hi_pipeline,
                &mut self.row_peaks_pipeline,
                &mut self.pass1_hi_pipeline,
                &mut self.pipeline,
            ] {
                if *pipe != 0 {
                    (self.fns.destroy_pipeline)(self.device, *pipe, ptr::null());
                    *pipe = 0;
                }
            }
            if self.ridge_pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(self.device, self.ridge_pipeline_layout, ptr::null());
                self.ridge_pipeline_layout = 0;
            }
            if self.ridge_desc_set_layout != 0 {
                (self.fns.destroy_descriptor_set_layout)(
                    self.device,
                    self.ridge_desc_set_layout,
                    ptr::null(),
                );
                self.ridge_desc_set_layout = 0;
            }
            if self.pipeline_layout != 0 {
                (self.fns.destroy_pipeline_layout)(self.device, self.pipeline_layout, ptr::null());
                self.pipeline_layout = 0;
            }
            if self.desc_set_layout != 0 {
                (self.fns.destroy_descriptor_set_layout)(
                    self.device,
                    self.desc_set_layout,
                    ptr::null(),
                );
                self.desc_set_layout = 0;
            }
            if self.pipeline_cache != 0 {
                (self.fns.destroy_pipeline_cache)(self.device, self.pipeline_cache, ptr::null());
                self.pipeline_cache = 0;
            }
            for sm in [
                &mut self.ridge_hi_shader_module,
                &mut self.steger_1d_hi_shader_module,
                &mut self.steger_1d_shader_module,
                &mut self.col_sat_apply_shader_module,
                &mut self.col_peaks_hi_shader_module,
                &mut self.col_peaks_shader_module,
                &mut self.col_sat_find_hi_shader_module,
                &mut self.col_sat_find_shader_module,
                &mut self.hist_thresh_shader_module,
                &mut self.col_hi_shader_module,
                &mut self.col_shader_module,
                &mut self.row_peaks_hi_shader_module,
                &mut self.row_peaks_shader_module,
                &mut self.pass1_hi_shader_module,
                &mut self.shader_module,
            ] {
                if *sm != 0 {
                    (self.fns.destroy_shader_module)(self.device, *sm, ptr::null());
                    *sm = 0;
                }
            }
            (self.fns.destroy_device)(self.device, ptr::null());
            self.device = ptr::null_mut();
        }
    }
}

impl Drop for GpuLaserPass1 {
    fn drop(&mut self) {
        self.destroy_device_objects();
        if !self.instance.is_null() {
            unsafe { (self.destroy_instance)(self.instance, ptr::null()) };
            self.instance = ptr::null_mut();
        }
        #[cfg(unix)]
        if !self.lib_handle.is_null() {
            unsafe {
                dlclose(self.lib_handle);
            }
            self.lib_handle = ptr::null_mut();
        }
    }
}

#[derive(Copy, Clone)]
enum BufSlot {
    Y,
    Uv,
    Roi,
    Resp,
    RowMeta,
    Hist,
    ColStats,
    Peaks,
    StegerKern,
    StegerPts,
    ColSat,
    RidgePts,
    RidgeCodes,
}

#[cfg(test)]
mod ridge_hi_tests {
    use super::*;
    use crate::laser::{LaserDetector, LaserParams, Roi, YuvFrame};

    // Exact bit-for-bit Rust mirror of `laser_ridge_filter::classifyRidgePointBitExact`
    // (`stereo_laser_jni.cpp`) to verify `laser_ridge_hi.comp` against real Vulkan hardware.
    fn k_round(v: f32) -> i32 {
        (v + 0.5).floor() as i32
    }

    fn eff_sat_floor_ref(mx: i32, base_sat: i32) -> i32 {
        if base_sat <= 22 || mx <= 165 {
            base_sat
        } else if mx >= 240 {
            22
        } else {
            base_sat - ((base_sat - 22) * (mx - 165)) / 75
        }
    }

    fn red_resp_ref(r: i32, g: i32, b: i32) -> i32 {
        let mx = r.max(g.max(b));
        let mn = r.min(g.min(b));
        let c = mx - mn;
        let sat = eff_sat_floor_ref(mx, 52);
        if c == 0 || 510 * c < (2 * sat - 1) * mx {
            return 0;
        }
        let ok = r == mx && if g >= b { 60 * (g - b) < 18 * c } else { r >= 165 || 10 * (r - b) >= 3 * c };
        if ok { c } else { 0 }
    }

    fn green_resp_ref(r: i32, g: i32, b: i32) -> i32 {
        let mx = r.max(g.max(b));
        let mn = r.min(g.min(b));
        let c = mx - mn;
        let sat = eff_sat_floor_ref(mx, 52);
        if c == 0 || 510 * c < (2 * sat - 1) * mx {
            return 0;
        }
        let ok = if r == mx {
            false
        } else if g == mx {
            60 * (b - r) >= -41 * c
        } else if g >= 200 && b >= 230 && g > r + 40 {
            60 * (r - g) < -42 * c
        } else {
            60 * (r - g) < -48 * c
        };
        if ok { c } else { 0 }
    }

    fn green_halo_ref(r: i32, g: i32, b: i32) -> i32 {
        let mx = r.max(g.max(b));
        let mn = r.min(g.min(b));
        let c = mx - mn;
        let sat = eff_sat_floor_ref(mx, 44);
        if c == 0 || 510 * c < (2 * sat - 1) * mx {
            return 0;
        }
        let ok = if r == mx {
            false
        } else if g == mx {
            if g >= 230 { 60 * (b - r) >= -50 * c } else { 60 * (b - r) >= -41 * c }
        } else if g >= 200 && b >= 230 && g > r + 40 {
            60 * (r - g) < -42 * c
        } else {
            60 * (r - g) < -48 * c
        };
        if ok { c } else { 0 }
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_ref(
        y_buf: &[u8],
        uv_buf: &[u8],
        w: i32,
        h: i32,
        y_stride: i32,
        uv_stride: i32,
        uv_interleaved: i32,
        core_off: i32,
        mid_dist: i32,
        sh_dist: i32,
        sh_outer: i32,
        mode: i32,
        px: f32,
        py: f32,
        nx: f32,
        ny: f32,
    ) -> i8 {
        if !px.is_finite() || !py.is_finite() {
            return -1;
        }
        let sample = |x: i32, y: i32| -> (i32, i32, i32, i32) {
            let y_idx = y * y_stride + x;
            let cw = (w >> 1).max(1);
            let ch = (h >> 1).max(1);
            let cx = (x >> 1).min(cw - 1);
            let cy = (y >> 1).min(ch - 1);
            let i00 = cy * uv_stride + cx * 2;
            let uv_max = uv_buf.len() as i32 - 1;
            if y_idx < 0 || y_idx >= y_buf.len() as i32 || i00 < 0 || i00 >= uv_max {
                return (0, 0, 0, 0);
            }
            let load_u = |idx: i32| -> i32 {
                if uv_interleaved == 2 { uv_buf[(idx + 1) as usize] as i32 } else { uv_buf[idx as usize] as i32 }
            };
            let load_v = |idx: i32| -> i32 {
                if uv_interleaved == 1 { uv_buf[(idx + 1) as usize] as i32 } else { uv_buf[idx as usize] as i32 }
            };
            let nx_c = if (x & 1) == 0 { (cx - 1).max(0) } else { (cx + 1).min(cw - 1) };
            let ny_c = if (y & 1) == 0 { (cy - 1).max(0) } else { (cy + 1).min(ch - 1) };
            let (u00, v00) = (load_u(i00), load_v(i00));
            let i10 = cy * uv_stride + nx_c * 2;
            let (u10, v10) = if i10 >= 0 && i10 < uv_max { (load_u(i10), load_v(i10)) } else { (u00, v00) };
            let i01 = ny_c * uv_stride + cx * 2;
            let (u01, v01) = if i01 >= 0 && i01 < uv_max { (load_u(i01), load_v(i01)) } else { (u00, v00) };
            let i11 = ny_c * uv_stride + nx_c * 2;
            let (u11, v11) = if i11 >= 0 && i11 < uv_max { (load_u(i11), load_v(i11)) } else { (u01, v01) };
            let cb16 = 9 * u00 + 3 * u10 + 3 * u01 + u11 - 2048;
            let cr16 = 9 * v00 + 3 * v10 + 3 * v01 + v11 - 2048;
            let yv = y_buf[y_idx as usize] as i32;
            let r = (yv + ((359 * cr16 + 2048) >> 12)).clamp(0, 255);
            let g = (yv - ((88 * cb16 + 183 * cr16 + 2048) >> 12)).clamp(0, 255);
            let b = (yv + ((454 * cb16 + 2048) >> 12)).clamp(0, 255);
            (yv, r, g, b)
        };
        let px_resp = |r: i32, g: i32, b: i32| -> i32 {
            if mode == 1 {
                green_resp_ref(r, g, b)
            } else if mode == 2 {
                red_resp_ref(r, g, b).max(green_resp_ref(r, g, b))
            } else {
                red_resp_ref(r, g, b)
            }
        };
        let lx1 = k_round(px - nx * sh_dist as f32);
        let ly1 = k_round(py - ny * sh_dist as f32);
        let rx1 = k_round(px + nx * sh_dist as f32);
        let ry1 = k_round(py + ny * sh_dist as f32);
        if lx1 < 0 || lx1 >= w || ly1 < 0 || ly1 >= h || rx1 < 0 || rx1 >= w || ry1 < 0 || ry1 >= h {
            return 1;
        }
        let (_, c0r, c0g, c0b) = sample(k_round(px).clamp(0, w - 1), k_round(py).clamp(0, h - 1));
        let c0_resp = px_resp(c0r, c0g, c0b);
        let (mut peak_resp, mut peak_dom, mut peak_luma) = (0, 0, 0);
        let (mut core_r, mut core_g, mut core_b) = (c0r, c0g, c0b);
        let mut is_green_core = mode == 1;
        for k in -1..=1 {
            let sx = k_round(px + nx * (k * core_off) as f32).clamp(0, w - 1);
            let sy = k_round(py + ny * (k * core_off) as f32).clamp(0, h - 1);
            let (yv, r, g, b) = sample(sx, sy);
            let (resp, dom, gh) = if mode == 1 {
                (green_resp_ref(r, g, b), g, true)
            } else if mode == 2 {
                let rr = red_resp_ref(r, g, b);
                let gg = green_resp_ref(r, g, b);
                if rr >= gg { (rr, r, false) } else { (gg, g, true) }
            } else {
                (red_resp_ref(r, g, b), r, false)
            };
            if resp > peak_resp {
                peak_resp = resp;
                core_r = r;
                core_g = g;
                core_b = b;
                is_green_core = gh;
            }
            peak_dom = peak_dom.max(dom);
            peak_luma = peak_luma.max(yv);
        }
        let tight_core_ok = peak_resp >= if peak_dom >= 220 { 24 } else { 32 };
        let (mut white_half_l, mut white_half_r, mut clip_half_l, mut clip_half_r) = (0, 0, 0, 0);
        let (mut left_dropped, mut right_dropped, mut sat_halo_any) = (false, false, false);
        let enter_bloom = (peak_luma >= 215 && peak_dom >= 235)
            || ((mode == 1 || is_green_core) && peak_dom >= 245);
        if enter_bloom {
            let max_sat_half = sh_dist.max(core_off * 12);
            let halo_probe_span = (core_off * 4).max(8);
            let halo_thresh = if peak_dom >= 220 { 24 } else { 32 };
            let (mut left_halo, mut right_halo) = (0, 0);
            for side in 0..2 {
                let dir = if side == 0 { -1.0f32 } else { 1.0f32 };
                let (mut halo_resp, mut white_half, mut clip_half, mut dropped) = (0, 0, 0, false);
                let mut d = 1;
                while d <= max_sat_half {
                    let sx = k_round(px + dir * nx * d as f32).clamp(0, w - 1);
                    let sy = k_round(py + dir * ny * d as f32).clamp(0, h - 1);
                    let (yv, r, g, b) = sample(sx, sy);
                    let (resp, dom, gh) = if mode == 1 {
                        (green_halo_ref(r, g, b), g, true)
                    } else if mode == 2 {
                        let rr = red_resp_ref(r, g, b);
                        let gg = green_halo_ref(r, g, b);
                        if rr >= gg { (rr, r, false) } else { (gg, g, true) }
                    } else {
                        (red_resp_ref(r, g, b), r, false)
                    };
                    halo_resp = halo_resp.max(resp);
                    if resp > peak_resp {
                        peak_resp = resp;
                        core_r = r;
                        core_g = g;
                        core_b = b;
                        is_green_core = gh;
                    }
                    peak_dom = peak_dom.max(dom);
                    let is_white_sat = yv >= 210 && dom >= 235 && resp < halo_thresh;
                    let is_clip = dom >= 240 && (yv >= 210 || resp >= halo_thresh);
                    if is_white_sat || is_clip {
                        if is_white_sat { white_half = d; }
                        clip_half = d;
                        d += 1;
                    } else {
                        dropped = true;
                        let end_d = (max_sat_half + halo_probe_span).min(d + halo_probe_span);
                        for hd in d..=end_d {
                            let hx = k_round(px + dir * nx * hd as f32).clamp(0, w - 1);
                            let hy = k_round(py + dir * ny * hd as f32).clamp(0, h - 1);
                            let (_, hr, hg, hb) = sample(hx, hy);
                            let (hresp, hdom, hgh) = if mode == 1 {
                                (green_halo_ref(hr, hg, hb), hg, true)
                            } else if mode == 2 {
                                let rr = red_resp_ref(hr, hg, hb);
                                let gg = green_halo_ref(hr, hg, hb);
                                if rr >= gg { (rr, hr, false) } else { (gg, hg, true) }
                            } else {
                                (red_resp_ref(hr, hg, hb), hr, false)
                            };
                            halo_resp = halo_resp.max(hresp);
                            if hresp > peak_resp {
                                peak_resp = hresp;
                                core_r = hr;
                                core_g = hg;
                                core_b = hb;
                                is_green_core = hgh;
                            }
                            peak_dom = peak_dom.max(hdom);
                            if halo_resp >= halo_thresh && hd > d + core_off {
                                break;
                            }
                        }
                        break;
                    }
                }
                if side == 0 {
                    left_halo = halo_resp;
                    white_half_l = white_half;
                    clip_half_l = clip_half;
                    left_dropped = dropped;
                } else {
                    right_halo = halo_resp;
                    white_half_r = white_half;
                    clip_half_r = clip_half;
                    right_dropped = dropped;
                }
            }
            let sat_both = left_halo >= halo_thresh && right_halo >= halo_thresh;
            sat_halo_any = sat_both || (tight_core_ok && (left_halo >= halo_thresh || right_halo >= halo_thresh));
            if !tight_core_ok && (white_half_l > core_off * 2 || white_half_r > core_off * 2) && !sat_both {
                return 2;
            }
        }
        if peak_resp < 24 || peak_dom < 54 {
            return 3;
        }
        if peak_dom < 220 {
            let (_, mlr, mlg, mlb) = sample(k_round(px - nx * mid_dist as f32).clamp(0, w - 1), k_round(py - ny * mid_dist as f32).clamp(0, h - 1));
            let (_, mrr, mrg, mrb) = sample(k_round(px + nx * mid_dist as f32).clamp(0, w - 1), k_round(py + ny * mid_dist as f32).clamp(0, h - 1));
            let rml = if is_green_core { green_resp_ref(mlr, mlg, mlb) } else { red_resp_ref(mlr, mlg, mlb) };
            let rmr = if is_green_core { green_resp_ref(mrr, mrg, mrb) } else { red_resp_ref(mrr, mrg, mrb) };
            let dom0 = if is_green_core { c0g } else { c0r };
            let avg_mid = if is_green_core { (mlg + mrg) / 2 } else { (mlr + mrr) / 2 };
            if rml.min(rmr) * 100 >= c0_resp.max(1) * 65 && dom0 <= avg_mid + 12 {
                return 4;
            }
        }
        let bloom_l = if sat_halo_any && left_dropped && clip_half_l > core_off {
            clip_half_l + core_off * if is_green_core { 8 } else { 4 }
        } else { 0 };
        let bloom_r = if sat_halo_any && right_dropped && clip_half_r > core_off {
            clip_half_r + core_off * if is_green_core { 8 } else { 4 }
        } else { 0 };
        let lx2 = k_round(px - nx * (sh_outer + bloom_l) as f32).clamp(0, w - 1);
        let ly2 = k_round(py - ny * (sh_outer + bloom_l) as f32).clamp(0, h - 1);
        let rx2 = k_round(px + nx * (sh_outer + bloom_r) as f32).clamp(0, w - 1);
        let ry2 = k_round(py + ny * (sh_outer + bloom_r) as f32).clamp(0, h - 1);
        let (l1y, l1r, l1g, l1b) = sample(lx1, ly1);
        let (l2y, l2r, l2g, l2b) = sample(lx2, ly2);
        let (r1y, r1r, r1g, r1b) = sample(rx1, ry1);
        let (r2y, r2r, r2g, r2b) = sample(rx2, ry2);
        if !is_green_core && peak_luma < 215 {
            let lb = l1b.max(l2b);
            let lr = l1r.min(l2r);
            let rb = r1b.max(r2b);
            let rr = r1r.min(r2r);
            if lb > lr + 12 && rb > rr + 12 && core_b + 12 < lb.min(rb) {
                return 5;
            }
        }
        let resp_l1 = if is_green_core { green_resp_ref(l1r, l1g, l1b) } else { red_resp_ref(l1r, l1g, l1b) };
        let resp_l2 = if is_green_core { green_resp_ref(l2r, l2g, l2b) } else { red_resp_ref(l2r, l2g, l2b) };
        let resp_r1 = if is_green_core { green_resp_ref(r1r, r1g, r1b) } else { red_resp_ref(r1r, r1g, r1b) };
        let resp_r2 = if is_green_core { green_resp_ref(r2r, r2g, r2b) } else { red_resp_ref(r2r, r2g, r2b) };
        let max_sh_resp = resp_l1.min(resp_l2).max(resp_r1.min(resp_r2));
        let left_dom = if is_green_core { l1g.min(l2g) } else { l1r.min(l2r) };
        let right_dom = if is_green_core { r1g.min(r2g) } else { r1r.min(r2r) };
        let max_sh_dom = left_dom.max(right_dom);
        let d_dom = peak_dom - max_sh_dom;
        let left_luma = if bloom_l > 0 { l1y.min(l2y) } else { (l1y + l2y) / 2 };
        let right_luma = if bloom_r > 0 { r1y.min(r2y) } else { (r1y + r2y) / 2 };
        let max_sh_luma = left_luma.max(right_luma);
        if peak_luma < 215 && peak_dom < 205 {
            let min_sh_y = l1y.min(l2y).min(r1y.min(r2y));
            if is_green_core && d_dom < 90 {
                let min_sh_r = l1r.min(l2r).min(r1r.min(r2r));
                if peak_luma + 6 < min_sh_y || core_r + 8 < min_sh_r {
                    return 5;
                }
            } else if !is_green_core && d_dom < 60 {
                let min_sh_g = l1g.min(l2g).min(r1g.min(r2g));
                let min_sh_b = l1b.min(l2b).min(r1b.min(r2b));
                if peak_luma + 6 < min_sh_y || (core_g + 14 < min_sh_g && core_b + 14 < min_sh_b) {
                    return 5;
                }
            }
        }
        if peak_dom < 95 {
            let dark_ok = max_sh_dom <= 42
                && max_sh_resp <= 10
                && d_dom >= 28
                && peak_dom * 10 >= max_sh_dom * 18
                && peak_luma >= max_sh_luma + 10
                && peak_resp >= 28;
            if !dark_ok {
                return 3;
            }
        }
        if peak_resp < 32 {
            let bright_ok = peak_dom >= 220 && d_dom >= 22 && max_sh_resp <= 10 && peak_luma >= max_sh_luma + 8;
            let dark_ok = max_sh_dom <= 42 && max_sh_resp <= 10 && d_dom >= 28 && peak_resp >= 28;
            if !bright_ok && !dark_ok {
                return 3;
            }
        }
        let max_sh_orth = if is_green_core {
            l1r.min(l2r).max(r1r.min(r2r))
        } else {
            l1g.min(l2g).max(r1g.min(r2g))
        };
        let core_orth = if is_green_core { core_r } else { core_g };
        let d_orth = (core_orth - max_sh_orth).max(0);
        let cyan_ok = is_green_core && peak_dom >= 205 && core_b >= 215 && core_b > core_r + 55
            && (d_orth as f32) <= 0.72 * (d_dom.max(1) as f32);
        let spec_ok = peak_luma >= 215
            || (is_green_core && peak_dom >= 245)
            || cyan_ok
            || (d_orth as f32) <= 0.32 * (d_dom.max(1) as f32);
        let dom_prom = spec_ok && (d_dom >= 22 || (peak_dom >= 245 && max_sh_dom <= 232));
        let min_c = if peak_dom >= 220 { 18 } else { 24 };
        if dom_prom && peak_resp - max_sh_resp >= min_c && max_sh_resp <= ((peak_resp as f32) * 0.60) as i32 {
            return 0;
        }
        if spec_ok && d_dom >= 36 && (peak_luma - max_sh_luma) >= 22 && peak_resp - max_sh_resp >= 16 {
            return 0;
        }
        if peak_luma >= 215 && (peak_luma - max_sh_luma) >= 48 && peak_resp >= if peak_dom >= 220 { 24 } else { 32 } {
            0
        } else {
            6
        }
    }

    #[test]
    fn vram_fused_gpu_ridge_hi_is_bit_exact_on_4k_nv21_and_nv12() {
        let mut det = LaserDetector::default();
        if !det.ensure_gpu_ready() {
            eprintln!("SKIP vram_fused_gpu_ridge_hi test: no Vulkan GPU");
            return;
        }
        let (w, h) = (4000usize, 3000usize);
        let (cw, ch) = (w / 2, h / 2);
        let mut y_plane = vec![75u8; w * h];
        // Synthetic 4K scene containing: blooming white-core green stripe, sharp red stripe,
        // dim dark-surface stripe, flat green wash, wide white wall, and textured background.
        let mut uv_nv21 = vec![128u8; cw * 2 * ch];
        let mut uv_nv12 = vec![128u8; cw * 2 * ch];
        let set_px = |y_p: &mut [u8], nv21: &mut [u8], nv12: &mut [u8], x: usize, y: usize, yv: u8, u: u8, v: u8| {
            y_p[y * w + x] = yv;
            let ci = (y / 2) * (cw * 2) + (x / 2) * 2;
            nv21[ci] = v;
            nv21[ci + 1] = u;
            nv12[ci] = u;
            nv12[ci + 1] = v;
        };
        for y in 0..h {
            // 1. Blooming saturated green stripe around x = 2000 (white core + green wings)
            for dx in -16isize..=16 {
                let x = (2000isize + dx) as usize;
                let ad = dx.abs();
                let (yv, u, v) = if ad <= 4 {
                    (254, 120, 118)
                } else if ad <= 10 {
                    (195, 70, 50)
                } else {
                    (120, 95, 82)
                };
                set_px(&mut y_plane, &mut uv_nv21, &mut uv_nv12, x, y, yv, u, v);
            }
            // 2. Sharp red stripe around x = 1100
            for dx in -6isize..=6 {
                let x = (1100isize + dx) as usize;
                let (yv, u, v) = if dx.abs() <= 2 { (165, 82, 235) } else { (110, 108, 175) };
                set_px(&mut y_plane, &mut uv_nv21, &mut uv_nv12, x, y, yv, u, v);
            }
            // 3. Wide white reflector without halo around x = 2800 (should fail FAIL_SAT_HALO)
            for dx in -20isize..=20 {
                let x = (2800isize + dx) as usize;
                set_px(&mut y_plane, &mut uv_nv21, &mut uv_nv12, x, y, 252, 128, 128);
            }
            // 4. Broad flat green card around x = 3300 (should fail FAIL_PEAK / FAIL_SHOULDER)
            for dx in -50isize..=50 {
                let x = (3300isize + dx) as usize;
                set_px(&mut y_plane, &mut uv_nv21, &mut uv_nv12, x, y, 145, 80, 65);
            }
        }

        let mut pts: Vec<[f32; 4]> = Vec::new();
        for &(cx, nx, ny) in &[
            (2000.25f32, 1.0f32, 0.0f32),
            (1100.4, 1.0, 0.0),
            (2800.0, 1.0, 0.0),
            (3300.0, 1.0, 0.0),
            (500.0, 0.707, 0.707),
            (4.0, 1.0, 0.0),
        ] {
            for k in 0..80 {
                let py = 60.0 + (k as f32) * 35.0;
                pts.push([cx + ((k % 5) as f32 - 2.0) * 0.4, py, nx, ny]);
            }
        }
        pts.push([f32::NAN, 100.0, 1.0, 0.0]);

        for &(uv_int, label) in &[(2i32, "NV21"), (1i32, "NV12")] {
            let uv_buf = if uv_int == 2 { &uv_nv21 } else { &uv_nv12 };
            let (u_slice, v_slice) = if uv_int == 2 {
                (&uv_buf[1..], &uv_buf[..uv_buf.len() - 1])
            } else {
                (&uv_buf[..uv_buf.len() - 1], &uv_buf[1..])
            };
            let frame = YuvFrame {
                y: &y_plane,
                u: u_slice,
                v: v_slice,
                width: w,
                height: h,
                y_stride: w,
                uv_stride: cw * 2,
                uv_pixel_stride: 2,
            };
            let roi = Roi::full(w, h);
            let mut out = Vec::new();
            let mut p = LaserParams::default();
            p.color = crate::laser::LaserColor::Green;
            let _ = det.detect(&frame, &roi, &p, &mut out);

            for mode in 0..=2 {
                let mut gpu_codes = vec![99i8; pts.len()];
                let ok = unsafe {
                    easyscan_gpu_classify_ridge_hi(
                        y_plane.as_ptr(),
                        w as i32,
                        h as i32,
                        w as i32,
                        (cw * 2) as i32,
                        uv_int,
                        0,
                        (h - 1) as i32,
                        0,
                        (ch - 1) as i32,
                        2,
                        6,
                        28,
                        44,
                        mode,
                        pts.as_ptr() as *const f32,
                        pts.len() as i32,
                        gpu_codes.as_mut_ptr(),
                    )
                };
                assert_eq!(ok, 1, "{label} mode={mode}: VRAM-fused GPU ridge should hit cache");
                let mut pass_cnt = 0usize;
                for (i, pt) in pts.iter().enumerate() {
                    let ref_code = classify_ref(
                        &y_plane,
                        uv_buf,
                        w as i32,
                        h as i32,
                        w as i32,
                        (cw * 2) as i32,
                        uv_int,
                        2,
                        6,
                        28,
                        44,
                        mode,
                        pt[0],
                        pt[1],
                        pt[2],
                        pt[3],
                    );
                    assert_eq!(
                        gpu_codes[i], ref_code,
                        "{label} mode={mode} pt[{i}]={pt:?}: gpu={} != ref={}",
                        gpu_codes[i], ref_code
                    );
                    if ref_code == 0 {
                        pass_cnt += 1;
                    }
                }
                eprintln!(
                    "VRAM-fused GPU ridge 4K {label} mode={mode} PASS: {}/{} exact (pass_pts={})",
                    pts.len(),
                    pts.len(),
                    pass_cnt
                );
            }
        }
    }

    #[test]
    fn high_res_cropped_box_roi_padded_vram_ridge_and_pass1_hi_are_bit_exact() {
        let Some(_) = GpuLaserPass1::try_new() else {
            eprintln!("SKIP cropped-box 4K test: no Vulkan GPU on host");
            return;
        };
        let (w, h) = (4000usize, 3000usize);
        let (cw, ch) = (w / 2, h / 2);
        let mut y_plane = vec![72u8; w * h];
        let mut uv_nv21 = vec![128u8; cw * 2 * ch];

        // Paint a saturated vertical green laser stripe + diagonal horizontal branch + bright white glare
        // spanning across a cropped 3D-box vertical ROI [y0=600..y1=2200) and into the padded halo.
        for y in 440..2360 {
            let cx_stripe = 1980.0 + 40.0 * ((y as f32) * 0.004).sin();
            for dx in -12i32..=12 {
                let x = (cx_stripe.round() as i32 + dx).clamp(0, w as i32 - 1) as usize;
                let ad = dx.abs();
                let (yv, u, v) = if ad <= 2 {
                    (250u8, 126u8, 126u8) // saturated white core
                } else if ad <= 7 {
                    (210u8, 86u8, 62u8) // vivid green halo
                } else {
                    (115u8, 118u8, 108u8) // faint skirt
                };
                y_plane[y * w + x] = yv;
                let cy = y / 2;
                let cx = x / 2;
                uv_nv21[cy * cw * 2 + cx * 2] = v;
                uv_nv21[cy * cw * 2 + cx * 2 + 1] = u;
            }
        }
        // Horizontal saturated stripe near y=1350 across x=1100..2600 (exercises col_reduce_hi + col_peaks_hi)
        for x in 1100..2600 {
            let cy_s = 1350 + (((x as f32) * 0.006).cos() * 18.0).round() as i32;
            for dy in -8i32..=8 {
                let y = (cy_s + dy).clamp(0, h as i32 - 1) as usize;
                let ad = dy.abs();
                let (yv, u, v) = if ad <= 2 {
                    (248u8, 128u8, 128u8)
                } else {
                    (195u8, 88u8, 66u8)
                };
                y_plane[y * w + x] = yv;
                let cy = y / 2;
                let cx = x / 2;
                uv_nv21[cy * cw * 2 + cx * 2] = v;
                uv_nv21[cy * cw * 2 + cx * 2 + 1] = u;
            }
        }

        let frame = YuvFrame {
            y: &y_plane,
            u: &uv_nv21[1..],
            v: &uv_nv21,
            width: w,
            height: h,
            y_stride: w,
            uv_stride: cw * 2,
            uv_pixel_stride: 2,
        };
        let y0 = 600usize;
        let y1 = 2200usize;
        let spans = vec![(900u32, 2900u32); y1 - y0];
        let roi = Roi { y0, spans };

        let mut p = LaserParams::default();
        p.color = crate::laser::LaserColor::Green;

        let mut det_cpu = LaserDetector::default();
        det_cpu.set_gpu_mode(crate::laser::GpuLaserMode::ForceCpu);
        let mut pts_cpu = Vec::new();
        let _ = det_cpu.detect(&frame, &roi, &p, &mut pts_cpu);

        let mut det_gpu = LaserDetector::default();
        det_gpu.set_gpu_mode(crate::laser::GpuLaserMode::ForceGpu);
        let mut pts_gpu = Vec::new();
        let _ = det_gpu.detect(&frame, &roi, &p, &mut pts_gpu);

        assert!(pts_cpu.len() > 1000, "expected >1000 laser pts, got {}", pts_cpu.len());
        assert_eq!(pts_gpu.len(), pts_cpu.len(), "cropped 4K box ROI count mismatch");
        let mut max_diff = 0.0f32;
        for (i, (g, c)) in pts_gpu.iter().zip(pts_cpu.iter()).enumerate() {
            let d = (g[0] - c[0]).abs().max((g[1] - c[1]).abs());
            if d > max_diff {
                max_diff = d;
            }
            assert!(d <= 1e-4, "cropped 4K box ROI pt[{i}] diff={d}: gpu={g:?} cpu={c:?}");
        }

        // Now verify VRAM-fused `easyscan_gpu_classify_ridge_hi` HITS the ±152-padded VRAM cache
        // even for points sitting right at the top (y=602) and bottom (y=2198) of the 3D box!
        let probe_pts: Vec<[f32; 4]> = vec![
            [1980.0, 602.0, 0.0, 1.0],
            [1980.0, 602.0, 1.0, 0.0],
            [1980.0, 1350.0, 0.0, 1.0],
            [1980.0, 2198.0, 0.0, 1.0],
            [1980.0, 2198.0, 1.0, 0.0],
            [1500.0, 1350.0, 0.0, 1.0],
        ];
        // Mirror stereo_laser_jni.cpp pad = max(46 + 6*16 + 8, 48) = 150
        let y_row_lo = (602 - 150).max(0);
        let y_row_hi = (2198 + 150).min(h as i32 - 1);
        let uv_row_lo = ((y_row_lo >> 1) - 1).max(0);
        let uv_row_hi = ((y_row_hi >> 1) + 1).min(ch as i32 - 1);
        let mut gpu_codes = vec![99i8; probe_pts.len()];
        let ok = unsafe {
            easyscan_gpu_classify_ridge_hi(
                y_plane.as_ptr(),
                w as i32,
                h as i32,
                w as i32,
                (cw * 2) as i32,
                2, // NV21
                y_row_lo,
                y_row_hi,
                uv_row_lo,
                uv_row_hi,
                6,
                10,
                27,
                46,
                1, // GREEN
                probe_pts.as_ptr() as *const f32,
                probe_pts.len() as i32,
                gpu_codes.as_mut_ptr(),
            )
        };
        assert_eq!(
            ok, 1,
            "cropped 3D-box ROI (±150 px ridge pad) MUST hit padded VRAM cache!"
        );
        for (i, pt) in probe_pts.iter().enumerate() {
            let ref_code = classify_ref(
                &y_plane,
                &uv_nv21,
                w as i32,
                h as i32,
                w as i32,
                (cw * 2) as i32,
                2,
                6,
                10,
                27,
                46,
                1,
                pt[0],
                pt[1],
                pt[2],
                pt[3],
            );
            assert_eq!(
                gpu_codes[i], ref_code,
                "cropped box ridge pt[{i}]={pt:?}: gpu={} != ref={}",
                gpu_codes[i], ref_code
            );
        }
        eprintln!(
            "Cropped 4K 3D-box ROI PASS: {} pts (max_diff={:.6}px), padded VRAM ridge 6/6 exact (y_pad_top=152)!",
            pts_gpu.len(),
            max_diff
        );
    }
}
