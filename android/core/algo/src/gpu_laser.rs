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
    LASER_COL_PEAKS_SPV, LASER_COL_REDUCE_SPV, LASER_COL_SAT_APPLY_SPV, LASER_COL_SAT_FIND_SPV,
    LASER_HIST_THRESH_SPV, LASER_PASS1_SPV, LASER_ROW_PEAKS_SPV, LASER_STEGER_1D_SPV,
};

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

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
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
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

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
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_PIPELINE_STAGE_HOST_BIT: VkFlags = 0x0000_4000;

const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: VkFlags = 1;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 2;

const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_HOST_READ_BIT: VkFlags = 0x0000_2000;
const VK_ACCESS_HOST_WRITE_BIT: VkFlags = 0x0000_4000;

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
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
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
    assert!(std::mem::size_of::<VkSubmitInfo>() == 72);
    assert!(std::mem::size_of::<VkMemoryBarrier>() == 24);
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
    pub n_pts: u32,
    pub fw_fine: f32,
    pub fw_mid: f32,
    pub fw_sat: f32,
    pub curv_scale: f32,
    pub pad0: u32,
    pub pad1: u32,
    pub kernels: [GpuStegerKernel; 3],
}

const _: () = assert!(std::mem::size_of::<GpuStegerUniforms>() == 960);

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct GpuStegerPt {
    pub x: f32,
    pub y: f32,
    pub nx: f32,
    pub ny: f32,
    pub fwhm: f32,
    pub mode: f32,
    pub pad0: f32,
    pub pad1: f32,
}

const _: () = assert!(std::mem::size_of::<GpuStegerPt>() == 32);

// ── Vulkan function pointer table ────────────────────────────────────────────

type PfnGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *mut c_void;
type PfnGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *mut c_void;
type PfnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type PfnDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type PfnEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnGetPhysicalDeviceProperties = unsafe extern "C" fn(VkPhysicalDevice, *mut c_void);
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
type PfnCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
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
type PfnQueueSubmit = unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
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
    cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    cmd_bind_pipeline: PfnCmdBindPipeline,
    cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    cmd_push_constants: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    create_fence: PfnCreateFence,
    destroy_fence: PfnDestroyFence,
    wait_for_fences: PfnWaitForFences,
    reset_fences: PfnResetFences,
    queue_submit: PfnQueueSubmit,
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
/// (`laser_pass1` -> `laser_row_peaks` -> `laser_col_reduce` + `laser_hist_thresh` ->
///  `laser_col_sat_find` -> `laser_col_sat_apply` -> `laser_col_peaks`).
/// `resp_u32`, `row_meta`, and `col_stats` stay in pure `DEVICE_LOCAL` VRAM (zero readback).
pub struct GpuStage1Output<'a> {
    /// 256-bin response histogram across `y0..y1` (including row white-core restoration).
    pub hist: &'a [u32; 256],
    /// Compact row peaks (`rows * PEAKS_STRIDE_U32` u32s).
    pub row_peaks_u32: &'a [u32],
    /// Compact column peaks (`w * PEAKS_STRIDE_U32` u32s; valid over `roi_x0..roi_x1`).
    pub col_peaks_u32: &'a [u32],
    /// Number of column saturated white-core pixels recorded in Pass 2b.
    pub col_sat_count: u32,
    pub roi_x0: usize,
    pub roi_x1: usize,
    pub resp_stride_u32: u32,
    pub upload_ms: f32,
    pub dispatch_ms: f32,
    pub device_name: &'a str,
    pub readback_cached: bool,
    pub readback_coherent: bool,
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
    row_peaks_shader_module: VkShaderModule,
    col_shader_module: VkShaderModule,
    hist_thresh_shader_module: VkShaderModule,
    col_sat_find_shader_module: VkShaderModule,
    col_peaks_shader_module: VkShaderModule,
    col_sat_apply_shader_module: VkShaderModule,
    steger_1d_shader_module: VkShaderModule,
    pipeline_cache: VkPipelineCache,
    desc_set_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
    row_peaks_pipeline: VkPipeline,
    col_pipeline: VkPipeline,
    hist_thresh_pipeline: VkPipeline,
    col_sat_find_pipeline: VkPipeline,
    col_peaks_pipeline: VkPipeline,
    col_sat_apply_pipeline: VkPipeline,
    steger_1d_pipeline: VkPipeline,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    query_pool: VkQueryPool,
    ts_period_ns: f32,
    ts_mask: u64,

    // Persistent grow-only buffers (bindings 0..=9)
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
    pub last_fill_gpu_ms: f32,
    pub last_pass1_gpu_ms: f32,
    pub last_row_pk_gpu_ms: f32,
    pub last_col_red_gpu_ms: f32,
    pub last_col_sf_gpu_ms: f32,
    pub last_col_sat_gpu_ms: f32,
    pub last_col_pk_gpu_ms: f32,
    pub last_steger_gpu_ms: f32,
    descriptors_dirty: bool,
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
            api_version: 1 << 22, // VK_API_VERSION_1_0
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
        let get_phys_props = load_inst_fn!(
            get_inst_proc,
            instance,
            "vkGetPhysicalDeviceProperties",
            PfnGetPhysicalDeviceProperties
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

        // Select best physical device with compute queue and sufficient limits.
        let mut best_choice: Option<(i32, VkPhysicalDevice, u32, String, f32, u32, usize)> = None;
        for &pdev in &phys_devs {
            let mut props_raw = [0u64; 103]; // 824 bytes, 8-byte aligned
            unsafe { get_phys_props(pdev, props_raw.as_mut_ptr() as *mut c_void) };
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(props_raw.as_ptr() as *const u8, 824)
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
            let dev_type = read_u32(16);
            let max_ssbo = read_u32(372);
            let max_shared = read_u32(512);
            let max_wg_y = read_u32(520);
            let max_wg_inv = read_u32(528);
            let max_wg_x = read_u32(532);
            let ts_period_ns = f32::from_bits(read_u32(720));
            let non_coherent_atom_size = (read_u64(792) as usize).clamp(64, 4096);

            if max_ssbo < 10 || max_shared < 4096 || max_wg_y < 4096 || max_wg_inv < 256 || max_wg_x < 256 {
                continue;
            }
            // Never pick software Vulkan on Android phones.
            if cfg!(target_os = "android") && dev_type == VK_PHYSICAL_DEVICE_TYPE_CPU {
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
            if best_choice.as_ref().is_none_or(|b| score > b.0) {
                best_choice = Some((
                    score,
                    pdev,
                    qf_idx as u32,
                    name,
                    ts_period_ns,
                    ts_valid_bits,
                    non_coherent_atom_size,
                ));
            }
        }

        let (_, pdev, qf_idx, device_name, ts_period_ns, ts_valid_bits, non_coherent_atom_size) =
            best_choice?;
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
            p_next: ptr::null(),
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
            row_peaks_shader_module: 0,
            col_shader_module: 0,
            hist_thresh_shader_module: 0,
            col_sat_find_shader_module: 0,
            col_peaks_shader_module: 0,
            col_sat_apply_shader_module: 0,
            steger_1d_shader_module: 0,
            pipeline_cache: 0,
            desc_set_layout: 0,
            pipeline_layout: 0,
            pipeline: 0,
            row_peaks_pipeline: 0,
            col_pipeline: 0,
            hist_thresh_pipeline: 0,
            col_sat_find_pipeline: 0,
            col_peaks_pipeline: 0,
            col_sat_apply_pipeline: 0,
            steger_1d_pipeline: 0,
            desc_pool: 0,
            desc_set: 0,
            cmd_pool: 0,
            cmd_buf: ptr::null_mut(),
            fence: 0,
            query_pool: 0,
            ts_period_ns,
            ts_mask,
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
            last_fill_gpu_ms: 0.0,
            last_pass1_gpu_ms: 0.0,
            last_row_pk_gpu_ms: 0.0,
            last_col_red_gpu_ms: 0.0,
            last_col_sf_gpu_ms: 0.0,
            last_col_sat_gpu_ms: 0.0,
            last_col_pk_gpu_ms: 0.0,
            last_steger_gpu_ms: 0.0,
            descriptors_dirty: true,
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
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            MemUsage::DeviceOnly,
        ) || !ctx.ensure_buf(
            BufSlot::Y,
            4096,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostUpload,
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
            "GpuLaserPass1 ready: '{}' (cachedReadback={}, coherent={}, qf={}, tsPeriod={:.2}ns, tsBits={}, qp={}, atom={}, devMem=0x{:x}, upMem=0x{:x}, rbMem=0x{:x}, memTypes=[{}])",
            ctx.device_name,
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
            cmd_pipeline_barrier: load_dev_fn!(
                get,
                dev,
                "vkCmdPipelineBarrier",
                PfnCmdPipelineBarrier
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
            queue_submit: load_dev_fn!(get, dev, "vkQueueSubmit", PfnQueueSubmit),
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
        let entry = b"main\0";
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module,
                p_name: entry.as_ptr() as *const c_char,
                p_specialization_info: ptr::null(),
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
        let Some(sm1) = self.create_shader_mod(LASER_ROW_PEAKS_SPV) else { return false };
        self.row_peaks_shader_module = sm1;
        let Some(sm2) = self.create_shader_mod(LASER_COL_REDUCE_SPV) else { return false };
        self.col_shader_module = sm2;
        let Some(sm_ht) = self.create_shader_mod(LASER_HIST_THRESH_SPV) else { return false };
        self.hist_thresh_shader_module = sm_ht;
        let Some(sm_sf) = self.create_shader_mod(LASER_COL_SAT_FIND_SPV) else { return false };
        self.col_sat_find_shader_module = sm_sf;
        let Some(sm3) = self.create_shader_mod(LASER_COL_PEAKS_SPV) else { return false };
        self.col_peaks_shader_module = sm3;
        let Some(sm4) = self.create_shader_mod(LASER_COL_SAT_APPLY_SPV) else { return false };
        self.col_sat_apply_shader_module = sm4;
        let Some(sm5) = self.create_shader_mod(LASER_STEGER_1D_SPV) else { return false };
        self.steger_1d_shader_module = sm5;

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

        let bindings: [VkDescriptorSetLayoutBinding; 10] = std::array::from_fn(|i| {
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
        let Some(p1) = self.create_compute_pipe(self.row_peaks_shader_module) else { return false };
        self.row_peaks_pipeline = p1;
        let Some(p2) = self.create_compute_pipe(self.col_shader_module) else { return false };
        self.col_pipeline = p2;
        let Some(p_ht) = self.create_compute_pipe(self.hist_thresh_shader_module) else { return false };
        self.hist_thresh_pipeline = p_ht;
        let Some(p_sf) = self.create_compute_pipe(self.col_sat_find_shader_module) else { return false };
        self.col_sat_find_pipeline = p_sf;
        let Some(p3) = self.create_compute_pipe(self.col_peaks_shader_module) else { return false };
        self.col_peaks_pipeline = p3;
        let Some(p4) = self.create_compute_pipe(self.col_sat_apply_shader_module) else { return false };
        self.col_sat_apply_pipeline = p4;
        let Some(p5) = self.create_compute_pipe(self.steger_1d_shader_module) else { return false };
        self.steger_1d_pipeline = p5;

        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 10,
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: 1,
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
                    | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            )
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
        };
        let mut old = old;
        self.destroy_mapped_buf(&mut old);
        self.descriptors_dirty = true;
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
        ];
        let writes: [VkWriteDescriptorSet; 10] = std::array::from_fn(|i| VkWriteDescriptorSet {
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

    fn read_ts_deltas_ms(&self, first: u32, count: u32) -> Option<[f32; 7]> {
        if self.query_pool == 0 || count < 2 || count > 8 {
            return None;
        }
        let mut raw = [0u64; 8];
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
        let mut out = [0.0f32; 7];
        for i in 0..(count as usize - 1) {
            let dt = raw[i + 1].wrapping_sub(raw[i]) & self.ts_mask;
            out[i] = ((dt as f64) * scale_ms) as f32;
        }
        Some(out)
    }

    /// Unified Stage 1 GPU submit: executes `laser_pass1` -> `laser_row_peaks` ->
    /// (`laser_col_reduce` + `laser_hist_thresh`) -> `laser_col_sat_find` -> `laser_col_sat_apply`
    /// -> `laser_col_peaks` in ONE `vkQueueSubmit`, keeping `resp_u32`, `row_meta`, and `col_stats`
    /// in pure `DEVICE_LOCAL` VRAM (eliminating Submit 2's fence-wait stall and CPU-snoop traffic).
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
        let cw = (w / 2).max(1);
        let ch = (h / 2).max(1);
        let cy_lo = (y0 >> 1).saturating_sub(1);
        let cy_hi = (((y1 - 1) >> 1) + 1).min(ch - 1);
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
        let col_stats_cap_need = MAX_GPU_SUB_BANDS * w * 3 * 4;
        let peaks_cap_need = ((h + w) * PEAKS_STRIDE_U32 + 1 + COL_SAT_CAP * 2) * 4;
        let steger_kern_cap_need = std::mem::size_of::<GpuStegerUniforms>();
        let steger_pts_cap_need = (h + w).max(4096) * std::mem::size_of::<GpuStegerPt>();

        let ok = self.ensure_buf(BufSlot::Y, y_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostUpload)
            && self.ensure_buf(BufSlot::Uv, uv_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostUpload)
            && self.ensure_buf(BufSlot::Roi, roi_cap_need, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, MemUsage::HostUpload)
            && self.ensure_buf(
                BufSlot::Resp,
                resp_cap_need,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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
            );
        if !ok {
            return None;
        }

        if self.descriptors_dirty {
            self.update_descriptors();
        }

        // 1. Upload active Y rows [y0..y1)
        let t_up0 = std::time::Instant::now();
        let y_upload_bytes = rows * y_stride_bytes;
        let y_dst = unsafe { std::slice::from_raw_parts_mut(self.y_buf.mapped, y_upload_bytes) };
        if y_direct {
            let src_start = y0 * f.y_stride;
            let copy_len = ((y1 - 1) * f.y_stride + w) - src_start;
            if src_start + copy_len > f.y.len() {
                return None;
            }
            y_dst[..copy_len].copy_from_slice(&f.y[src_start..src_start + copy_len]);
        } else {
            for ry in 0..rows {
                let y = y0 + ry;
                let s0 = y * f.y_stride;
                let d0 = ry * y_stride_bytes;
                y_dst[d0..d0 + w].copy_from_slice(&f.y[s0..s0 + w]);
                for pad in w..y_stride_bytes {
                    y_dst[d0 + pad] = 0;
                }
            }
        }

        // 2. Upload active chroma rows [cy_lo..=cy_hi]
        let uv_upload_bytes = c_rows * uv_stride_bytes;
        let uv_dst =
            unsafe { std::slice::from_raw_parts_mut(self.uv_buf.mapped, uv_upload_bytes) };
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

        // 3. Upload ROI spans [y0..y1) and track active X bounds [roi_x0..roi_x1)
        let roi_dst = unsafe { std::slice::from_raw_parts_mut(self.roi_buf.mapped as *mut [u32; 2], rows) };
        let mut full_width_roi = true;
        let mut roi_x0 = w;
        let mut roi_x1 = 0usize;
        for ry in 0..rows {
            let (s0, s1) = roi.spans[(y0 + ry) - roi.y0];
            let a = (s0 as usize).min(w);
            let b = (s1 as usize).min(w);
            if a < b {
                roi_x0 = roi_x0.min(a);
                roi_x1 = roi_x1.max(b);
            }
            if s0 != 0 || (s1 as usize) < w {
                full_width_roi = false;
            }
            roi_dst[ry] = [s0, s1];
        }
        if roi_x0 >= roi_x1 {
            roi_x0 = 0;
            roi_x1 = 0;
        }
        let uv_swap_flags = uv_swap | if full_width_roi { 2 } else { 0 };

        // Write dynamic params for `laser_hist_thresh` + active column bounds into `hist_buf[256..264]`
        let hist_u32 = unsafe {
            std::slice::from_raw_parts_mut(self.hist_buf.mapped as *mut u32, HIST_BUF_WORDS)
        };
        hist_u32[256] = thresh as u32;
        hist_u32[257] = frac.to_bits();
        hist_u32[258] = min_points as u32;
        hist_u32[259] = roi_x0 as u32;
        hist_u32[260] = roi_x1 as u32;
        hist_u32[261] = 0;

        self.flush_buf_prefix(&self.y_buf, y_upload_bytes);
        self.flush_buf_prefix(&self.uv_buf, uv_upload_bytes);
        self.flush_buf_prefix(&self.roi_buf, rows * 8);
        self.flush_buf_prefix(&self.hist_buf, HIST_BUF_WORDS * 4);

        self.last_upload_ms = (t_up0.elapsed().as_secs_f64() * 1000.0) as f32;
        self.last_s1_wall_ms = 0.0;
        self.last_steger_wall_ms = 0.0;
        self.last_steger_ran = false;
        self.last_full_width_roi = full_width_roi;
        self.last_rows = rows as u32;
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

        unsafe {
            if self.query_pool != 0 {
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
            if !full_width_roi {
                (self.fns.cmd_fill_buffer)(
                    self.cmd_buf,
                    self.resp_buf.buf,
                    0,
                    (rows * resp_stride_bytes) as VkDeviceSize,
                    0,
                );
            }

            let pre_barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &pre_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            if self.query_pool != 0 {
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

            let comp_barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };

            // 1. Dense tiled YUV -> resp_u32, row_meta, transposed row_sub_pk, g_hist
            (self.fns.cmd_bind_pipeline)(self.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline);
            (self.fns.cmd_dispatch)(self.cmd_buf, 1, rows as u32, 1);
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &comp_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            if self.query_pool != 0 {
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
                self.row_peaks_pipeline,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, rows.div_ceil(64) as u32, 1, 1);
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &comp_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    3,
                );
            }

            // 3. Parallel disjoint passes: sub-band column reduction + GPU histogram threshold
            if col_red_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.col_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_red_wg_x, n_sub as u32, 1);
            }
            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.hist_thresh_pipeline,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, 1, 1, 1);
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &comp_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
            if self.query_pool != 0 {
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
                    self.col_sat_find_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_wg_x, 1, 1);
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &comp_barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    5,
                );
            }

            // 5. Apply column sat-fills into VRAM `resp_u32` + `row_meta` + `col_stats`
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.col_sat_apply_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, 64, 1, 1);
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &comp_barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    6,
                );
            }

            // 6. Column-axis Top-6 peaks (zero private arrays, direct `resp_u32` reads)
            if col_wg_x > 0 {
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.col_peaks_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, col_wg_x, 1, 1);
            }
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    7,
                );
            }

            let post_barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &post_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }

        if unsafe { (self.fns.end_command_buffer)(self.cmd_buf) } != VK_SUCCESS {
            return None;
        }
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &self.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        if unsafe { (self.fns.queue_submit)(self.queue, 1, &submit, self.fence) } != VK_SUCCESS {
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
        if let Some(d) = self.read_ts_deltas_ms(0, 8) {
            self.last_fill_gpu_ms = d[0];
            self.last_pass1_gpu_ms = d[1];
            self.last_row_pk_gpu_ms = d[2];
            self.last_col_red_gpu_ms = d[3];
            self.last_col_sf_gpu_ms = d[4];
            self.last_col_sat_gpu_ms = d[5];
            self.last_col_pk_gpu_ms = d[6];
        }

        self.invalidate_buf_prefix(&self.hist_buf, HIST_BUF_WORDS * 4);
        self.invalidate_buf_prefix(&self.peaks_buf, (col_sat_off_u32 + 1) * 4);

        let hist = unsafe { &*(self.hist_buf.mapped as *const [u32; 256]) };
        let peaks_all = unsafe {
            std::slice::from_raw_parts(self.peaks_buf.mapped as *const u32, col_sat_off_u32 + 1)
        };
        let row_peaks_u32 = &peaks_all[0..col_peaks_off_u32];
        let col_peaks_u32 = &peaks_all[col_peaks_off_u32..col_sat_off_u32];
        let col_sat_count = peaks_all[col_sat_off_u32];

        Some(GpuStage1Output {
            hist,
            row_peaks_u32,
            col_peaks_u32,
            col_sat_count,
            roi_x0,
            roi_x1,
            resp_stride_u32: resp_stride_u32 as u32,
            upload_ms: self.last_upload_ms,
            dispatch_ms: self.last_dispatch_ms,
            device_name: self.device_name.as_str(),
            readback_cached: self.readback_cached,
            readback_coherent: self.readback_coherent,
        })
    }

    /// Stage 2 GPU submit: optionally restores pre-col-sat `resp_u32` (when CPU skipped the
    /// column pass) and runs `laser_steger_1d` sub-pixel ridge refinement directly against
    /// pure `DEVICE_LOCAL` `resp_u32` along each point's local contour normal `(nx, ny)`.
    pub fn run_steger_1d(
        &mut self,
        uniforms: &GpuStegerUniforms,
        pts: &mut [GpuStegerPt],
        undo_col_sat: bool,
    ) -> bool {
        if pts.is_empty() {
            return true;
        }
        let t0 = std::time::Instant::now();
        let pts_bytes = std::mem::size_of_val(pts);
        let kern_bytes = std::mem::size_of::<GpuStegerUniforms>();
        if !self.ensure_buf(
            BufSlot::StegerKern,
            kern_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostUpload,
        ) || !self.ensure_buf(
            BufSlot::StegerPts,
            pts_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            MemUsage::HostReadback,
        ) {
            return false;
        }
        if self.descriptors_dirty {
            self.update_descriptors();
        }

        if undo_col_sat {
            let hist_u32 = unsafe {
                std::slice::from_raw_parts_mut(self.hist_buf.mapped as *mut u32, HIST_BUF_WORDS)
            };
            hist_u32[261] = 1;
            self.flush_buf_prefix(&self.hist_buf, HIST_BUF_WORDS * 4);
        }

        unsafe {
            ptr::copy_nonoverlapping(
                uniforms as *const GpuStegerUniforms as *const u8,
                self.steger_kern_buf.mapped,
                kern_bytes,
            );
            ptr::copy_nonoverlapping(
                pts.as_ptr() as *const u8,
                self.steger_pts_buf.mapped,
                pts_bytes,
            );
        }
        self.flush_buf_prefix(&self.steger_kern_buf, kern_bytes);
        self.flush_buf_prefix(&self.steger_pts_buf, pts_bytes);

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
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    self.query_pool,
                    8,
                );
            }
            let pre_barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &pre_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );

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
            if undo_col_sat {
                (self.fns.cmd_push_constants)(
                    self.cmd_buf,
                    self.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<PushConstants>() as u32,
                    &self.last_push as *const PushConstants as *const c_void,
                );
                (self.fns.cmd_bind_pipeline)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.col_sat_apply_pipeline,
                );
                (self.fns.cmd_dispatch)(self.cmd_buf, 64, 1, 1);
                let undo_barrier = VkMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
                };
                (self.fns.cmd_pipeline_barrier)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &undo_barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }

            (self.fns.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.steger_1d_pipeline,
            );
            (self.fns.cmd_dispatch)(self.cmd_buf, pts.len().div_ceil(64) as u32, 1, 1);
            if self.query_pool != 0 {
                (self.fns.cmd_write_timestamp)(
                    self.cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    self.query_pool,
                    9,
                );
            }

            let post_barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_HOST_READ_BIT,
            };
            (self.fns.cmd_pipeline_barrier)(
                self.cmd_buf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &post_barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }

        if unsafe { (self.fns.end_command_buffer)(self.cmd_buf) } != VK_SUCCESS {
            return false;
        }
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &self.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        if unsafe { (self.fns.queue_submit)(self.queue, 1, &submit, self.fence) } != VK_SUCCESS {
            return false;
        }
        let wait_res =
            unsafe { (self.fns.wait_for_fences)(self.device, 1, &self.fence, 1, 2_000_000_000) };
        let _ = unsafe { (self.fns.reset_fences)(self.device, 1, &self.fence) };
        if wait_res != VK_SUCCESS {
            return false;
        }
        self.last_steger_wall_ms = (t0.elapsed().as_secs_f64() * 1000.0) as f32;
        self.last_steger_ran = true;
        self.last_dispatch_ms += self.last_steger_wall_ms;
        if let Some(d) = self.read_ts_deltas_ms(8, 2) {
            self.last_steger_gpu_ms = d[0];
        }

        self.invalidate_buf_prefix(&self.steger_pts_buf, pts_bytes);
        unsafe {
            ptr::copy_nonoverlapping(
                self.steger_pts_buf.mapped as *const GpuStegerPt,
                pts.as_mut_ptr(),
                pts.len(),
            );
        }
        true
    }

    fn destroy_device_objects(&mut self) {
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
                &mut self.steger_1d_pipeline,
                &mut self.col_sat_apply_pipeline,
                &mut self.col_peaks_pipeline,
                &mut self.col_sat_find_pipeline,
                &mut self.hist_thresh_pipeline,
                &mut self.col_pipeline,
                &mut self.row_peaks_pipeline,
                &mut self.pipeline,
            ] {
                if *pipe != 0 {
                    (self.fns.destroy_pipeline)(self.device, *pipe, ptr::null());
                    *pipe = 0;
                }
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
                &mut self.steger_1d_shader_module,
                &mut self.col_sat_apply_shader_module,
                &mut self.col_peaks_shader_module,
                &mut self.col_sat_find_shader_module,
                &mut self.hist_thresh_shader_module,
                &mut self.col_shader_module,
                &mut self.row_peaks_shader_module,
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
}
