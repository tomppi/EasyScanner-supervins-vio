#include "splatrender/vk_context.h"

#include <VkBootstrap.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace splatrender {
namespace {

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT /*type*/,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data,
                                              void* user_data) {
    auto* context = static_cast<Context*>(user_data);
    if (severity &
        (VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)) {
        context->count_validation_message();
        std::fprintf(stderr, "[vulkan] %s\n", data->pMessage ? data->pMessage : "(no message)");
    }
    return VK_FALSE;
}

std::string version_string(std::uint32_t version) {
    return std::to_string(VK_API_VERSION_MAJOR(version)) + "." +
           std::to_string(VK_API_VERSION_MINOR(version)) + "." +
           std::to_string(VK_API_VERSION_PATCH(version));
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

const char* type_name(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return "integrated";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return "discrete";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return "virtual";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return "CPU";
        default:
            return "other";
    }
}

constexpr const char* kDriverHint = "Updating the graphics driver usually adds Vulkan 1.3 support.";

}  // namespace

splatcore::Status Context::init(const ContextCreateInfo& info) {
    using splatcore::Status;
    m_devices_found.clear();
    if (volkInitialize() != VK_SUCCESS) {
        return Status::failure(
            std::string("No Vulkan driver was found on this computer (the Vulkan loader is missing). ") +
            kDriverHint);
    }
    // The loader's own version caps what any instance can ask for (1.0 loaders lack the query).
    std::uint32_t loader_version = VK_API_VERSION_1_0;
    if (vkEnumerateInstanceVersion != nullptr) vkEnumerateInstanceVersion(&loader_version);
    if (loader_version < VK_API_VERSION_1_3) {
        return Status::failure("The installed Vulkan runtime is version " + version_string(loader_version) +
                               "; PocketSplat needs Vulkan 1.3. " + kDriverHint);
    }

    vkb::InstanceBuilder instance_builder;
    instance_builder.set_app_name(info.app_name).set_engine_name("splatrender").require_api_version(1, 3, 0);
    if (info.enable_validation) {
        instance_builder.request_validation_layers(true)
            .set_debug_callback(debug_callback)
            .set_debug_callback_user_data_pointer(this)
            .set_debug_messenger_severity(VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                          VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            .set_debug_messenger_type(VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                      VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT);
    }
    auto instance_result = instance_builder.build();
    if (!instance_result) {
        return Status::failure("instance creation failed: " + instance_result.error().message());
    }
    m_instance = instance_result->instance;
    m_messenger = instance_result->debug_messenger;
    volkLoadInstance(m_instance);

    // Every GPU the driver reports, for the messages below and for hosts (--list-gpus).
    {
        std::uint32_t count = 0;
        vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(m_instance, &count, devices.data());
        for (VkPhysicalDevice device : devices) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(device, &properties);
            m_devices_found += std::string(properties.deviceName) + " (Vulkan " +
                               version_string(properties.apiVersion) + ", " +
                               type_name(properties.deviceType) + ")\n";
        }
    }

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    // glslang emits OpDemoteToHelperInvocation for `discard` when targeting vulkan1.3.
    features13.shaderDemoteToHelperInvocation = VK_TRUE;
    // Specialization-constant workgroup sizes (local_size_x_id) compile to LocalSizeId.
    features13.maintenance4 = VK_TRUE;
    // Both mandatory in 1.3. Lets the sort require 16-lane subgroups where the size varies (Intel
    // reports 8-32); fixed-size GPUs (Adreno 64, NVIDIA 32) never use it.
    features13.subgroupSizeControl = VK_TRUE;
    features13.computeFullSubgroups = VK_TRUE;

    vkb::PhysicalDeviceSelector selector(*instance_result);
    selector.set_minimum_version(1, 3)
        .set_required_features_12(features12)
        .set_required_features_13(features13)
        .defer_surface_initialization();
    if (info.request_dynamic_rendering_extension) {
        selector.add_required_extension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    }
    auto suitable = selector.select_devices();
    if (!suitable || suitable->empty()) {
        return Status::failure(
            "No GPU on this computer supports Vulkan 1.3 with the features PocketSplat needs "
            "(dynamic rendering, synchronization2, maintenance4, timeline semaphores). GPUs found:\n" +
            (m_devices_found.empty() ? std::string("(none)\n") : m_devices_found) + kDriverHint);
    }
    vkb::Result<vkb::PhysicalDevice> physical_result = selector.select();  // the default: discrete first
    if (info.preferred_device != nullptr && info.preferred_device[0] != '\0') {
        const std::string wanted = lower(info.preferred_device);
        auto match = std::find_if(suitable->begin(), suitable->end(), [&](const vkb::PhysicalDevice& device) {
            return lower(device.name).find(wanted) != std::string::npos;
        });
        if (match == suitable->end()) {
            std::string names;
            for (const vkb::PhysicalDevice& device : *suitable) names += device.name + "\n";
            return Status::failure("No suitable GPU matches \"" + std::string(info.preferred_device) +
                                   "\". Suitable GPUs:\n" + names);
        }
        physical_result = *match;
    }
    if (!physical_result) {
        return Status::failure("no suitable Vulkan 1.3 device: " + physical_result.error().message());
    }

    // Optional (EXT, multi-vendor): lets VMA report the OS's real budget for the scene-size limit.
    vkb::PhysicalDevice physical = *physical_result;
    m_memory_budget_ext = physical.enable_extension_if_present(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    // Optional (Vulkan 1.1 core feature): enables 16-bit storage buffer access when supported.
    VkPhysicalDeviceVulkan11Features features11{};
    features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    features11.storageBuffer16BitAccess = VK_TRUE;
    m_has_16bit_storage = physical.enable_extension_features_if_present(features11);

    // Optional (Vulkan 1.0 core feature): enables largePoints so point_cloud.vert gl_PointSize > 1.0
    // is validation-clean on devices that support it (non-fatal if absent).
    VkPhysicalDeviceFeatures optional_features{};
    optional_features.largePoints = VK_TRUE;
    (void)physical.enable_features_if_present(optional_features);

    auto device_result = vkb::DeviceBuilder(physical).build();
    if (!device_result) {
        return Status::failure("device creation failed: " + device_result.error().message());
    }
    m_physical_device = physical.physical_device;
    m_device = device_result->device;
    volkLoadDevice(m_device);

    auto queue_result = device_result->get_queue(vkb::QueueType::graphics);
    auto family_result = device_result->get_queue_index(vkb::QueueType::graphics);
    if (!queue_result || !family_result) return Status::failure("no graphics queue");
    m_queue = queue_result.value();
    m_queue_family = family_result.value();

    VkPhysicalDeviceVulkan13Properties properties13{};
    properties13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &properties13;
    vkGetPhysicalDeviceProperties2(m_physical_device, &properties2);
    const VkPhysicalDeviceProperties& properties = properties2.properties;
    m_min_subgroup_size = properties13.minSubgroupSize;
    m_max_subgroup_size = properties13.maxSubgroupSize;
    m_compute_subgroup_size_control =
        (properties13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    m_timestamp_period_ns = properties.limits.timestampPeriod;
    m_max_storage_buffer_range = properties.limits.maxStorageBufferRange;
    m_max_workgroup_count_x = properties.limits.maxComputeWorkGroupCount[0];
    m_vendor_id = properties.vendorID;
    m_device_id = properties.deviceID;
    std::memcpy(m_pipeline_cache_uuid, properties.pipelineCacheUUID, VK_UUID_SIZE);
    std::snprintf(m_device_name, sizeof(m_device_name), "%s", properties.deviceName);

    // Detect unified memory (UMA): true when every device-local heap has a host-visible memory
    // type, or when the device is an integrated GPU exposing a DEVICE_LOCAL | HOST_VISIBLE type.
    {
        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(m_physical_device, &mem_props);
        bool has_device_local_host_visible = false;
        bool heap_has_host_visible[VK_MAX_MEMORY_HEAPS] = {};
        for (std::uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            const VkMemoryType& type = mem_props.memoryTypes[i];
            const VkMemoryPropertyFlags flags = type.propertyFlags;
            constexpr VkMemoryPropertyFlags kUmaFlags =
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            if ((flags & kUmaFlags) == kUmaFlags) {
                has_device_local_host_visible = true;
            }
            if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 &&
                type.heapIndex < VK_MAX_MEMORY_HEAPS) {
                heap_has_host_visible[type.heapIndex] = true;
            }
        }
        std::uint32_t device_local_heaps = 0;
        bool all_device_local_heaps_host_visible = true;
        for (std::uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
            if ((mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                ++device_local_heaps;
                if (!heap_has_host_visible[h]) all_device_local_heaps_host_visible = false;
            }
        }
        m_is_uma = (device_local_heaps > 0 && all_device_local_heaps_host_visible &&
                    has_device_local_host_visible) ||
                   (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                    has_device_local_host_visible);
    }

    m_depth_format = find_depth_format();

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    VmaAllocatorCreateInfo allocator_info{};
    allocator_info.physicalDevice = m_physical_device;
    allocator_info.device = m_device;
    allocator_info.instance = m_instance;
    allocator_info.vulkanApiVersion = VK_API_VERSION_1_3;
    allocator_info.pVulkanFunctions = &functions;
    if (m_memory_budget_ext) allocator_info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    if (vmaCreateAllocator(&allocator_info, &m_allocator) != VK_SUCCESS) {
        return Status::failure("VMA allocator creation failed");
    }

    init_pipeline_cache(info.pipeline_cache_path != nullptr ? std::string(info.pipeline_cache_path)
                                                            : std::string());
    return Status::success();
}

VkFormat Context::find_depth_format() const {
    if (m_physical_device == VK_NULL_HANDLE) return VK_FORMAT_UNDEFINED;
    constexpr VkFormat kCandidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM,
    };
    for (VkFormat fmt : kCandidates) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(m_physical_device, fmt, &props);
        if ((props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0) {
            return fmt;
        }
    }
    return VK_FORMAT_UNDEFINED;
}

void Context::init_pipeline_cache(const std::string& cache_path) {
    if (m_device == VK_NULL_HANDLE) return;
    m_pipeline_cache_path = cache_path;

    std::vector<std::uint8_t> initial_data;
    if (!cache_path.empty()) {
        std::ifstream file(cache_path, std::ios::binary | std::ios::ate);
        if (file) {
            const std::ifstream::pos_type end = file.tellg();
            constexpr std::size_t kMaxCacheBytes = 64u * 1024u * 1024u;
            if (end >= static_cast<std::ifstream::pos_type>(sizeof(VkPipelineCacheHeaderVersionOne)) &&
                static_cast<std::uint64_t>(end) <= kMaxCacheBytes) {
                std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
                file.seekg(0, std::ios::beg);
                if (file.read(reinterpret_cast<char*>(bytes.data()),
                              static_cast<std::streamsize>(bytes.size()))) {
                    VkPipelineCacheHeaderVersionOne header{};
                    std::memcpy(&header, bytes.data(), sizeof(header));
                    if (header.headerSize >= sizeof(VkPipelineCacheHeaderVersionOne) &&
                        header.headerSize <= bytes.size() &&
                        header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
                        header.vendorID == m_vendor_id && header.deviceID == m_device_id &&
                        std::memcmp(header.pipelineCacheUUID, m_pipeline_cache_uuid, VK_UUID_SIZE) == 0) {
                        initial_data = std::move(bytes);
                    }
                }
            }
        }
    }

    VkPipelineCacheCreateInfo cache_info{};
    cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cache_info.initialDataSize = initial_data.size();
    cache_info.pInitialData = initial_data.empty() ? nullptr : initial_data.data();

    VkPipelineCache new_cache = VK_NULL_HANDLE;
    VkResult res = vkCreatePipelineCache(m_device, &cache_info, nullptr, &new_cache);
    if (res != VK_SUCCESS && !initial_data.empty()) {
        cache_info.initialDataSize = 0;
        cache_info.pInitialData = nullptr;
        res = vkCreatePipelineCache(m_device, &cache_info, nullptr, &new_cache);
    }
    if (res != VK_SUCCESS) return;

    if (m_pipeline_cache != VK_NULL_HANDLE) {
        vkMergePipelineCaches(m_device, new_cache, 1, &m_pipeline_cache);
        vkDestroyPipelineCache(m_device, m_pipeline_cache, nullptr);
    }
    m_pipeline_cache = new_cache;
}

void Context::save_pipeline_cache() const {
    if (m_device == VK_NULL_HANDLE || m_pipeline_cache == VK_NULL_HANDLE ||
        m_pipeline_cache_path.empty()) {
        return;
    }
    std::size_t data_size = 0;
    if (vkGetPipelineCacheData(m_device, m_pipeline_cache, &data_size, nullptr) != VK_SUCCESS ||
        data_size == 0) {
        return;
    }
    std::vector<std::uint8_t> data(data_size);
    if (vkGetPipelineCacheData(m_device, m_pipeline_cache, &data_size, data.data()) != VK_SUCCESS ||
        data_size == 0) {
        return;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path target(m_pipeline_cache_path);
    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path(), ec);
    }
    const fs::path tmp_path(m_pipeline_cache_path + ".tmp");
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data_size));
        out.flush();
        if (!out.good()) {
            out.close();
            fs::remove(tmp_path, ec);
            return;
        }
    }
    fs::rename(tmp_path, target, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
    }
}

void Context::wait_idle() const {
    if (m_device == VK_NULL_HANDLE) return;
    const std::lock_guard<std::mutex> lock(m_queue_mutex);
    vkDeviceWaitIdle(m_device);
}

void Context::destroy() {
    if (m_pipeline_cache != VK_NULL_HANDLE) {
        save_pipeline_cache();
        if (m_device != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(m_device, m_pipeline_cache, nullptr);
        }
        m_pipeline_cache = VK_NULL_HANDLE;
    }
    m_pipeline_cache_path.clear();
    if (m_allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(m_allocator);
        m_allocator = VK_NULL_HANDLE;
    }
    if (m_device != VK_NULL_HANDLE) {
        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }
    if (m_messenger != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
        m_messenger = VK_NULL_HANDLE;
    }
    if (m_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
    m_physical_device = VK_NULL_HANDLE;
    m_queue = VK_NULL_HANDLE;
    m_has_16bit_storage = false;
    m_is_uma = false;
    m_depth_format = VK_FORMAT_UNDEFINED;
    m_vendor_id = 0;
    m_device_id = 0;
    std::memset(m_pipeline_cache_uuid, 0, sizeof(m_pipeline_cache_uuid));
}

std::uint32_t Context::largest_device_local_heap() const {
    const VkPhysicalDeviceMemoryProperties* memory = nullptr;
    vmaGetMemoryProperties(m_allocator, &memory);
    std::uint32_t best = 0;
    VkDeviceSize best_size = 0;
    for (std::uint32_t h = 0; h < memory->memoryHeapCount; ++h) {
        const VkMemoryHeap& heap = memory->memoryHeaps[h];
        if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 && heap.size > best_size) {
            best = h;
            best_size = heap.size;
        }
    }
    return best;
}

std::uint64_t Context::device_local_heap_size() const {
    if (m_allocator == VK_NULL_HANDLE) return 0;
    const VkPhysicalDeviceMemoryProperties* memory = nullptr;
    vmaGetMemoryProperties(m_allocator, &memory);
    return memory->memoryHeaps[largest_device_local_heap()].size;
}

std::uint64_t Context::device_local_available() const {
    if (m_allocator == VK_NULL_HANDLE) return 0;
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS] = {};
    vmaGetHeapBudgets(m_allocator, budgets);
    const VmaBudget& budget = budgets[largest_device_local_heap()];
    return budget.budget > budget.usage ? budget.budget - budget.usage : 0;
}

}  // namespace splatrender
