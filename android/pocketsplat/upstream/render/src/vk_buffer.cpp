#include "splatrender/vk_buffer.h"

#include <atomic>
#include <cstring>
#include <utility>

#include "splatrender/vk_context.h"

namespace splatrender {
namespace {

std::uint64_t next_buffer_id() {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        destroy();
        m_allocator = other.m_allocator;
        m_buffer = other.m_buffer;
        m_allocation = other.m_allocation;
        m_size = other.m_size;
        m_mapped = other.m_mapped;
        m_memory_properties = other.m_memory_properties;
        m_id = other.m_id;
        other.m_allocator = VK_NULL_HANDLE;
        other.m_buffer = VK_NULL_HANDLE;
        other.m_allocation = VK_NULL_HANDLE;
        other.m_size = 0;
        other.m_mapped = nullptr;
        other.m_memory_properties = 0;
        other.m_id = 0;
    }
    return *this;
}

splatcore::Status Buffer::init(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                               VmaAllocationCreateFlags alloc_flags) {
    using splatcore::Status;
    destroy();
    m_allocator = allocator;
    m_size = size;

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    alloc_info.flags = alloc_flags;

    VmaAllocationInfo result_info{};
    if (vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &m_buffer, &m_allocation, &result_info) !=
        VK_SUCCESS) {
        m_allocator = VK_NULL_HANDLE;
        m_size = 0;
        return Status::failure("buffer allocation failed (" + std::to_string(size) + " bytes)");
    }
    m_mapped = result_info.pMappedData;
    vmaGetAllocationMemoryProperties(allocator, m_allocation, &m_memory_properties);
    m_id = next_buffer_id();
    return Status::success();
}

splatcore::Status Buffer::init_uma_or_device(Context& context, VkDeviceSize size,
                                             VkBufferUsageFlags usage) {
    using splatcore::Status;
    destroy();
    const VkBufferUsageFlags full_usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (context.is_uma()) {
        VkBufferCreateInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = size;
        buffer_info.usage = full_usage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_info{};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                           VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VkBuffer buf = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        VmaAllocationInfo result_info{};
        if (vmaCreateBuffer(context.allocator(), &buffer_info, &alloc_info, &buf, &alloc,
                            &result_info) == VK_SUCCESS) {
            VkMemoryPropertyFlags props = 0;
            vmaGetAllocationMemoryProperties(context.allocator(), alloc, &props);
            constexpr VkMemoryPropertyFlags kDirectFlags =
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            if ((props & kDirectFlags) == kDirectFlags && result_info.pMappedData != nullptr) {
                m_allocator = context.allocator();
                m_buffer = buf;
                m_allocation = alloc;
                m_size = size;
                m_mapped = result_info.pMappedData;
                m_memory_properties = props;
                m_id = next_buffer_id();
                return Status::success();
            }
            // Driver did not grant DEVICE_LOCAL | HOST_VISIBLE: release and fall back to staging.
            vmaDestroyBuffer(context.allocator(), buf, alloc);
        }
    }
    return init(context.allocator(), size, full_usage);
}

void Buffer::flush() {
    if (m_allocation != VK_NULL_HANDLE) vmaFlushAllocation(m_allocator, m_allocation, 0, VK_WHOLE_SIZE);
}

void Buffer::invalidate() {
    if (m_allocation != VK_NULL_HANDLE) vmaInvalidateAllocation(m_allocator, m_allocation, 0, VK_WHOLE_SIZE);
}

void Buffer::destroy() {
    if (m_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(m_allocator, m_buffer, m_allocation);
        m_allocator = VK_NULL_HANDLE;
        m_buffer = VK_NULL_HANDLE;
        m_allocation = VK_NULL_HANDLE;
        m_mapped = nullptr;
        m_memory_properties = 0;
        m_size = 0;
        m_id = 0;
    }
}

splatcore::Status UploadBatch::add(Context& ctx, const void* data, VkDeviceSize size,
                                   VkBufferUsageFlags usage, Buffer& out) {
    using splatcore::Status;
    if (Status s = out.init_uma_or_device(ctx, size, usage); !s.ok()) {
        return s;
    }
    if (out.is_device_local_host_visible()) {
        if (size > 0) {
            std::memcpy(out.mapped(), data, static_cast<std::size_t>(size));
            out.flush();
        }
        return Status::success();
    }

    Buffer staging;
    if (Status s = staging.init(
            ctx.allocator(), size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        !s.ok()) {
        return s;
    }
    if (size > 0) {
        std::memcpy(staging.mapped(), data, static_cast<std::size_t>(size));
        staging.flush();
    }
    m_pending.push_back(PendingCopy{std::move(staging), out.handle(), size});
    return Status::success();
}

splatcore::Status UploadBatch::flush(Context& ctx) {
    using splatcore::Status;
    if (m_pending.empty()) return Status::success();

    VkDevice device = ctx.device();
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    auto cleanup = [&]() {
        if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
        if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
        m_pending.clear();
    };

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = ctx.queue_family();
    if (vkCreateCommandPool(device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging command pool creation failed");
    }

    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &alloc_info, &cmd) != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging command buffer allocation failed");
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging command buffer begin failed");
    }

    for (const PendingCopy& copy : m_pending) {
        if (copy.size == 0) continue;
        const VkBufferCopy region{0, 0, copy.size};
        vkCmdCopyBuffer(cmd, copy.staging.handle(), copy.dst, 1, &region);
    }

    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging command buffer end failed");
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &fence_info, nullptr, &fence) != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging fence creation failed");
    }

    VkCommandBufferSubmitInfo cmd_info{};
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmd_info.commandBuffer = cmd;
    VkSubmitInfo2 submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &cmd_info;

    VkResult submit_result = VK_SUCCESS;
    {
        const std::lock_guard<std::mutex> lock(ctx.queue_mutex());
        submit_result = vkQueueSubmit2(ctx.queue(), 1, &submit_info, fence);
    }
    if (submit_result != VK_SUCCESS) {
        cleanup();
        return Status::failure("staging copy submit failed");
    }

    // Wait on the fence outside queue_mutex() per Context::queue_mutex() contract.
    if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        ctx.wait_idle();
        cleanup();
        return Status::failure("staging copy fence wait failed");
    }

    cleanup();
    return Status::success();
}

splatcore::Status create_device_buffer(Context& context, const void* data, VkDeviceSize size,
                                       VkBufferUsageFlags usage, Buffer& out) {
    UploadBatch batch;
    if (splatcore::Status s = batch.add(context, data, size, usage, out); !s.ok()) {
        return s;
    }
    return batch.flush(context);
}

}  // namespace splatrender
