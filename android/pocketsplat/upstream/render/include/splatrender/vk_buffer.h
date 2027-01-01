#pragma once

#include <vk_mem_alloc.h>
#include <volk.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "splatcore/result.h"

namespace splatrender {

class Context;

// VMA-backed buffer. Pass VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
// VMA_ALLOCATION_CREATE_MAPPED_BIT in `alloc_flags` for persistently mapped upload buffers;
// device-local buffers are filled via staging copies (renderer-side, later).
class Buffer {
public:
    Buffer() = default;
    ~Buffer() { destroy(); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept { *this = static_cast<Buffer&&>(other); }
    Buffer& operator=(Buffer&& other) noexcept;

    splatcore::Status init(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                           VmaAllocationCreateFlags alloc_flags = 0);
    // Allocates a device-local buffer with `usage | TRANSFER_DST`. On UMA devices, attempts a
    // directly mapped DEVICE_LOCAL | HOST_VISIBLE allocation first (check
    // is_device_local_host_visible() / mapped() != nullptr); falls back to standard device-local
    // memory when the driver does not grant both flags.
    splatcore::Status init_uma_or_device(Context& context, VkDeviceSize size, VkBufferUsageFlags usage);
    void destroy();

    VkBuffer handle() const { return m_buffer; }
    // Unique per allocation for the process lifetime (0 = none). Drivers recycle VkBuffer handle
    // values after vkDestroyBuffer, so caches keyed on handle() can silently go stale.
    std::uint64_t id() const { return m_id; }
    VkDeviceSize size() const { return m_size; }
    void* mapped() const { return m_mapped; }  // non-null only with the MAPPED create flag
    VkMemoryPropertyFlags memory_properties() const { return m_memory_properties; }
    bool is_device_local_host_visible() const {
        constexpr VkMemoryPropertyFlags kDirectFlags =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        return m_mapped != nullptr && (m_memory_properties & kDirectFlags) == kDirectFlags;
    }
    // Makes host writes to mapped() visible to device reads (no-op on host-coherent memory).
    void flush();
    // Makes device writes visible to host reads of mapped() (no-op on host-coherent memory).
    void invalidate();

private:
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    VmaAllocation m_allocation = VK_NULL_HANDLE;
    VkDeviceSize m_size = 0;
    void* m_mapped = nullptr;
    VkMemoryPropertyFlags m_memory_properties = 0;
    std::uint64_t m_id = 0;
};

// Batches initial uploads of one or more device-local buffers. On UMA devices where VMA grants
// DEVICE_LOCAL | HOST_VISIBLE memory, add() copies directly into the target buffer with zero
// staging allocation or queue submission. On discrete GPUs (or UMA fallback), add() queues staging
// copies and flush() submits all of them in one command buffer with a single fence wait (no
// vkQueueWaitIdle). Destination `out` buffers passed to add() must stay alive until flush() returns.
class UploadBatch {
public:
    UploadBatch() = default;
    ~UploadBatch() = default;
    UploadBatch(const UploadBatch&) = delete;
    UploadBatch& operator=(const UploadBatch&) = delete;
    UploadBatch(UploadBatch&&) noexcept = default;
    UploadBatch& operator=(UploadBatch&&) noexcept = default;

    splatcore::Status add(Context& ctx, const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                          Buffer& out);
    splatcore::Status flush(Context& ctx);

    bool empty() const { return m_pending.empty(); }
    std::size_t pending_count() const { return m_pending.size(); }

private:
    struct PendingCopy {
        Buffer staging;
        VkBuffer dst = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
    };

    std::vector<PendingCopy> m_pending;
};

// Creates a device-local buffer with `usage | TRANSFER_DST` and fills it from `data`. Uses a direct
// zero-copy write on UMA devices when VMA grants DEVICE_LOCAL | HOST_VISIBLE, otherwise performs a
// one-shot staging copy with a fence wait (load-time only, never per frame).
splatcore::Status create_device_buffer(Context& context, const void* data, VkDeviceSize size,
                                       VkBufferUsageFlags usage, Buffer& out);

}  // namespace splatrender
