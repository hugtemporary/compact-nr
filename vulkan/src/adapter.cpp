// How a frame gets from Direct3D 12 to Vulkan and back: three resources made by Direct3D, shared, imported into Vulkan, and two
// Direct3D fences imported as timeline semaphores. The caller's lists copy into and out of the shared resources; the network
// runs on a Vulkan queue between the two fence values. Nothing waits on the CPU.
//
// The shared resources are buffers where the driver can import those (their rows are what the shaders read, no copy more), as a
// committed resource or, failing that, as a heap; else textures, with a copy on the Vulkan side at each end: the form DLSSNR-AMD
// runs with on AMD's Windows driver. NR_VK_SHARE=buffer, heap or texture forces one.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "adapter.h"

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "backend.h"
#include "log.h"

namespace nrvk {
namespace {
using Microsoft::WRL::ComPtr;
thread_local std::string last_error, last_path;

template <class F> int attempt(F&& run) noexcept {
    try { last_error.clear(); run(); return 0; }
    catch (const std::exception& e) { last_error = e.what(); }
    catch (...) { last_error = "unknown failure of the Vulkan adapter"; }
    return 1;
}
void check(HRESULT hr, const char* what) {
    if (SUCCEEDED(hr)) return;
    char text[160];
    std::snprintf(text, sizeof(text), "Direct3D 12: %s: HRESULT 0x%08lx", what, static_cast<unsigned long>(hr));
    throw std::runtime_error(text);
}

struct Handle {
    HANDLE value = nullptr;
    ~Handle() { if (value) CloseHandle(value); }
};

enum class Share { buffer, heap, texture };
const char* word(Share s) { return s == Share::buffer ? "shared buffers" : s == Share::heap ? "buffers in shared heaps" : "shared textures"; }

struct Shared {
    ComPtr<ID3D12Heap> heap;
    ComPtr<ID3D12Resource> resource;
    Buffer buffer;                 // imported, or (texture) memory of the card that the copies fill
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory image_memory = VK_NULL_HANDLE;
    const Device* on = nullptr;
    uint32_t width = 0, height = 0, pitch = 0, texel = 0;

    ~Shared() {
        if (image) vkDestroyImage(on->device, image, nullptr);
        if (image_memory) vkFreeMemory(on->device, image_memory, nullptr);
    }

    void create_buffer(ID3D12Device* d3d, const Device& device, uint32_t w, uint32_t h, uint32_t bytes, Share how) {
        on = &device;
        width = w; height = h; texel = bytes;
        pitch = (w * bytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) & ~(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1);
        const VkExternalMemoryHandleTypeFlagBits type = how == Share::heap ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT : VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkPhysicalDeviceExternalBufferInfo ask{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        ask.usage = usage; ask.handleType = type;
        VkExternalBufferProperties answer{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(device.physical, &ask, &answer);
        const auto features = answer.externalMemoryProperties.externalMemoryFeatures;
        if (!(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) throw std::runtime_error("the driver does not import a buffer of this kind");

        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = UINT64(pitch) * h;
        desc.Height = 1; desc.DepthOrArraySize = 1; desc.MipLevels = 1; desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const UINT64 allocation = d3d->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
        D3D12_HEAP_PROPERTIES local{};
        local.Type = D3D12_HEAP_TYPE_DEFAULT;
        Handle handle;
        if (how == Share::heap) {
            D3D12_HEAP_DESC hd{};
            hd.SizeInBytes = allocation; hd.Properties = local;
            hd.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
            check(d3d->CreateHeap(&hd, IID_PPV_ARGS(&heap)), "create a shared heap");
            check(d3d->CreatePlacedResource(heap.Get(), 0, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&resource)), "place a buffer");
            check(d3d->CreateSharedHandle(heap.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value), "share a heap");
        } else {
            check(d3d->CreateCommittedResource(&local, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&resource)), "create a shared buffer");
            check(d3d->CreateSharedHandle(resource.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value), "share a buffer");
        }
        VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        external.handleTypes = type;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
        info.size = desc.Width; info.usage = usage;
        buffer.device = &device;
        buffer.size = desc.Width;
        nrvk::check(vkCreateBuffer(device.device, &info, nullptr, &buffer.buffer), "create the imported buffer");
        VkMemoryRequirements need{};
        vkGetBufferMemoryRequirements(device.device, buffer.buffer, &need);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer = buffer.buffer;
        const bool own = how == Share::buffer || (features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
        buffer.memory = import(device, handle.value, type, need.memoryTypeBits, allocation, own ? &dedicated : nullptr);
        nrvk::check(vkBindBufferMemory(device.device, buffer.buffer, buffer.memory, 0), "bind the imported memory");
    }

    void create_texture(ID3D12Device* d3d, const Device& device, uint32_t w, uint32_t h, DXGI_FORMAT format, VkFormat vk, uint32_t bytes) {
        on = &device;
        width = w; height = h; texel = bytes;
        pitch = w * bytes;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = w; desc.Height = h; desc.DepthOrArraySize = 1; desc.MipLevels = 1; desc.SampleDesc.Count = 1;
        desc.Format = format;
        D3D12_HEAP_PROPERTIES local{};
        local.Type = D3D12_HEAP_TYPE_DEFAULT;
        check(d3d->CreateCommittedResource(&local, D3D12_HEAP_FLAG_SHARED, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&resource)), "create a shared texture");
        Handle handle;
        check(d3d->CreateSharedHandle(resource.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value), "share a texture");
        VkExternalMemoryImageCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
        external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &external};
        info.imageType = VK_IMAGE_TYPE_2D; info.format = vk; info.extent = {w, h, 1}; info.mipLevels = 1; info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT; info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        nrvk::check(vkCreateImage(device.device, &info, nullptr, &image), "create the imported image");
        VkMemoryRequirements need{};
        vkGetImageMemoryRequirements(device.device, image, &need);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = image;
        image_memory = import(device, handle.value, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, need.memoryTypeBits, need.size, &dedicated);
        nrvk::check(vkBindImageMemory(device.device, image, image_memory, 0), "bind the imported texture");
        buffer.create(device, VkDeviceSize(pitch) * h, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    static VkDeviceMemory import(const Device& device, HANDLE handle, VkExternalMemoryHandleTypeFlagBits type, uint32_t types, VkDeviceSize size, VkMemoryDedicatedAllocateInfo* dedicated) {
        VkMemoryWin32HandlePropertiesKHR can{VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
        if (vkGetMemoryWin32HandlePropertiesKHR && vkGetMemoryWin32HandlePropertiesKHR(device.device, type, handle, &can) == VK_SUCCESS && (can.memoryTypeBits & types)) types &= can.memoryTypeBits;
        VkImportMemoryWin32HandleInfoKHR from{VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, dedicated};
        from.handleType = type; from.handle = handle;
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &from};
        info.allocationSize = size;
        info.memoryTypeIndex = device.memory_type(types, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory memory = VK_NULL_HANDLE;
        nrvk::check(vkAllocateMemory(device.device, &info, nullptr, &memory), "import the shared memory");
        return memory;
    }

    // Texture form: between the image and the buffer the shaders use, with the hand-over from and to Direct3D.
    void copy(VkCommandBuffer cmd, uint32_t family, bool in) const {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.image = image; b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.dstAccessMask = in ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = in ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED; b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = in ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = in ? family : VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy area{};
        area.bufferRowLength = width;
        area.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        area.imageExtent = {width, height, 1};
        if (in) vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer.buffer, 1, &area);
        else vkCmdCopyBufferToImage(cmd, buffer.buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &area);
        b.srcAccessMask = b.dstAccessMask; b.dstAccessMask = 0;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = family; b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
};

struct SharedFence {
    ComPtr<ID3D12Fence> fence;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    const Device* on = nullptr;
    ~SharedFence() { if (semaphore) vkDestroySemaphore(on->device, semaphore, nullptr); }

    void create(ID3D12Device* d3d, const Device& device) {
        on = &device;
        if (!vkImportSemaphoreWin32HandleKHR) throw std::runtime_error("the driver shares no fences (VK_KHR_external_semaphore_win32)");
        check(d3d->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)), "create a shared fence");
        Handle handle;
        check(d3d->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &handle.value), "share a fence");
        VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
        nrvk::check(vkCreateSemaphore(device.device, &info, nullptr, &semaphore), "create a semaphore");
        VkImportSemaphoreWin32HandleInfoKHR from{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR};
        from.semaphore = semaphore;
        from.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
        from.handle = handle.value;
        nrvk::check(vkImportSemaphoreWin32HandleKHR(device.device, &from), "import a Direct3D fence");
    }
};

struct Bridge {
    std::shared_ptr<Device> device;
    Share share = Share::buffer;
    Shared input, output, motion, motion_half;    // motion_half: RG16F, a texture of its own in the texture form
    SharedFence ready, done;
    std::unique_ptr<Network> network;             // goes first
    uint32_t width = 0, height = 0, guide_width = 0, guide_height = 0;
    uint32_t motion_width = 0, motion_height = 0;
    DXGI_FORMAT motion_format = DXGI_FORMAT_UNKNOWN;
    uint64_t last_serial = 0;
    float intensity = 1.0f;
    bool failed = false;
    ~Bridge() { network.reset(); }
};

void make_shared(Bridge& b, ID3D12Device* d3d, std::string& log) {
    const char* forced = std::getenv("NR_VK_SHARE");
    std::vector<Share> order{Share::buffer, Share::heap, Share::texture};
    if (forced && *forced) order = {!std::strcmp(forced, "heap") ? Share::heap : !std::strcmp(forced, "texture") ? Share::texture : Share::buffer};
    std::string last;
    for (const Share how : order) {
        try {
            Shared* const all[] = {&b.input, &b.output, &b.motion, &b.motion_half};
            for (Shared* s : all) { s->~Shared(); new (s) Shared; }
            if (how == Share::texture) {
                b.input.create_texture(d3d, *b.device, b.width, b.height, DXGI_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 4);
                b.output.create_texture(d3d, *b.device, b.width, b.height, DXGI_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 4);
                b.motion.create_texture(d3d, *b.device, b.guide_width, b.guide_height, DXGI_FORMAT_R32G32_FLOAT, VK_FORMAT_R32G32_SFLOAT, 8);
                b.motion_half.create_texture(d3d, *b.device, b.guide_width, b.guide_height, DXGI_FORMAT_R16G16_FLOAT, VK_FORMAT_R16G16_SFLOAT, 4);
            } else {
                b.input.create_buffer(d3d, *b.device, b.width, b.height, 4, how);
                b.output.create_buffer(d3d, *b.device, b.width, b.height, 4, how);
                b.motion.create_buffer(d3d, *b.device, b.guide_width, b.guide_height, 8, how);
            }
            b.share = how;
            log += std::string("sharing: ") + word(how) + "\n";
            return;
        } catch (const std::exception& e) {
            last = e.what();
            log += std::string("sharing: no ") + word(how) + ": " + last + "\n";
        }
    }
    throw std::runtime_error("no way to share memory between Direct3D 12 and Vulkan: " + last);
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

// A copy between a texture of the host's and a shared resource. The shared one rests in COMMON.
void copy(ID3D12GraphicsCommandList* list, ID3D12Resource* host, const Shared& shared, Share how, DXGI_FORMAT format, uint32_t left, uint32_t width, uint32_t height, bool in) {
    D3D12_TEXTURE_COPY_LOCATION outside{}, own{};
    outside.pResource = host;
    outside.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    own.pResource = shared.resource.Get();
    if (how == Share::texture) own.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    else {
        own.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        own.PlacedFootprint.Footprint = {format, shared.width, height, 1, shared.pitch};
    }
    auto b = transition(shared.resource.Get(), D3D12_RESOURCE_STATE_COMMON, in ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &b);
    const D3D12_BOX area{left, 0, 0, width, height, 1};
    list->CopyTextureRegion(in ? &own : &outside, left, 0, 0, in ? &outside : &own, &area);
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    list->ResourceBarrier(1, &b);
}

// The picture's own format, which is the one a footprint of it carries: 8-bit R G B A, typeless, UNORM or sRGB.
DXGI_FORMAT picture_format(ID3D12Resource* r, uint32_t width, uint32_t height) {
    const auto d = r->GetDesc();
    const bool rgba8 = d.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM || d.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    if (!rgba8 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.Width < width || d.Height < height || d.SampleDesc.Count != 1)
        throw std::runtime_error("the picture is not an 8-bit RGBA texture of the network's size");
    return d.Format;
}

Bridge& bridge_of(void* p) {
    if (!p) throw std::runtime_error("no session");
    return *static_cast<Bridge*>(p);
}

int record_input(void* p, void* list_, void* color, void* vectors, uint32_t mw, uint32_t mh, bool barriers) {
    return attempt([&] {
        auto& b = bridge_of(p);
        if (!list_ || !color) throw std::runtime_error("no picture");
        auto* list = static_cast<ID3D12GraphicsCommandList*>(list_);
        auto* picture = static_cast<ID3D12Resource*>(color);
        auto* motion = static_cast<ID3D12Resource*>(vectors);
        const DXGI_FORMAT format = picture_format(picture, b.width, b.height);
        b.motion_format = DXGI_FORMAT_UNKNOWN;
        if (motion && mw && mh && mw <= b.guide_width && mh <= b.guide_height) {
            const auto d = motion->GetDesc();
            if ((d.Format == DXGI_FORMAT_R16G16_FLOAT || d.Format == DXGI_FORMAT_R32G32_FLOAT) && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
                if (d.Width < mw || d.Height < mh || d.SampleDesc.Count != 1) throw std::runtime_error("the motion field is smaller than it is said to be");
                b.motion_format = d.Format;
            }
        }
        b.motion_width = mw; b.motion_height = mh;
        auto one = [&](ID3D12Resource* r, const Shared& to, DXGI_FORMAT f, uint32_t w, uint32_t h) {
            auto change = transition(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
            if (barriers) list->ResourceBarrier(1, &change);
            copy(list, r, to, b.share, f, 0, w, h, true);
            std::swap(change.Transition.StateBefore, change.Transition.StateAfter);
            if (barriers) list->ResourceBarrier(1, &change);
        };
        one(picture, b.input, format, b.width, b.height);
        if (b.motion_format != DXGI_FORMAT_UNKNOWN)
            one(motion, b.share == Share::texture && b.motion_format == DXGI_FORMAT_R16G16_FLOAT ? b.motion_half : b.motion, b.motion_format, mw, mh);
    });
}
}   // namespace

const char* d3d12_error() { return last_error.c_str(); }

int d3d12_create(const wchar_t* weights, void* device_ptr, uint32_t width, uint32_t height, uint32_t guide_width, uint32_t guide_height, void** result) {
    if (result) *result = nullptr;
    std::string log;
    const int status = attempt([&] {
        auto* d3d = static_cast<ID3D12Device*>(device_ptr);
        if (!d3d || !weights || !result || !width || !height || !guide_width || !guide_height || std::max({width, height, guide_width, guide_height}) > 16384)
            throw std::runtime_error("invalid sizes or no Direct3D 12 device");
        const LUID luid = d3d->GetAdapterLuid();
        auto b = std::make_unique<Bridge>();
        b->device = open_device(reinterpret_cast<const uint8_t*>(&luid));
        log += describe(b->device->caps);
        if (!b->device->caps.external_memory || !b->device->caps.external_semaphore) throw std::runtime_error("the Vulkan driver does not share memory or fences with Direct3D");
        b->width = width; b->height = height; b->guide_width = guide_width; b->guide_height = guide_height;
        make_shared(*b, d3d, log);
        b->ready.create(d3d, *b->device);
        b->done.create(d3d, *b->device);
        b->network = make_network(b->device, weights, width, height, log);
        Io io{b->input.buffer.buffer, b->output.buffer.buffer, b->motion.buffer.buffer, b->share != Share::texture, {}, {}};
        if (b->share == Share::texture) {
            Bridge* self = b.get();
            const uint32_t family = b->device->family;
            io.before = [self, family](VkCommandBuffer cmd) {
                self->input.copy(cmd, family, true);
                if (self->motion_format == DXGI_FORMAT_R32G32_FLOAT) self->motion.copy(cmd, family, true);
                if (self->motion_format == DXGI_FORMAT_R16G16_FLOAT) {
                    // One buffer is bound for the vectors: the half ones go through the start of it.
                    self->motion_half.copy(cmd, family, true);
                    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &m, 0, nullptr, 0, nullptr);
                    const VkBufferCopy all{0, 0, self->motion_half.buffer.size};
                    vkCmdCopyBuffer(cmd, self->motion_half.buffer.buffer, self->motion.buffer.buffer, 1, &all);
                }
            };
            io.after = [self, family](VkCommandBuffer cmd) { self->output.copy(cmd, family, false); };
        }
        b->network->bind(io);
        *result = b.release();
    });
    const std::string size = std::to_string(width) + "x" + std::to_string(height);
    log_line("---- Vulkan backend: " + size + ", vectors up to " + std::to_string(guide_width) + "x" + std::to_string(guide_height));
    log_text(log);
    log_line("switches: " + log_switches());
    if (status) log_line("ERROR: the engine was not made: " + last_error);
    else {
        const auto& network = *static_cast<Bridge*>(*result)->network;
        log_line("engine made: padded " + std::to_string(network.geometry().pw) + "x" + std::to_string(network.geometry().ph) + ", "
                 + std::to_string(network.memory_used() >> 20) + " MiB on the card");
    }
    return status;
}

void d3d12_destroy(void* p) { attempt([&] { delete static_cast<Bridge*>(p); }); }
void* d3d12_input_fence(void* p) { return p ? static_cast<Bridge*>(p)->ready.fence.Get() : nullptr; }
void* d3d12_output_fence(void* p) { return p ? static_cast<Bridge*>(p)->done.fence.Get() : nullptr; }

int d3d12_record_input(void* p, void* list, void* color, void* motion, uint32_t mw, uint32_t mh) { return record_input(p, list, color, motion, mw, mh, true); }
int d3d12_record_input_copies(void* p, void* list, void* color, void* motion, uint32_t mw, uint32_t mh) { return record_input(p, list, color, motion, mw, mh, false); }

int d3d12_enqueue(void* p, uint64_t serial, uint32_t reset, float scale_x, float scale_y) {
    return attempt([&] {
        auto& b = bridge_of(p);
        if (serial <= b.last_serial) throw std::runtime_error("the fence values must increase");
        FrameIn in;
        in.reset = reset != 0;
        in.in_pitch = b.input.pitch; in.out_pitch = b.output.pitch;
        in.intensity = b.intensity;
        if (b.motion_format != DXGI_FORMAT_UNKNOWN) {
            in.motion = true;
            in.motion_half = b.motion_format == DXGI_FORMAT_R16G16_FLOAT;
            in.motion_w = b.motion_width; in.motion_h = b.motion_height;
            in.motion_pitch = b.share == Share::texture && in.motion_half ? b.motion_half.pitch : b.motion.pitch;
            in.scale_x = scale_x; in.scale_y = scale_y;
        }
        try {
            b.network->submit(in, b.ready.semaphore, serial, b.done.semaphore, serial);
        } catch (const std::exception& e) {
            if (!b.failed) log_line("ERROR: frame " + std::to_string(serial) + ": " + e.what());
            b.failed = true;
            throw;
        }
        b.last_serial = serial;
    });
}

int d3d12_record_output(void* p, void* list_, void* output) {
    return attempt([&] {
        auto& b = bridge_of(p);
        if (!list_ || !output) throw std::runtime_error("no picture");
        auto* list = static_cast<ID3D12GraphicsCommandList*>(list_);
        auto* target = static_cast<ID3D12Resource*>(output);
        const DXGI_FORMAT format = picture_format(target, b.width, b.height);
        auto change = transition(target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        list->ResourceBarrier(1, &change);
        copy(list, target, b.output, b.share, format, 0, b.width, b.height, false);
        std::swap(change.Transition.StateBefore, change.Transition.StateAfter);
        list->ResourceBarrier(1, &change);
    });
}

int d3d12_record_output_copy(void* p, void* list, void* output, uint32_t left) {
    return attempt([&] {
        auto& b = bridge_of(p);
        if (!list || !output) throw std::runtime_error("no picture");
        if (left >= b.width) throw std::runtime_error("nothing of the picture to copy");
        auto* target = static_cast<ID3D12Resource*>(output);
        copy(static_cast<ID3D12GraphicsCommandList*>(list), target, b.output, b.share, picture_format(target, b.width, b.height), left, b.width, b.height, false);
    });
}

void d3d12_set_intensity(void* p, float intensity) {
    if (p) static_cast<Bridge*>(p)->intensity = std::isnan(intensity) ? 1.0f : std::min(2.0f, std::max(0.0f, intensity));
}

int d3d12_set_params(void* p, const NrParams* params) { return attempt([&] { bridge_of(p).network->set_params(params); }); }

void* d3d12_buffer(void* p, uint32_t which, uint32_t* pitch) {
    if (pitch) *pitch = 0;
    if (!p || which > 2) return nullptr;
    auto& b = *static_cast<Bridge*>(p);
    if (b.share == Share::texture) return nullptr;      // no buffer that Direct3D can see
    const Shared& s = which == 0 ? b.input : which == 1 ? b.output : b.motion;
    if (pitch) *pitch = s.pitch;
    return s.resource.Get();
}

int d3d12_engine_time(void* p, float* mean_ms, uint32_t* frames) {
    if (mean_ms) *mean_ms = 0;
    if (frames) *frames = 0;
    return attempt([&] {
        double sum = 0; uint32_t count = 0;
        if (!bridge_of(p).network->take_times(&sum, &count)) throw std::runtime_error("the queue has no timestamps");
        if (mean_ms && count) *mean_ms = float(sum / count);
        if (frames) *frames = count;
    });
}

const char* d3d12_path(void* p) {
    last_path = p ? static_cast<Bridge*>(p)->network->path_text() : "";
    return last_path.c_str();
}

}   // namespace nrvk
