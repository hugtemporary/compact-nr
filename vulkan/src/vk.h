// The Vulkan loader, bound at run time: the DLL has no import of vulkan-1.dll, so it loads on a machine without a Vulkan
// driver and the backend then says so. Only the entries this backend calls.
#pragma once
#define VK_NO_PROTOTYPES
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nrvk {

#define NRVK_GLOBAL(X) X(vkCreateInstance) X(vkEnumerateInstanceVersion) X(vkEnumerateInstanceLayerProperties) X(vkEnumerateInstanceExtensionProperties)
#define NRVK_INSTANCE(X) X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties) \
    X(vkGetPhysicalDeviceExternalBufferProperties) X(vkGetPhysicalDeviceExternalSemaphoreProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define NRVK_OPTIONAL(X) X(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) X(vkCreateDebugUtilsMessengerEXT) X(vkDestroyDebugUtilsMessengerEXT)
#define NRVK_DEVICE(X) X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkUnmapMemory) X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) \
    X(vkDestroyPipeline) X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) \
    X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkResetCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) \
    X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCmdCopyImageToBuffer) X(vkCmdCopyBufferToImage) X(vkCmdFillBuffer) X(vkCmdUpdateBuffer) X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) X(vkGetQueryPoolResults) X(vkQueueSubmit) X(vkQueueWaitIdle) X(vkCreateSemaphore) X(vkDestroySemaphore) \
    X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue)
#define NRVK_DEVICE_OPTIONAL(X) X(vkImportSemaphoreWin32HandleKHR) X(vkGetMemoryWin32HandlePropertiesKHR) X(vkGetMemoryWin32HandleKHR) \
    X(vkGetPipelineExecutablePropertiesKHR) X(vkGetPipelineExecutableStatisticsKHR)

#define NRVK_DECLARE(name) extern PFN_##name name;
NRVK_GLOBAL(NRVK_DECLARE) NRVK_INSTANCE(NRVK_DECLARE) NRVK_OPTIONAL(NRVK_DECLARE) NRVK_DEVICE(NRVK_DECLARE) NRVK_DEVICE_OPTIONAL(NRVK_DECLARE)
#undef NRVK_DECLARE

void check(VkResult result, const char* what);   // throws std::runtime_error with the code's name

struct MatrixShape {   // one row of vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR at subgroup scope
    uint32_t m, n, k;
    VkComponentTypeKHR a, b, c, result;
};

struct Caps {
    std::string name, driver;
    uint32_t vendor = 0, device = 0, api = 0, driver_version = 0, driver_id = 0;
    bool luid_valid = false;
    uint8_t luid[8]{}, uuid[16]{};
    uint32_t subgroup = 0, subgroup_min = 0, subgroup_max = 0, subgroup_stages = 0, subgroup_ops = 0;
    bool subgroup_control = false, full_subgroups = false, maintenance4 = false;
    bool fp16 = false, storage16 = false, storage8 = false, int8 = false, int16 = false, timeline = false, memory_model = false, workgroup_layout = false;
    bool matrix = false, float8 = false, float8_matrix = false, statistics = false;
    bool external_memory = false, external_semaphore = false;
    uint32_t shared_memory = 0, max_invocations = 0, max_groups[3]{}, max_push = 0, timestamp_bits = 0;
    uint64_t max_range = 0, vram = 0;
    double timestamp_period = 0;
    std::vector<MatrixShape> shapes;
    std::vector<std::string> extensions;
    bool has(const char* extension) const;
};

// One physical device with one compute queue. Shared by the engines on it.
struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    bool compute_only = false, statistics = false;
    VkPhysicalDeviceMemoryProperties memory{};
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    Caps caps;

    // luid: 8 bytes of the adapter's, or null for the first discrete device (or the one NR_VK_DEVICE names by index).
    explicit Device(const uint8_t* luid);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags nice = 0) const;
};

// Every device of the machine, for a tester's report: never throws, says in `problem` why there is none.
std::vector<Caps> survey(std::string& problem);
std::string describe(const Caps& caps);          // as text, one fact a line
uint32_t validation_messages();                  // counted since the process started (NR_VK_VALIDATE=1)

struct Buffer {
    const Device* device = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { release(); }
    void release();
    void create(const Device& on, VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags nice = 0);
};

}   // namespace nrvk
