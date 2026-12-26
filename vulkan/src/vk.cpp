#include "vk.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <atomic>

namespace nrvk {

#define NRVK_DEFINE(name) PFN_##name name = nullptr;
NRVK_GLOBAL(NRVK_DEFINE) NRVK_INSTANCE(NRVK_DEFINE) NRVK_OPTIONAL(NRVK_DEFINE) NRVK_DEVICE(NRVK_DEFINE) NRVK_DEVICE_OPTIONAL(NRVK_DEFINE)
#undef NRVK_DEFINE

namespace {
PFN_vkGetInstanceProcAddr get_proc = nullptr;
std::mutex loader_lock;
std::atomic<uint32_t> messages{0};

// Device entries are taken through the instance: two devices of one process may then share the table (an adapter of each vendor in
// one machine), at the price of the loader's trampoline, a few hundred calls per frame at most.
void load(VkInstance instance) {
    if (!get_proc) {
        HMODULE module = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) throw std::runtime_error("no Vulkan on this machine (vulkan-1.dll is not in System32): the graphics driver has none");
        get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(module, "vkGetInstanceProcAddr"));
        if (!get_proc) throw std::runtime_error("vulkan-1.dll has no vkGetInstanceProcAddr");
    }
#define NRVK_GET(name) name = reinterpret_cast<PFN_##name>(get_proc(instance, #name)); if (!name) throw std::runtime_error("Vulkan loader: no " #name);
#define NRVK_TRY(name) name = reinterpret_cast<PFN_##name>(get_proc(instance, #name));
    if (!instance) { NRVK_GLOBAL(NRVK_GET) return; }
    NRVK_INSTANCE(NRVK_GET) NRVK_OPTIONAL(NRVK_TRY) NRVK_DEVICE(NRVK_GET) NRVK_DEVICE_OPTIONAL(NRVK_TRY)
#undef NRVK_GET
#undef NRVK_TRY
}

bool on(const char* name) { const char* v = std::getenv(name); return v && *v && *v != '0'; }

VKAPI_ATTR VkBool32 VKAPI_CALL report(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                      const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && ++messages <= 40) {
        std::fprintf(stderr, "validation: %s\n", data->pMessage);
        std::fflush(stderr);
    }
    return VK_FALSE;
}

VkInstance make_instance(VkDebugUtilsMessengerEXT* messenger) {
    std::lock_guard<std::mutex> hold(loader_lock);
    load(VK_NULL_HANDLE);
    uint32_t version = 0;
    vkEnumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_3) throw std::runtime_error("the Vulkan loader is older than 1.3: update the graphics driver");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "compact_nr";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    const char* extensions[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    const bool validate = on("NR_VK_VALIDATE");
    // NR_VK_VALIDATE=1: the validation layer with its synchronisation checks; 2: its advice too (which always has something to
    // say: the control that messages arrive here).
    VkValidationFeatureEnableEXT checks[] = {VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT, VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT};
    VkValidationFeaturesEXT features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    features.enabledValidationFeatureCount = validate && std::atoi(std::getenv("NR_VK_VALIDATE")) == 2 ? 2 : 1;
    features.pEnabledValidationFeatures = checks;
    if (validate) {
        info.pNext = &features;
        info.enabledLayerCount = 1; info.ppEnabledLayerNames = layers;
        info.enabledExtensionCount = 1; info.ppEnabledExtensionNames = extensions;
    }
    VkInstance instance = VK_NULL_HANDLE;
    check(vkCreateInstance(&info, nullptr, &instance), validate ? "create the Vulkan instance with the validation layer" : "create the Vulkan instance");
    load(instance);
    if (validate && messenger && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT m{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        m.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        m.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
        m.pfnUserCallback = report;
        vkCreateDebugUtilsMessengerEXT(instance, &m, nullptr, messenger);
    }
    return instance;
}

std::vector<VkPhysicalDevice> devices_of(VkInstance instance) {
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "list Vulkan devices");
    std::vector<VkPhysicalDevice> list(count);
    if (count) vkEnumeratePhysicalDevices(instance, &count, list.data());
    list.resize(count);
    return list;
}

Caps inspect(VkPhysicalDevice physical) {
    Caps c;
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &p11};
    VkPhysicalDeviceSubgroupSizeControlProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, &p12};
    VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vkGetPhysicalDeviceProperties2(physical, &p);     // the version first: older devices do not know the 1.3 structures
    c.api = p.properties.apiVersion;
    if (c.api >= VK_API_VERSION_1_3) { p.pNext = &sg; vkGetPhysicalDeviceProperties2(physical, &p); }
    c.name = p.properties.deviceName;
    c.vendor = p.properties.vendorID;
    c.device = p.properties.deviceID;
    c.driver_version = p.properties.driverVersion;
    c.driver_id = p12.driverID;
    c.driver = std::string(p12.driverName) + " " + p12.driverInfo;
    c.luid_valid = p11.deviceLUIDValid;
    std::memcpy(c.luid, p11.deviceLUID, 8);
    std::memcpy(c.uuid, p11.deviceUUID, 16);
    c.subgroup = p11.subgroupSize;
    c.subgroup_ops = p11.subgroupSupportedOperations;
    c.subgroup_min = sg.minSubgroupSize;
    c.subgroup_max = sg.maxSubgroupSize;
    c.subgroup_stages = sg.requiredSubgroupSizeStages;
    const auto& l = p.properties.limits;
    c.shared_memory = l.maxComputeSharedMemorySize;
    c.max_invocations = l.maxComputeWorkGroupInvocations;
    std::copy(l.maxComputeWorkGroupCount, l.maxComputeWorkGroupCount + 3, c.max_groups);
    c.max_range = l.maxStorageBufferRange;
    c.max_push = l.maxPushConstantsSize;
    c.timestamp_period = l.timestampPeriod;

    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> ext(count);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, ext.data());
    for (const auto& e : ext) c.extensions.push_back(e.extensionName);
    std::sort(c.extensions.begin(), c.extensions.end());

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
        if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) c.vram = std::max<uint64_t>(c.vram, memory.memoryHeaps[i].size);

    if (c.api >= VK_API_VERSION_1_3) {
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
        void** tail = &f11.pNext;
        if (c.has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) { *tail = &cm; tail = &cm.pNext; }
        if (c.has(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME)) { *tail = &f8; tail = &f8.pNext; }
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        if (c.has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) { *tail = &ps; tail = &ps.pNext; }
        if (c.has(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME)) { *tail = &wl; tail = &wl.pNext; }
        vkGetPhysicalDeviceFeatures2(physical, &f);
        c.fp16 = f12.shaderFloat16;
        c.storage16 = f11.storageBuffer16BitAccess;
        c.storage8 = f12.storageBuffer8BitAccess;
        c.int8 = f12.shaderInt8;
        c.int16 = f.features.shaderInt16;
        c.timeline = f12.timelineSemaphore;
        c.memory_model = f12.vulkanMemoryModel;
        c.subgroup_control = f13.subgroupSizeControl;
        c.full_subgroups = f13.computeFullSubgroups;
        c.maintenance4 = f13.maintenance4;
        c.matrix = cm.cooperativeMatrix;
        c.float8 = f8.shaderFloat8;
        c.float8_matrix = f8.shaderFloat8CooperativeMatrix;
        c.statistics = ps.pipelineExecutableInfo;
        c.workgroup_layout = wl.workgroupMemoryExplicitLayout && wl.workgroupMemoryExplicitLayout16BitAccess;
    }
    if (c.matrix && vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physical, &count, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> rows(count, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physical, &count, rows.data());
        for (const auto& r : rows)
            if (r.scope == VK_SCOPE_SUBGROUP_KHR) c.shapes.push_back({r.MSize, r.NSize, r.KSize, r.AType, r.BType, r.CType, r.ResultType});
    }
    c.external_memory = c.has(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    c.external_semaphore = c.has(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
    return c;
}

const char* component(VkComponentTypeKHR t) {
    switch (int(t)) {
        case 0: return "f16"; case 1: return "f32"; case 2: return "f64"; case 3: return "s8"; case 4: return "s16"; case 5: return "s32"; case 6: return "s64";
        case 7: return "u8"; case 8: return "u16"; case 9: return "u32"; case 10: return "u64"; case 1000141000: return "bf16";
        case 1000491002: return "fp8_e4m3"; case 1000491003: return "fp8_e5m2"; default: return "?";
    }
}
}   // namespace

uint32_t validation_messages() { return messages; }

void check(VkResult result, const char* what) {
    if (result >= 0) return;
    const char* name = "";
    switch (result) {
        case VK_ERROR_OUT_OF_HOST_MEMORY: name = " (out of host memory)"; break;
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: name = " (out of device memory)"; break;
        case VK_ERROR_DEVICE_LOST: name = " (device lost)"; break;
        case VK_ERROR_LAYER_NOT_PRESENT: name = " (layer not present)"; break;
        case VK_ERROR_EXTENSION_NOT_PRESENT: name = " (extension not present)"; break;
        case VK_ERROR_FEATURE_NOT_PRESENT: name = " (feature not present)"; break;
        case VK_ERROR_INCOMPATIBLE_DRIVER: name = " (no driver)"; break;
        default: break;
    }
    throw std::runtime_error(std::string("Vulkan: ") + what + ": error " + std::to_string(int(result)) + name);
}

bool Caps::has(const char* extension) const { return std::binary_search(extensions.begin(), extensions.end(), std::string(extension)); }

std::string describe(const Caps& c) {
    char line[512];
    std::string out;
    auto add = [&](const char* format, auto... a) { std::snprintf(line, sizeof(line), format, a...); out += line; out += '\n'; };
    add("device: %s (vendor 0x%04x, device 0x%04x)", c.name.c_str(), c.vendor, c.device);
    add("driver: %s (id %u, version 0x%08x), Vulkan %u.%u.%u", c.driver.c_str(), c.driver_id, c.driver_version, VK_API_VERSION_MAJOR(c.api), VK_API_VERSION_MINOR(c.api), VK_API_VERSION_PATCH(c.api));
    add("memory: %llu MiB on the device, storage range %llu MiB, shared memory %u bytes", (unsigned long long)(c.vram >> 20), (unsigned long long)(c.max_range >> 20), c.shared_memory);
    add("workgroups: %u invocations, %u x %u x %u groups, push constants %u bytes", c.max_invocations, c.max_groups[0], c.max_groups[1], c.max_groups[2], c.max_push);
    add("subgroups: %u by default, %u to %u, size control %d (stages 0x%x), full subgroups %d, operations 0x%x", c.subgroup, c.subgroup_min, c.subgroup_max, c.subgroup_control, c.subgroup_stages, c.full_subgroups, c.subgroup_ops);
    add("types: fp16 %d, storage16 %d, int8 %d, storage8 %d, int16 %d, float8 %d, float8 matrices %d, memory model %d, workgroup layout %d", c.fp16, c.storage16, c.int8, c.storage8, c.int16, c.float8, c.float8_matrix, c.memory_model, c.workgroup_layout);
    add("sharing: memory win32 %d, semaphore win32 %d, timeline %d", c.external_memory, c.external_semaphore, c.timeline);
    add("cooperative matrices: %s, %u shapes at subgroup scope", c.matrix ? "yes" : "no", unsigned(c.shapes.size()));
    for (const auto& s : c.shapes) add("  %ux%ux%u  %s x %s + %s -> %s", s.m, s.n, s.k, component(s.a), component(s.b), component(s.c), component(s.result));
    return out;
}

std::vector<Caps> survey(std::string& problem) {
    std::vector<Caps> out;
    try {
        VkInstance instance = make_instance(nullptr);
        try { for (auto physical : devices_of(instance)) out.push_back(inspect(physical)); } catch (const std::exception& e) { problem = e.what(); }
        vkDestroyInstance(instance, nullptr);
        if (out.empty() && problem.empty()) problem = "Vulkan is there but lists no device";
    } catch (const std::exception& e) { problem = e.what(); }
    return out;
}

Device::Device(const uint8_t* luid) {
    try {
        instance = make_instance(&messenger);
        const char* index = std::getenv("NR_VK_DEVICE");
        const auto list = devices_of(instance);
        std::string seen;
        int best = -1;
        for (size_t i = 0; i < list.size(); ++i) {
            VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            vkGetPhysicalDeviceProperties2(list[i], &p);
            seen += (seen.empty() ? "" : ", ") + std::string(p.properties.deviceName);
            if (luid) {
                const Caps c = inspect(list[i]);
                if (c.luid_valid && !std::memcmp(c.luid, luid, 8)) { best = int(i); break; }
            } else if (index && *index) {
                if (std::atoi(index) == int(i)) best = int(i);
            } else if (best < 0 || p.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                best = int(i);
                if (p.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
            }
        }
        if (best < 0) throw std::runtime_error((luid ? "the Direct3D adapter has no Vulkan device (Vulkan lists: " : "no such Vulkan device (Vulkan lists: ") + (seen.empty() ? std::string("none") : seen) + ")");
        physical = list[size_t(best)];
        caps = inspect(physical);
        if (caps.api < VK_API_VERSION_1_3) throw std::runtime_error(caps.name + ": Vulkan 1.3 is needed, the driver has an older one");
        if (!caps.fp16 || !caps.storage16) throw std::runtime_error(caps.name + ": no FP16 arithmetic or storage");
        if (!caps.timeline) throw std::runtime_error(caps.name + ": no timeline semaphores");
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);

        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        // A family without graphics where there is one: the game's own queue keeps running beside it. NR_VK_QUEUE=graphics: the other.
        const char* choice = std::getenv("NR_VK_QUEUE");
        const bool graphics = choice && !std::strcmp(choice, "graphics");
        int with = -1, without = -1;
        for (uint32_t i = 0; i < count; ++i) {
            if (!(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            int& slot = families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT ? with : without;
            if (slot < 0) slot = int(i);
        }
        if (with < 0 && without < 0) throw std::runtime_error(caps.name + ": no compute queue");
        family = uint32_t(without >= 0 && !(graphics && with >= 0) ? without : with);
        compute_only = int(family) == without;
        caps.timestamp_bits = families[family].timestampValidBits;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family; q.queueCount = 1; q.pQueuePriorities = &priority;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f12};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
        // NR_VK_STATS=1: what the driver says of each compiled shader (Network::statistics).
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR ps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        statistics = caps.statistics && on("NR_VK_STATS");
        f11.storageBuffer16BitAccess = VK_TRUE;
        f12.shaderFloat16 = VK_TRUE;
        f12.timelineSemaphore = VK_TRUE;
        f12.storageBuffer8BitAccess = caps.storage8;
        f12.shaderInt8 = caps.int8;
        f12.vulkanMemoryModel = caps.memory_model;
        f13.subgroupSizeControl = caps.subgroup_control;
        f13.computeFullSubgroups = caps.full_subgroups;
        f13.maintenance4 = caps.maintenance4;
        std::vector<const char*> extensions;
        void** tail = &f11.pNext;
        if (caps.external_memory) extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        if (caps.external_semaphore) extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
        if (caps.matrix) { extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME); cm.cooperativeMatrix = VK_TRUE; *tail = &cm; tail = &cm.pNext; }
        if (caps.float8) { extensions.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME); f8.shaderFloat8 = VK_TRUE; f8.shaderFloat8CooperativeMatrix = caps.float8_matrix; *tail = &f8; tail = &f8.pNext; }
        if (statistics) { extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME); ps.pipelineExecutableInfo = VK_TRUE; *tail = &ps; tail = &ps.pNext; }
        if (caps.workgroup_layout) {
            extensions.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
            wl.workgroupMemoryExplicitLayout = wl.workgroupMemoryExplicitLayout16BitAccess = VK_TRUE;
            *tail = &wl; tail = &wl.pNext;
        }
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
        f.features.shaderInt16 = caps.int16;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f};
        info.queueCreateInfoCount = 1; info.pQueueCreateInfos = &q;
        info.enabledExtensionCount = uint32_t(extensions.size()); info.ppEnabledExtensionNames = extensions.data();
        check(vkCreateDevice(physical, &info, nullptr, &device), "create the device");
        vkGetDeviceQueue(device, family, 0, &queue);
    } catch (...) {
        this->~Device();
        throw;
    }
}

Device::~Device() {
    if (device) { vkDestroyDevice(device, nullptr); device = VK_NULL_HANDLE; }
    if (messenger && vkDestroyDebugUtilsMessengerEXT) { vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr); messenger = VK_NULL_HANDLE; }
    if (instance) { vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE; }
}

uint32_t Device::memory_type(uint32_t bits, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags nice) const {
    for (VkMemoryPropertyFlags flags : {wanted | nice, wanted})
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((bits >> i & 1) && (memory.memoryTypes[i].propertyFlags & flags) == flags) return i;
    throw std::runtime_error("Vulkan: no memory type of the kind needed");
}

void Buffer::release() {
    if (!device) return;
    if (mapped) vkUnmapMemory(device->device, memory);
    if (buffer) vkDestroyBuffer(device->device, buffer, nullptr);
    if (memory) vkFreeMemory(device->device, memory, nullptr);
    device = nullptr; buffer = VK_NULL_HANDLE; memory = VK_NULL_HANDLE; mapped = nullptr; size = 0;
}

void Buffer::create(const Device& on_device, VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags nice) {
    release();
    device = &on_device;
    size = bytes;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes; info.usage = usage;
    check(vkCreateBuffer(device->device, &info, nullptr, &buffer), "create a buffer");
    VkMemoryRequirements need{};
    vkGetBufferMemoryRequirements(device->device, buffer, &need);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = need.size;
    allocate.memoryTypeIndex = device->memory_type(need.memoryTypeBits, wanted, nice);
    check(vkAllocateMemory(device->device, &allocate, nullptr, &memory), "allocate memory");
    check(vkBindBufferMemory(device->device, buffer, memory, 0), "bind memory");
    if (wanted & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) check(vkMapMemory(device->device, memory, 0, VK_WHOLE_SIZE, 0, &mapped), "map memory");
}

}   // namespace nrvk
