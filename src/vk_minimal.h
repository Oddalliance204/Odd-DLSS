#pragma once
// Minimal, self-contained, zero-SDK-dependency Vulkan 1.2 + VK_NVX_binary_import +
// VK_NVX_image_view_handle header for x64 Windows (MIT License).
// Standard Khronos Vulkan ABI types/constants needed for dynamically loading vulkan-1.dll
// and dispatching embedded CUDA CUBINs directly inside a game's VkCommandBuffer.

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define VKAPI_ATTR
#define VKAPI_CALL __stdcall
#define VKAPI_PTR  VKAPI_CALL
#else
#define VKAPI_ATTR
#define VKAPI_CALL
#define VKAPI_PTR
#endif

#ifndef VK_DEFINE_HANDLE
#define VK_DEFINE_HANDLE(object) typedef struct object##_T* object;
#endif

#ifndef VK_DEFINE_NON_DISPATCHABLE_HANDLE
#if defined(__LP64__) || defined(_WIN64) || (defined(__x86_64__) && !defined(__ILP32__)) || defined(_M_X64) || defined(__aarch64__)
#define VK_DEFINE_NON_DISPATCHABLE_HANDLE(object) typedef struct object##_T* object;
#else
#define VK_DEFINE_NON_DISPATCHABLE_HANDLE(object) typedef uint64_t object;
#endif
#endif

#ifndef VK_NULL_HANDLE
#define VK_NULL_HANDLE nullptr
#endif

#ifndef VK_TRUE
#define VK_TRUE  1u
#define VK_FALSE 0u
#endif

#ifndef VK_MAKE_API_VERSION
#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29) | (((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))
#endif
#ifndef VK_API_VERSION_1_2
#define VK_API_VERSION_1_2 VK_MAKE_API_VERSION(0, 1, 2, 0)
#endif

#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256
#define VK_UUID_SIZE                     16
#define VK_MAX_EXTENSION_NAME_SIZE       256
#define VK_MAX_MEMORY_TYPES              32
#define VK_MAX_MEMORY_HEAPS              16
#define VK_QUEUE_FAMILY_IGNORED          (~0u)
#define VK_WHOLE_SIZE                    (~0ull)
#define VK_LOD_CLAMP_NONE                1000.0f

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;

// Dispatchable handles
VK_DEFINE_HANDLE(VkInstance)
VK_DEFINE_HANDLE(VkPhysicalDevice)
VK_DEFINE_HANDLE(VkDevice)
VK_DEFINE_HANDLE(VkQueue)
VK_DEFINE_HANDLE(VkCommandBuffer)

// Non-dispatchable handles
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDeviceMemory)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImage)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImageView)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSampler)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCommandPool)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkFence)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkQueryPool)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCuModuleNVX)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCuFunctionNVX)

typedef enum VkResult {
    VK_SUCCESS = 0,
    VK_NOT_READY = 1,
    VK_TIMEOUT = 2,
    VK_INCOMPLETE = 5,
    VK_ERROR_OUT_OF_HOST_MEMORY = -1,
    VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
    VK_ERROR_INITIALIZATION_FAILED = -3,
    VK_ERROR_DEVICE_LOST = -4,
    VK_ERROR_EXTENSION_NOT_PRESENT = -7,
    VK_ERROR_FEATURE_NOT_PRESENT = -8,
    VK_RESULT_MAX_ENUM = 0x7FFFFFFF
} VkResult;

typedef enum VkStructureType {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO = 11,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO = 14,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO = 15,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO = 31,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER = 44,
    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER = 45,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX = 1000029000,
    VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX = 1000029001,
    VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX = 1000029002,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_HANDLE_INFO_NVX = 1000030000,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO = 1000060000,
    VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO = 1000244001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES = 1000257000,
    VK_STRUCTURE_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkStructureType;

typedef enum VkFormat {
    VK_FORMAT_UNDEFINED = 0,
    VK_FORMAT_R8G8B8A8_UNORM = 37,
    VK_FORMAT_R8G8B8A8_SNORM = 38,
    VK_FORMAT_R8G8B8A8_SRGB = 43,
    VK_FORMAT_B8G8R8A8_UNORM = 44,
    VK_FORMAT_B8G8R8A8_SRGB = 50,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32 = 64,
    VK_FORMAT_R16_UNORM = 70,
    VK_FORMAT_R16_SFLOAT = 76,
    VK_FORMAT_R16G16_SFLOAT = 83,
    VK_FORMAT_R16G16B16A16_UNORM = 91,
    VK_FORMAT_R16G16B16A16_SFLOAT = 97,
    VK_FORMAT_R32_SFLOAT = 100,
    VK_FORMAT_R32G32_UINT = 101,
    VK_FORMAT_R32G32_SFLOAT = 103,
    VK_FORMAT_R32G32B32A32_SFLOAT = 109,
    VK_FORMAT_B10G11R11_UFLOAT_PACK32 = 122,
    VK_FORMAT_D16_UNORM = 124,
    VK_FORMAT_X8_D24_UNORM_PACK32 = 125,
    VK_FORMAT_D32_SFLOAT = 126,
    VK_FORMAT_D24_UNORM_S8_UINT = 129,
    VK_FORMAT_D32_SFLOAT_S8_UINT = 130,
    VK_FORMAT_MAX_ENUM = 0x7FFFFFFF
} VkFormat;

typedef enum VkImageType {
    VK_IMAGE_TYPE_1D = 0,
    VK_IMAGE_TYPE_2D = 1,
    VK_IMAGE_TYPE_3D = 2,
    VK_IMAGE_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkImageType;

typedef enum VkImageTiling {
    VK_IMAGE_TILING_OPTIMAL = 0,
    VK_IMAGE_TILING_LINEAR = 1,
    VK_IMAGE_TILING_MAX_ENUM = 0x7FFFFFFF
} VkImageTiling;

typedef enum VkImageLayout {
    VK_IMAGE_LAYOUT_UNDEFINED = 0,
    VK_IMAGE_LAYOUT_GENERAL = 1,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL = 2,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL = 3,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL = 4,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL = 5,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL = 6,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL = 7,
    VK_IMAGE_LAYOUT_MAX_ENUM = 0x7FFFFFFF
} VkImageLayout;

typedef enum VkImageViewType {
    VK_IMAGE_VIEW_TYPE_1D = 0,
    VK_IMAGE_VIEW_TYPE_2D = 1,
    VK_IMAGE_VIEW_TYPE_3D = 2,
    VK_IMAGE_VIEW_TYPE_CUBE = 3,
    VK_IMAGE_VIEW_TYPE_1D_ARRAY = 4,
    VK_IMAGE_VIEW_TYPE_2D_ARRAY = 5,
    VK_IMAGE_VIEW_TYPE_CUBE_ARRAY = 6,
    VK_IMAGE_VIEW_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkImageViewType;

typedef enum VkComponentSwizzle {
    VK_COMPONENT_SWIZZLE_IDENTITY = 0,
    VK_COMPONENT_SWIZZLE_ZERO = 1,
    VK_COMPONENT_SWIZZLE_ONE = 2,
    VK_COMPONENT_SWIZZLE_R = 3,
    VK_COMPONENT_SWIZZLE_G = 4,
    VK_COMPONENT_SWIZZLE_B = 5,
    VK_COMPONENT_SWIZZLE_A = 6,
    VK_COMPONENT_SWIZZLE_MAX_ENUM = 0x7FFFFFFF
} VkComponentSwizzle;

typedef enum VkSharingMode {
    VK_SHARING_MODE_EXCLUSIVE = 0,
    VK_SHARING_MODE_CONCURRENT = 1,
    VK_SHARING_MODE_MAX_ENUM = 0x7FFFFFFF
} VkSharingMode;

typedef enum VkSampleCountFlagBits {
    VK_SAMPLE_COUNT_1_BIT = 0x00000001,
    VK_SAMPLE_COUNT_FLAG_BITS_MAX_ENUM = 0x7FFFFFFF
} VkSampleCountFlagBits;

typedef enum VkFilter {
    VK_FILTER_NEAREST = 0,
    VK_FILTER_LINEAR = 1,
    VK_FILTER_MAX_ENUM = 0x7FFFFFFF
} VkFilter;

typedef enum VkSamplerMipmapMode {
    VK_SAMPLER_MIPMAP_MODE_NEAREST = 0,
    VK_SAMPLER_MIPMAP_MODE_LINEAR = 1,
    VK_SAMPLER_MIPMAP_MODE_MAX_ENUM = 0x7FFFFFFF
} VkSamplerMipmapMode;

typedef enum VkSamplerAddressMode {
    VK_SAMPLER_ADDRESS_MODE_REPEAT = 0,
    VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT = 1,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE = 2,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER = 3,
    VK_SAMPLER_ADDRESS_MODE_MAX_ENUM = 0x7FFFFFFF
} VkSamplerAddressMode;

typedef enum VkCompareOp {
    VK_COMPARE_OP_NEVER = 0,
    VK_COMPARE_OP_MAX_ENUM = 0x7FFFFFFF
} VkCompareOp;

typedef enum VkBorderColor {
    VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK = 0,
    VK_BORDER_COLOR_MAX_ENUM = 0x7FFFFFFF
} VkBorderColor;

typedef enum VkDescriptorType {
    VK_DESCRIPTOR_TYPE_SAMPLER = 0,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1,
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE = 2,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3,
    VK_DESCRIPTOR_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkDescriptorType;

typedef enum VkCommandBufferLevel {
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
    VK_COMMAND_BUFFER_LEVEL_SECONDARY = 1,
    VK_COMMAND_BUFFER_LEVEL_MAX_ENUM = 0x7FFFFFFF
} VkCommandBufferLevel;

typedef enum VkQueryType {
    VK_QUERY_TYPE_OCCLUSION = 0,
    VK_QUERY_TYPE_PIPELINE_STATISTICS = 1,
    VK_QUERY_TYPE_TIMESTAMP = 2,
    VK_QUERY_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkQueryType;

typedef enum VkPhysicalDeviceType {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
    VK_PHYSICAL_DEVICE_TYPE_MAX_ENUM = 0x7FFFFFFF
} VkPhysicalDeviceType;

// Bitmask flag constants
enum {
    VK_QUEUE_GRAPHICS_BIT = 0x00000001u,
    VK_QUEUE_COMPUTE_BIT  = 0x00000002u,
    VK_QUEUE_TRANSFER_BIT = 0x00000004u,
};

enum {
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  = 0x00000001u,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  = 0x00000002u,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT   = 0x00000008u,
};

enum {
    VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT = 0x00000002u,
};

enum {
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT        = 0x00000001u,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT        = 0x00000002u,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT      = 0x00000020u,
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT = 0x00020000u,
};

enum {
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT = 0x00000001u,
    VK_IMAGE_USAGE_TRANSFER_DST_BIT = 0x00000002u,
    VK_IMAGE_USAGE_SAMPLED_BIT      = 0x00000004u,
    VK_IMAGE_USAGE_STORAGE_BIT      = 0x00000008u,
};

enum {
    VK_IMAGE_ASPECT_COLOR_BIT   = 0x00000001u,
    VK_IMAGE_ASPECT_DEPTH_BIT   = 0x00000002u,
    VK_IMAGE_ASPECT_STENCIL_BIT = 0x00000004u,
};

enum {
    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT    = 0x00000001u,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u,
    VK_PIPELINE_STAGE_TRANSFER_BIT       = 0x00001000u,
    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT = 0x00002000u,
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT   = 0x00010000u,
};

enum {
    VK_ACCESS_SHADER_READ_BIT    = 0x00000020u,
    VK_ACCESS_SHADER_WRITE_BIT   = 0x00000040u,
    VK_ACCESS_TRANSFER_READ_BIT  = 0x00000800u,
    VK_ACCESS_TRANSFER_WRITE_BIT = 0x00001000u,
    VK_ACCESS_MEMORY_READ_BIT    = 0x00008000u,
    VK_ACCESS_MEMORY_WRITE_BIT   = 0x00010000u,
};

enum {
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT     = 0x00000001u,
    VK_QUERY_RESULT_64_BIT                          = 0x00000001u,
    VK_QUERY_RESULT_WAIT_BIT                        = 0x00000002u,
};

typedef VkFlags VkImageAspectFlags;
typedef VkFlags VkImageUsageFlags;
typedef VkFlags VkImageCreateFlags;
typedef VkFlags VkImageViewCreateFlags;
typedef VkFlags VkBufferUsageFlags;
typedef VkFlags VkBufferCreateFlags;
typedef VkFlags VkSamplerCreateFlags;
typedef VkFlags VkMemoryPropertyFlags;
typedef VkFlags VkMemoryHeapFlags;
typedef VkFlags VkMemoryAllocateFlags;
typedef VkFlags VkMemoryMapFlags;
typedef VkFlags VkQueueFlags;
typedef VkFlags VkPipelineStageFlags;
typedef VkFlags VkAccessFlags;
typedef VkFlags VkDependencyFlags;
typedef VkFlags VkCommandPoolCreateFlags;
typedef VkFlags VkCommandBufferUsageFlags;
typedef VkFlags VkCommandBufferResetFlags;
typedef VkFlags VkFenceCreateFlags;
typedef VkFlags VkQueryPoolCreateFlags;
typedef VkFlags VkQueryPipelineStatisticFlags;
typedef VkFlags VkQueryResultFlags;
typedef VkFlags VkInstanceCreateFlags;
typedef VkFlags VkDeviceCreateFlags;
typedef VkFlags VkDeviceQueueCreateFlags;

// Structs
typedef struct VkAllocationCallbacks VkAllocationCallbacks;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkOffset3D {
    int32_t x;
    int32_t y;
    int32_t z;
} VkOffset3D;

typedef struct VkComponentMapping {
    VkComponentSwizzle r;
    VkComponentSwizzle g;
    VkComponentSwizzle b;
    VkComponentSwizzle a;
} VkComponentMapping;

typedef struct VkImageSubresourceRange {
    VkImageAspectFlags aspectMask;
    uint32_t           baseMipLevel;
    uint32_t           levelCount;
    uint32_t           baseArrayLayer;
    uint32_t           layerCount;
} VkImageSubresourceRange;

typedef struct VkImageSubresourceLayers {
    VkImageAspectFlags aspectMask;
    uint32_t           mipLevel;
    uint32_t           baseArrayLayer;
    uint32_t           layerCount;
} VkImageSubresourceLayers;

typedef struct VkExtensionProperties {
    char     extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    uint32_t        applicationVersion;
    const char*     pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkInstanceCreateFlags    flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct VkQueueFamilyProperties {
    VkQueueFlags queueFlags;
    uint32_t     queueCount;
    uint32_t     timestampValidBits;
    VkExtent3D   minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkMemoryPropertyFlags propertyFlags;
    uint32_t              heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize      size;
    VkMemoryHeapFlags flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkPhysicalDeviceLimits {
    uint32_t maxImageDimension1D;
    uint32_t maxImageDimension2D;
    uint32_t maxImageDimension3D;
    uint32_t maxImageDimensionCube;
    uint32_t maxImageArrayLayers;
    uint32_t maxTexelBufferElements;
    uint32_t maxUniformBufferRange;
    uint32_t maxStorageBufferRange;
    uint32_t maxPushConstantsSize;
    uint32_t maxMemoryAllocationCount;
    uint32_t maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity;
    VkDeviceSize sparseAddressSpaceSize;
    uint32_t maxBoundDescriptorSets;
    uint32_t maxPerStageDescriptorSamplers;
    uint32_t maxPerStageDescriptorUniformBuffers;
    uint32_t maxPerStageDescriptorStorageBuffers;
    uint32_t maxPerStageDescriptorSampledImages;
    uint32_t maxPerStageDescriptorStorageImages;
    uint32_t maxPerStageDescriptorInputAttachments;
    uint32_t maxPerStageResources;
    uint32_t maxDescriptorSetSamplers;
    uint32_t maxDescriptorSetUniformBuffers;
    uint32_t maxDescriptorSetUniformBuffersDynamic;
    uint32_t maxDescriptorSetStorageBuffers;
    uint32_t maxDescriptorSetStorageBuffersDynamic;
    uint32_t maxDescriptorSetSampledImages;
    uint32_t maxDescriptorSetStorageImages;
    uint32_t maxDescriptorSetInputAttachments;
    uint32_t maxVertexInputAttributes;
    uint32_t maxVertexInputBindings;
    uint32_t maxVertexInputAttributeOffset;
    uint32_t maxVertexInputBindingStride;
    uint32_t maxVertexOutputComponents;
    uint32_t maxTessellationGenerationLevel;
    uint32_t maxTessellationPatchSize;
    uint32_t maxTessellationControlPerVertexInputComponents;
    uint32_t maxTessellationControlPerVertexOutputComponents;
    uint32_t maxTessellationControlPerPatchOutputComponents;
    uint32_t maxTessellationControlTotalOutputComponents;
    uint32_t maxTessellationEvaluationInputComponents;
    uint32_t maxTessellationEvaluationOutputComponents;
    uint32_t maxGeometryShaderInvocations;
    uint32_t maxGeometryInputComponents;
    uint32_t maxGeometryOutputComponents;
    uint32_t maxGeometryOutputVertices;
    uint32_t maxGeometryTotalOutputComponents;
    uint32_t maxFragmentInputComponents;
    uint32_t maxFragmentOutputAttachments;
    uint32_t maxFragmentDualSrcAttachments;
    uint32_t maxFragmentCombinedOutputResources;
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint32_t subPixelPrecisionBits;
    uint32_t subTexelPrecisionBits;
    uint32_t mipmapPrecisionBits;
    uint32_t maxDrawIndexedIndexValue;
    uint32_t maxDrawIndirectCount;
    float    maxSamplerLodBias;
    float    maxSamplerAnisotropy;
    uint32_t maxViewports;
    uint32_t maxViewportDimensions[2];
    float    viewportBoundsRange[2];
    uint32_t viewportSubPixelBits;
    size_t   minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment;
    VkDeviceSize minUniformBufferOffsetAlignment;
    VkDeviceSize minStorageBufferOffsetAlignment;
    int32_t  minTexelOffset;
    uint32_t maxTexelOffset;
    int32_t  minTexelGatherOffset;
    uint32_t maxTexelGatherOffset;
    float    minInterpolationOffset;
    float    maxInterpolationOffset;
    uint32_t subPixelInterpolationOffsetBits;
    uint32_t maxFramebufferWidth;
    uint32_t maxFramebufferHeight;
    uint32_t maxFramebufferLayers;
    VkFlags  framebufferColorSampleCounts;
    VkFlags  framebufferDepthSampleCounts;
    VkFlags  framebufferStencilSampleCounts;
    VkFlags  framebufferNoAttachmentsSampleCounts;
    uint32_t maxColorAttachments;
    VkFlags  sampledImageColorSampleCounts;
    VkFlags  sampledImageIntegerSampleCounts;
    VkFlags  sampledImageDepthSampleCounts;
    VkFlags  sampledImageStencilSampleCounts;
    VkFlags  storageImageSampleCounts;
    uint32_t maxSampleMaskWords;
    VkBool32 timestampComputeAndGraphics;
    float    timestampPeriod;
    uint32_t maxClipDistances;
    uint32_t maxCullDistances;
    uint32_t maxCombinedClipAndCullDistances;
    uint32_t discreteQueuePriorities;
    float    pointSizeRange[2];
    float    lineWidthRange[2];
    float    pointSizeGranularity;
    float    lineWidthGranularity;
    VkBool32 strictLines;
    VkBool32 standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment;
    VkDeviceSize optimalBufferCopyRowPitchAlignment;
    VkDeviceSize nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct VkPhysicalDeviceProperties {
    uint32_t                         apiVersion;
    uint32_t                         driverVersion;
    uint32_t                         vendorID;
    uint32_t                         deviceID;
    VkPhysicalDeviceType             deviceType;
    char                             deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                          pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits           limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkDeviceQueueCreateFlags flags;
    uint32_t                 queueFamilyIndex;
    uint32_t                 queueCount;
    const float*             pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType                sType;
    const void*                    pNext;
    VkDeviceCreateFlags            flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    VkStructureType sType;
    void*           pNext;
    VkBool32        bufferDeviceAddress;
    VkBool32        bufferDeviceAddressCaptureReplay;
    VkBool32        bufferDeviceAddressMultiDevice;
} VkPhysicalDeviceBufferDeviceAddressFeatures;

typedef struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct VkMemoryAllocateFlagsInfo {
    VkStructureType       sType;
    const void*           pNext;
    VkMemoryAllocateFlags flags;
    uint32_t              deviceMask;
} VkMemoryAllocateFlagsInfo;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType     sType;
    const void*         pNext;
    VkBufferCreateFlags flags;
    VkDeviceSize        size;
    VkBufferUsageFlags  usage;
    VkSharingMode       sharingMode;
    uint32_t            queueFamilyIndexCount;
    const uint32_t*     pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkBufferDeviceAddressInfo {
    VkStructureType sType;
    const void*     pNext;
    VkBuffer        buffer;
} VkBufferDeviceAddressInfo;

typedef struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct VkBufferImageCopy {
    VkDeviceSize             bufferOffset;
    uint32_t                 bufferRowLength;
    uint32_t                 bufferImageHeight;
    VkImageSubresourceLayers imageSubresource;
    VkOffset3D               imageOffset;
    VkExtent3D               imageExtent;
} VkBufferImageCopy;

typedef struct VkImageCreateInfo {
    VkStructureType       sType;
    const void*           pNext;
    VkImageCreateFlags    flags;
    VkImageType           imageType;
    VkFormat              format;
    VkExtent3D            extent;
    uint32_t              mipLevels;
    uint32_t              arrayLayers;
    VkSampleCountFlagBits samples;
    VkImageTiling         tiling;
    VkImageUsageFlags     usage;
    VkSharingMode         sharingMode;
    uint32_t              queueFamilyIndexCount;
    const uint32_t*       pQueueFamilyIndices;
    VkImageLayout         initialLayout;
} VkImageCreateInfo;

typedef struct VkImageViewCreateInfo {
    VkStructureType         sType;
    const void*             pNext;
    VkImageViewCreateFlags  flags;
    VkImage                 image;
    VkImageViewType         viewType;
    VkFormat                format;
    VkComponentMapping      components;
    VkImageSubresourceRange subresourceRange;
} VkImageViewCreateInfo;

typedef struct VkSamplerCreateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkSamplerCreateFlags flags;
    VkFilter             magFilter;
    VkFilter             minFilter;
    VkSamplerMipmapMode  mipmapMode;
    VkSamplerAddressMode addressModeU;
    VkSamplerAddressMode addressModeV;
    VkSamplerAddressMode addressModeW;
    float                mipLodBias;
    VkBool32             anisotropyEnable;
    float                maxAnisotropy;
    VkBool32             compareEnable;
    VkCompareOp          compareOp;
    float                minLod;
    float                maxLod;
    VkBorderColor        borderColor;
    VkBool32             unnormalizedCoordinates;
} VkSamplerCreateInfo;

typedef struct VkMemoryBarrier {
    VkStructureType sType;
    const void*     pNext;
    VkAccessFlags   srcAccessMask;
    VkAccessFlags   dstAccessMask;
} VkMemoryBarrier;

typedef struct VkBufferMemoryBarrier {
    VkStructureType sType;
    const void*     pNext;
    VkAccessFlags   srcAccessMask;
    VkAccessFlags   dstAccessMask;
    uint32_t        srcQueueFamilyIndex;
    uint32_t        dstQueueFamilyIndex;
    VkBuffer        buffer;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkBufferMemoryBarrier;

typedef struct VkImageMemoryBarrier {
    VkStructureType         sType;
    const void*             pNext;
    VkAccessFlags           srcAccessMask;
    VkAccessFlags           dstAccessMask;
    VkImageLayout           oldLayout;
    VkImageLayout           newLayout;
    uint32_t                srcQueueFamilyIndex;
    uint32_t                dstQueueFamilyIndex;
    VkImage                 image;
    VkImageSubresourceRange subresourceRange;
} VkImageMemoryBarrier;

typedef struct VkCommandPoolCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkCommandPoolCreateFlags flags;
    uint32_t                 queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct VkCommandBufferAllocateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkCommandPool        commandPool;
    VkCommandBufferLevel level;
    uint32_t             commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct VkCommandBufferBeginInfo {
    VkStructureType           sType;
    const void*               pNext;
    VkCommandBufferUsageFlags flags;
    const void*               pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct VkSubmitInfo {
    VkStructureType             sType;
    const void*                 pNext;
    uint32_t                    waitSemaphoreCount;
    const void*                 pWaitSemaphores;
    const VkPipelineStageFlags* pWaitDstStageMask;
    uint32_t                    commandBufferCount;
    const VkCommandBuffer*      pCommandBuffers;
    uint32_t                    signalSemaphoreCount;
    const void*                 pSignalSemaphores;
} VkSubmitInfo;

typedef struct VkFenceCreateInfo {
    VkStructureType    sType;
    const void*        pNext;
    VkFenceCreateFlags flags;
} VkFenceCreateInfo;

typedef struct VkQueryPoolCreateInfo {
    VkStructureType               sType;
    const void*                   pNext;
    VkQueryPoolCreateFlags        flags;
    VkQueryType                   queryType;
    uint32_t                      queryCount;
    VkQueryPipelineStatisticFlags pipelineStatistics;
} VkQueryPoolCreateInfo;

// VK_NVX_binary_import
typedef struct VkCuModuleCreateInfoNVX {
    VkStructureType sType;
    const void*     pNext;
    size_t          dataSize;
    const void*     pData;
} VkCuModuleCreateInfoNVX;

typedef struct VkCuFunctionCreateInfoNVX {
    VkStructureType sType;
    const void*     pNext;
    VkCuModuleNVX   module;
    const char*     pName;
} VkCuFunctionCreateInfoNVX;

typedef struct VkCuLaunchInfoNVX {
    VkStructureType     sType;
    const void*         pNext;
    VkCuFunctionNVX     function;
    uint32_t            gridDimX;
    uint32_t            gridDimY;
    uint32_t            gridDimZ;
    uint32_t            blockDimX;
    uint32_t            blockDimY;
    uint32_t            blockDimZ;
    uint32_t            sharedMemBytes;
    size_t              paramCount;
    const void* const*  pParams;
    size_t              extraCount;
    const void* const*  pExtras;
} VkCuLaunchInfoNVX;

// VK_NVX_image_view_handle
typedef struct VkImageViewHandleInfoNVX {
    VkStructureType  sType;
    const void*      pNext;
    VkImageView      imageView;
    VkDescriptorType descriptorType;
    VkSampler        sampler;
} VkImageViewHandleInfoNVX;

// Function pointer typedefs
typedef void (VKAPI_PTR* PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (VKAPI_PTR* PFN_vkGetInstanceProcAddr)(VkInstance instance, const char* pName);
typedef PFN_vkVoidFunction (VKAPI_PTR* PFN_vkGetDeviceProcAddr)(VkDevice device, const char* pName);

typedef VkResult (VKAPI_PTR* PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*);
typedef void     (VKAPI_PTR* PFN_vkDestroyInstance)(VkInstance, const VkAllocationCallbacks*);
typedef VkResult (VKAPI_PTR* PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef void     (VKAPI_PTR* PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef VkResult (VKAPI_PTR* PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
typedef void     (VKAPI_PTR* PFN_vkDestroyDevice)(VkDevice, const VkAllocationCallbacks*);
typedef void     (VKAPI_PTR* PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
typedef VkResult (VKAPI_PTR* PFN_vkDeviceWaitIdle)(VkDevice);

typedef VkResult (VKAPI_PTR* PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
typedef void     (VKAPI_PTR* PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const VkAllocationCallbacks*);
typedef void     (VKAPI_PTR* PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
typedef VkResult (VKAPI_PTR* PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkDeviceAddress (VKAPI_PTR* PFN_vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*);

typedef VkResult (VKAPI_PTR* PFN_vkCreateImage)(VkDevice, const VkImageCreateInfo*, const VkAllocationCallbacks*, VkImage*);
typedef void     (VKAPI_PTR* PFN_vkDestroyImage)(VkDevice, VkImage, const VkAllocationCallbacks*);
typedef void     (VKAPI_PTR* PFN_vkGetImageMemoryRequirements)(VkDevice, VkImage, VkMemoryRequirements*);
typedef VkResult (VKAPI_PTR* PFN_vkBindImageMemory)(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR* PFN_vkCreateImageView)(VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView*);
typedef void     (VKAPI_PTR* PFN_vkDestroyImageView)(VkDevice, VkImageView, const VkAllocationCallbacks*);

typedef VkResult (VKAPI_PTR* PFN_vkCreateSampler)(VkDevice, const VkSamplerCreateInfo*, const VkAllocationCallbacks*, VkSampler*);
typedef void     (VKAPI_PTR* PFN_vkDestroySampler)(VkDevice, VkSampler, const VkAllocationCallbacks*);

typedef VkResult (VKAPI_PTR* PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
typedef void     (VKAPI_PTR* PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
typedef VkResult (VKAPI_PTR* PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void**);
typedef void     (VKAPI_PTR* PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);

typedef VkResult (VKAPI_PTR* PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*);
typedef void     (VKAPI_PTR* PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const VkAllocationCallbacks*);
typedef VkResult (VKAPI_PTR* PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
typedef void     (VKAPI_PTR* PFN_vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
typedef VkResult (VKAPI_PTR* PFN_vkResetCommandBuffer)(VkCommandBuffer, VkCommandBufferResetFlags);
typedef VkResult (VKAPI_PTR* PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
typedef VkResult (VKAPI_PTR* PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef VkResult (VKAPI_PTR* PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
typedef VkResult (VKAPI_PTR* PFN_vkQueueWaitIdle)(VkQueue);
typedef VkResult (VKAPI_PTR* PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*, VkFence*);
typedef void     (VKAPI_PTR* PFN_vkDestroyFence)(VkDevice, VkFence, const VkAllocationCallbacks*);
typedef VkResult (VKAPI_PTR* PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
typedef VkResult (VKAPI_PTR* PFN_vkResetFences)(VkDevice, uint32_t, const VkFence*);

typedef VkResult (VKAPI_PTR* PFN_vkCreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const VkAllocationCallbacks*, VkQueryPool*);
typedef void     (VKAPI_PTR* PFN_vkDestroyQueryPool)(VkDevice, VkQueryPool, const VkAllocationCallbacks*);
typedef VkResult (VKAPI_PTR* PFN_vkGetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkQueryResultFlags);
typedef void     (VKAPI_PTR* PFN_vkCmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
typedef void     (VKAPI_PTR* PFN_vkCmdWriteTimestamp)(VkCommandBuffer, VkPipelineStageFlags, VkQueryPool, uint32_t);

typedef void     (VKAPI_PTR* PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
typedef void     (VKAPI_PTR* PFN_vkCmdCopyBufferToImage)(VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*);
typedef void     (VKAPI_PTR* PFN_vkCmdCopyImageToBuffer)(VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t, const VkBufferImageCopy*);
typedef void     (VKAPI_PTR* PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                                                       uint32_t, const VkMemoryBarrier*,
                                                       uint32_t, const VkBufferMemoryBarrier*,
                                                       uint32_t, const VkImageMemoryBarrier*);

typedef VkResult (VKAPI_PTR* PFN_vkCreateCuModuleNVX)(VkDevice, const VkCuModuleCreateInfoNVX*, const VkAllocationCallbacks*, VkCuModuleNVX*);
typedef VkResult (VKAPI_PTR* PFN_vkCreateCuFunctionNVX)(VkDevice, const VkCuFunctionCreateInfoNVX*, const VkAllocationCallbacks*, VkCuFunctionNVX*);
typedef void     (VKAPI_PTR* PFN_vkDestroyCuModuleNVX)(VkDevice, VkCuModuleNVX, const VkAllocationCallbacks*);
typedef void     (VKAPI_PTR* PFN_vkDestroyCuFunctionNVX)(VkDevice, VkCuFunctionNVX, const VkAllocationCallbacks*);
typedef void     (VKAPI_PTR* PFN_vkCmdCuLaunchKernelNVX)(VkCommandBuffer, const VkCuLaunchInfoNVX*);
typedef uint32_t (VKAPI_PTR* PFN_vkGetImageViewHandleNVX)(VkDevice, const VkImageViewHandleInfoNVX*);

// Minimal NGX Vulkan resource structs (matches NVIDIA NGX ABI)
#ifndef NVSDK_NGX_DEFS_VK_H
#define NVSDK_NGX_DEFS_VK_H
typedef enum NVSDK_NGX_Resource_VK_Type {
    NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0,
    NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER    = 1
} NVSDK_NGX_Resource_VK_Type;

typedef struct NVSDK_NGX_ImageViewInfo_VK {
    VkImageView             ImageView;
    VkImage                 Image;
    VkImageSubresourceRange SubresourceRange;
    VkFormat                Format;
    unsigned int            Width;
    unsigned int            Height;
} NVSDK_NGX_ImageViewInfo_VK;

typedef struct NVSDK_NGX_BufferInfo_VK {
    VkBuffer     Buffer;
    unsigned int SizeInBytes;
} NVSDK_NGX_BufferInfo_VK;

typedef struct NVSDK_NGX_Resource_VK {
    union {
        NVSDK_NGX_ImageViewInfo_VK ImageViewInfo;
        NVSDK_NGX_BufferInfo_VK    BufferInfo;
    } Resource;
    NVSDK_NGX_Resource_VK_Type Type;
    bool                       ReadWrite;
} NVSDK_NGX_Resource_VK;
#endif

// =============================================================================
// Lightweight Vulkan Device Function Table (loaded via InGIPA/InGDPA or vulkan-1.dll)
// =============================================================================
namespace odd_vk {

struct VkFuncs {
    PFN_vkGetInstanceProcAddr             GetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr               GetDeviceProcAddr   = nullptr;
    PFN_vkGetPhysicalDeviceProperties     GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;

    PFN_vkCreateBuffer                    CreateBuffer = nullptr;
    PFN_vkDestroyBuffer                   DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements     GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory                BindBufferMemory = nullptr;
    PFN_vkGetBufferDeviceAddress          GetBufferDeviceAddress = nullptr;

    PFN_vkCreateImage                     CreateImage = nullptr;
    PFN_vkDestroyImage                    DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements      GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory                 BindImageMemory = nullptr;
    PFN_vkCreateImageView                 CreateImageView = nullptr;
    PFN_vkDestroyImageView                DestroyImageView = nullptr;

    PFN_vkCreateSampler                   CreateSampler = nullptr;
    PFN_vkDestroySampler                  DestroySampler = nullptr;

    PFN_vkAllocateMemory                  AllocateMemory = nullptr;
    PFN_vkFreeMemory                      FreeMemory = nullptr;
    PFN_vkMapMemory                       MapMemory = nullptr;
    PFN_vkUnmapMemory                     UnmapMemory = nullptr;

    PFN_vkCmdCopyBuffer                   CmdCopyBuffer = nullptr;
    PFN_vkCmdPipelineBarrier              CmdPipelineBarrier = nullptr;
    PFN_vkCmdWriteTimestamp               CmdWriteTimestamp = nullptr;

    PFN_vkCreateCuModuleNVX               CreateCuModuleNVX = nullptr;
    PFN_vkCreateCuFunctionNVX             CreateCuFunctionNVX = nullptr;
    PFN_vkDestroyCuModuleNVX              DestroyCuModuleNVX = nullptr;
    PFN_vkDestroyCuFunctionNVX            DestroyCuFunctionNVX = nullptr;
    PFN_vkCmdCuLaunchKernelNVX            CmdCuLaunchKernelNVX = nullptr;
    PFN_vkGetImageViewHandleNVX           GetImageViewHandleNVX = nullptr;

    bool load(VkInstance inst, VkDevice dev, PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa) {
        if (!gipa) {
            HMODULE vk = GetModuleHandleW(L"vulkan-1.dll");
            if (!vk) vk = LoadLibraryW(L"vulkan-1.dll");
            if (vk) gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vk, "vkGetInstanceProcAddr"));
        }
        if (!gipa || !inst || !dev) return false;
        if (!gdpa) gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(inst, "vkGetDeviceProcAddr"));
        if (!gdpa) return false;

        GetInstanceProcAddr = gipa;
        GetDeviceProcAddr   = gdpa;

        auto li = [&](const char* nm) -> PFN_vkVoidFunction { return gipa(inst, nm); };
        auto ld = [&](const char* nm) -> PFN_vkVoidFunction {
            PFN_vkVoidFunction p = gdpa(dev, nm);
            return p ? p : gipa(inst, nm);
        };

        GetPhysicalDeviceProperties        = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(li("vkGetPhysicalDeviceProperties"));
        GetPhysicalDeviceMemoryProperties  = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(li("vkGetPhysicalDeviceMemoryProperties"));
        EnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(li("vkEnumerateDeviceExtensionProperties"));

        CreateBuffer                = reinterpret_cast<PFN_vkCreateBuffer>(ld("vkCreateBuffer"));
        DestroyBuffer               = reinterpret_cast<PFN_vkDestroyBuffer>(ld("vkDestroyBuffer"));
        GetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(ld("vkGetBufferMemoryRequirements"));
        BindBufferMemory            = reinterpret_cast<PFN_vkBindBufferMemory>(ld("vkBindBufferMemory"));
        GetBufferDeviceAddress      = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(ld("vkGetBufferDeviceAddress"));
        if (!GetBufferDeviceAddress) GetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(ld("vkGetBufferDeviceAddressKHR"));
        if (!GetBufferDeviceAddress) GetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(ld("vkGetBufferDeviceAddressEXT"));

        CreateImage                 = reinterpret_cast<PFN_vkCreateImage>(ld("vkCreateImage"));
        DestroyImage                = reinterpret_cast<PFN_vkDestroyImage>(ld("vkDestroyImage"));
        GetImageMemoryRequirements  = reinterpret_cast<PFN_vkGetImageMemoryRequirements>(ld("vkGetImageMemoryRequirements"));
        BindImageMemory             = reinterpret_cast<PFN_vkBindImageMemory>(ld("vkBindImageMemory"));
        CreateImageView             = reinterpret_cast<PFN_vkCreateImageView>(ld("vkCreateImageView"));
        DestroyImageView            = reinterpret_cast<PFN_vkDestroyImageView>(ld("vkDestroyImageView"));

        CreateSampler               = reinterpret_cast<PFN_vkCreateSampler>(ld("vkCreateSampler"));
        DestroySampler              = reinterpret_cast<PFN_vkDestroySampler>(ld("vkDestroySampler"));

        AllocateMemory              = reinterpret_cast<PFN_vkAllocateMemory>(ld("vkAllocateMemory"));
        FreeMemory                  = reinterpret_cast<PFN_vkFreeMemory>(ld("vkFreeMemory"));
        MapMemory                   = reinterpret_cast<PFN_vkMapMemory>(ld("vkMapMemory"));
        UnmapMemory                 = reinterpret_cast<PFN_vkUnmapMemory>(ld("vkUnmapMemory"));

        CmdCopyBuffer               = reinterpret_cast<PFN_vkCmdCopyBuffer>(ld("vkCmdCopyBuffer"));
        CmdPipelineBarrier          = reinterpret_cast<PFN_vkCmdPipelineBarrier>(ld("vkCmdPipelineBarrier"));
        CmdWriteTimestamp           = reinterpret_cast<PFN_vkCmdWriteTimestamp>(ld("vkCmdWriteTimestamp"));

        CreateCuModuleNVX           = reinterpret_cast<PFN_vkCreateCuModuleNVX>(ld("vkCreateCuModuleNVX"));
        CreateCuFunctionNVX         = reinterpret_cast<PFN_vkCreateCuFunctionNVX>(ld("vkCreateCuFunctionNVX"));
        DestroyCuModuleNVX          = reinterpret_cast<PFN_vkDestroyCuModuleNVX>(ld("vkDestroyCuModuleNVX"));
        DestroyCuFunctionNVX        = reinterpret_cast<PFN_vkDestroyCuFunctionNVX>(ld("vkDestroyCuFunctionNVX"));
        CmdCuLaunchKernelNVX        = reinterpret_cast<PFN_vkCmdCuLaunchKernelNVX>(ld("vkCmdCuLaunchKernelNVX"));
        GetImageViewHandleNVX       = reinterpret_cast<PFN_vkGetImageViewHandleNVX>(ld("vkGetImageViewHandleNVX"));

        return GetPhysicalDeviceMemoryProperties && CreateBuffer && DestroyBuffer &&
               GetBufferMemoryRequirements && BindBufferMemory && GetBufferDeviceAddress &&
               CreateImage && DestroyImage && GetImageMemoryRequirements && BindImageMemory &&
               CreateImageView && DestroyImageView && CreateSampler && DestroySampler &&
               AllocateMemory && FreeMemory && MapMemory && UnmapMemory &&
               CmdCopyBuffer && CmdPipelineBarrier &&
               CreateCuModuleNVX && CreateCuFunctionNVX && DestroyCuModuleNVX &&
               DestroyCuFunctionNVX && CmdCuLaunchKernelNVX && GetImageViewHandleNVX;
    }
};

inline uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return ~0u;
}

inline bool is_srgb_vk(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB;
}

inline bool to_vk_uav_kind(VkFormat fmt, int& kind, bool& fmt_is_srgb) {
    fmt_is_srgb = is_srgb_vk(fmt);
    switch (fmt) {
        case VK_FORMAT_R16G16B16A16_SFLOAT:      kind = 0; return true;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:  kind = 1; return true;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: kind = 2; return true;
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:            kind = 3; return true;
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:            kind = 4; return true;
        case VK_FORMAT_R32G32B32A32_SFLOAT:      kind = 5; return true;
        case VK_FORMAT_R16G16B16A16_UNORM:       kind = 6; return true;
        default:                                 return false;
    }
}

} // namespace odd_vk
