// The NGX feature-DLL ("snippet") interface as this project implements it.
//
// Written from the interface's public description, not copied from a header: NVIDIA's DLSS SDK
// (github.com/NVIDIA/DLSS, include/nvsdk_ngx.h, the NGX_SNIPPET_BUILD declarations; nvsdk_ngx_defs.h;
// nvsdk_ngx_params.h), and from what hosts on this machine do (ANALYSIS.md, part 1). Names that are
// part of the binary interface are kept; the declarations are ours.
#pragma once
#include <stdint.h>
#include <stddef.h>

struct ID3D11Resource;
struct ID3D12Resource;
struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct IDXGIAdapter;

typedef uint32_t NgxResult;

enum : uint32_t {
    NGX_OK = 0x1,
    NGX_FAIL = 0xBAD00000u,
    NGX_FAIL_FEATURE_NOT_SUPPORTED = NGX_FAIL | 1,
    NGX_FAIL_PLATFORM_ERROR = NGX_FAIL | 2,
    NGX_FAIL_FEATURE_ALREADY_EXISTS = NGX_FAIL | 3,
    NGX_FAIL_FEATURE_NOT_FOUND = NGX_FAIL | 4,
    NGX_FAIL_INVALID_PARAMETER = NGX_FAIL | 5,
    NGX_FAIL_SCRATCH_TOO_SMALL = NGX_FAIL | 6,
    NGX_FAIL_NOT_INITIALIZED = NGX_FAIL | 7,
    NGX_FAIL_UNSUPPORTED_INPUT_FORMAT = NGX_FAIL | 8,
    NGX_FAIL_RW_FLAG_MISSING = NGX_FAIL | 9,
    NGX_FAIL_MISSING_INPUT = NGX_FAIL | 10,
    NGX_FAIL_UNABLE_TO_INIT_FEATURE = NGX_FAIL | 11,
    NGX_FAIL_OUT_OF_DATE = NGX_FAIL | 12,
    NGX_FAIL_OUT_OF_GPU_MEMORY = NGX_FAIL | 13,
    NGX_FAIL_UNSUPPORTED_FORMAT = NGX_FAIL | 14,
    NGX_FAIL_UNSUPPORTED_PARAMETER = NGX_FAIL | 16,
    NGX_FAIL_NOT_IMPLEMENTED = NGX_FAIL | 18,
};

inline bool ngx_ok(NgxResult r) { return (r & 0xFFF00000u) != NGX_FAIL; }

// Feature 18 (the SDK names it NVSDK_NGX_Feature_Reserved18) is neural rendering: the hosts create it
// with this number (LarpMoreBetter nr.rs, the UE5 plugin's DLSS5NRNGXABI.h).
enum { NGX_FEATURE_NEURAL_RENDERING = 18 };
// 0x15 is what hosts pass at init (NVSDK_NGX_Version_API); 0x13 is what the feature DLLs on this machine
// declare for themselves (the NGXApiVersion string of their version resource).
enum { NGX_API_VERSION = 0x15, NGX_SNIPPET_API_VERSION = 0x13 };

// The parameter map: a C++ object of the caller's, virtual table first. The order of declaration
// below is the public one; MSVC lays the overloads of one name out in reverse, which gives the table
// the hosts probe for (set: pointer 0, D3D12 1, D3D11 2, int 3, unsigned 4, double 5, float 6,
// u64 7; get: the same from 8; Reset 16). This DLL is built with MSVC, so declaring it is enough.
struct NVSDK_NGX_Parameter {
    virtual void Set(const char* name, unsigned long long value) = 0;
    virtual void Set(const char* name, float value) = 0;
    virtual void Set(const char* name, double value) = 0;
    virtual void Set(const char* name, unsigned int value) = 0;
    virtual void Set(const char* name, int value) = 0;
    virtual void Set(const char* name, ID3D11Resource* value) = 0;
    virtual void Set(const char* name, ID3D12Resource* value) = 0;
    virtual void Set(const char* name, void* value) = 0;

    virtual NgxResult Get(const char* name, unsigned long long* value) const = 0;
    virtual NgxResult Get(const char* name, float* value) const = 0;
    virtual NgxResult Get(const char* name, double* value) const = 0;
    virtual NgxResult Get(const char* name, unsigned int* value) const = 0;
    virtual NgxResult Get(const char* name, int* value) const = 0;
    virtual NgxResult Get(const char* name, ID3D11Resource** value) const = 0;
    virtual NgxResult Get(const char* name, ID3D12Resource** value) const = 0;
    virtual NgxResult Get(const char* name, void** value) const = 0;

    virtual void Reset() = 0;
};

// Opaque to the caller; the first member is the identifier older headers show.
struct NVSDK_NGX_Handle {
    unsigned int Id;
};

struct NgxCudaDevice {
    void* cudaContext;
    void* cudaStream;
};

// NVSDK_NGX_FeatureRequirement.
struct NgxFeatureRequirement {
    uint32_t FeatureSupported;   // 0 supported; bits: 1 check not present, 2 driver, 4 adapter, 8 OS, 16 not implemented
    uint32_t MinHWArchitecture;  // NV_GPU_ARCHITECTURE_ID
    char MinOSVersion[255];
};

typedef void (__cdecl* NgxProgressCallback)(float progress, bool& cancel);

// Parameter names (the model's own; ANALYSIS.md part 1 lists who sets what).
#define NR_P_WIDTH "DLSSNR.Width"
#define NR_P_HEIGHT "DLSSNR.Height"
#define NR_P_COLOR "DLSSNR.Color"
#define NR_P_OUTPUT "DLSSNR.Output"
#define NR_P_MVEC "DLSSNR.MVec"
#define NR_P_DEPTH "DLSSNR.Depth"
#define NR_P_MVSCALE_X "DLSSNR.MVecScaleX"
#define NR_P_MVSCALE_Y "DLSSNR.MVecScaleY"
#define NR_P_RESET "DLSSNR.Reset"
#define NR_P_ENABLED "DLSSNR.Enabled"
#define NR_P_INTENSITY "DLSSNR.Intensity"
#define NR_P_AVAILABLE "DLSSNR.Available"
#define NR_P_NEEDS_DRIVER "DLSSNR.NeedsUpdatedDriver"
#define NR_P_INIT_RESULT "DLSSNR.FeatureInitResult"
// Not NVIDIA's: a host that owns its queue may hand it over and get the picture in the same frame
// (ANALYSIS.md part 2, "the command-list problem"). ID3D12CommandQueue*, set as a pointer.
#define NR_P_QUEUE "DLSSNR.Queue"
// The model's own run-time parameters (native/nr.h, NrParams), one float each under this prefix: Style, Tone, Structure,
// Skin, AutoMask, Noise, Blend, MainGain, FullSkip, Skip0 to Skip4. None of them given: the model as it is.
#define NR_P_MODEL "CompactNR."
// The controls by which hosts drive the original DLL. They act with NR_NGX_CONTROLS=1 only (feature.h, HostControls):
// hosts send them unasked, with values chosen for another network.
#define NR_P_STYLE "DLSSNR.Style"
#define NR_P_TONE "DLSSNR.LocalToneStrength"
#define NR_P_STRUCTURE "DLSSNR.LocalStructureStrength"
#define NR_P_SKIN "DLSSNR.SkinStructureStrength"
#define NR_P_AUTO_MASK "DLSSNR.UseAutoMask"
// Written by the DLL for the host to read (feature.h, Feature::report).
#define NR_P_RUNNING "CompactNR.Running"
#define NR_P_PATH "CompactNR.Path"
#define NR_P_HALF "CompactNR.HalfResolution"
