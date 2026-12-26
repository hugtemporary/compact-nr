// A parameter map of ours with the NGX layout: what an NGX core hands a feature DLL. Used by the test
// host (and by any host or core shim of ours). Values convert between the numeric types on reading,
// as a host expects of a core's map (LarpMoreBetter sets DLSSNR.Reset as int and Vodka as unsigned).
#pragma once
#include "ngx_abi.h"
#include <map>
#include <string>

class ParamMap final : public NVSDK_NGX_Parameter {
public:
    enum Kind { U64, F32, F64, U32, I32, D3D11, D3D12, PTR };
    struct Value {
        Kind kind;
        union {
            unsigned long long u64;
            float f32;
            double f64;
            unsigned int u32;
            int i32;
            void* ptr;
        };
    };

    void Set(const char* n, unsigned long long v) override { Value x{U64}; x.u64 = v; put(n, x); }
    void Set(const char* n, float v) override { Value x{F32}; x.f32 = v; put(n, x); }
    void Set(const char* n, double v) override { Value x{F64}; x.f64 = v; put(n, x); }
    void Set(const char* n, unsigned int v) override { Value x{U32}; x.u32 = v; put(n, x); }
    void Set(const char* n, int v) override { Value x{I32}; x.i32 = v; put(n, x); }
    void Set(const char* n, ID3D11Resource* v) override { Value x{D3D11}; x.ptr = v; put(n, x); }
    void Set(const char* n, ID3D12Resource* v) override { Value x{D3D12}; x.ptr = v; put(n, x); }
    void Set(const char* n, void* v) override { Value x{PTR}; x.ptr = v; put(n, x); }

    NgxResult Get(const char* n, unsigned long long* v) const override { return number(n, v); }
    NgxResult Get(const char* n, float* v) const override { return number(n, v); }
    NgxResult Get(const char* n, double* v) const override { return number(n, v); }
    NgxResult Get(const char* n, unsigned int* v) const override { return number(n, v); }
    NgxResult Get(const char* n, int* v) const override { return number(n, v); }
    NgxResult Get(const char* n, ID3D11Resource** v) const override { return pointer(n, (void**)v); }
    NgxResult Get(const char* n, ID3D12Resource** v) const override { return pointer(n, (void**)v); }
    NgxResult Get(const char* n, void** v) const override { return pointer(n, v); }

    void Reset() override { values.clear(); }
    void erase(const char* n) { values.erase(n); }
    // A map that gives a number only as the type it was set with (what a host's map does on a mismatch is its own affair).
    bool strict = false;

    size_t count() const { return values.size(); }
    bool has(const char* n) const { return values.count(n) != 0; }

private:
    static Kind kind_of(const unsigned long long*) { return U64; }
    static Kind kind_of(const float*) { return F32; }
    static Kind kind_of(const double*) { return F64; }
    static Kind kind_of(const unsigned int*) { return U32; }
    static Kind kind_of(const int*) { return I32; }
    void put(const char* n, const Value& v) { if (n) values[n] = v; }

    template <typename T> NgxResult number(const char* n, T* out) const {
        if (!n || !out) return NGX_FAIL_INVALID_PARAMETER;
        auto it = values.find(n);
        if (it == values.end()) return NGX_FAIL_UNSUPPORTED_PARAMETER;
        const Value& x = it->second;
        if (strict && x.kind != kind_of(out)) return NGX_FAIL_INVALID_PARAMETER;
        switch (x.kind) {
        case U64: *out = (T)x.u64; break;
        case F32: *out = (T)x.f32; break;
        case F64: *out = (T)x.f64; break;
        case U32: *out = (T)x.u32; break;
        case I32: *out = (T)x.i32; break;
        default: return NGX_FAIL_INVALID_PARAMETER;
        }
        return NGX_OK;
    }

    NgxResult pointer(const char* n, void** out) const {
        if (!n || !out) return NGX_FAIL_INVALID_PARAMETER;
        auto it = values.find(n);
        if (it == values.end()) return NGX_FAIL_UNSUPPORTED_PARAMETER;
        const Value& x = it->second;
        if (x.kind != D3D11 && x.kind != D3D12 && x.kind != PTR) return NGX_FAIL_INVALID_PARAMETER;
        *out = x.ptr;
        return NGX_OK;
    }

    std::map<std::string, Value> values;
};
