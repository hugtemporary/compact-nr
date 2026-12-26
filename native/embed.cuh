// The model inside the DLL (DECISIONS D49). ngx\build.ps1 -OneFile -Weights <file> links the weight file and, when they
// lie beside it, its .qcal, .gcal and .i8cal into the DLL as resources NR_MODEL, NR_QCAL, NR_GCAL and NR_I8CAL. The engine reads them
// only when the weight file it is given does not exist: a file beside the DLL always wins, with its own calibration
// files, because a .qcal or .gcal belongs to one model file and must not be applied to another.
#pragma once
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <streambuf>
#include <string>
#include <system_error>

extern "C" __declspec(dllimport) int __stdcall GetModuleHandleExW(unsigned long flags, const wchar_t* address, void** module);
extern "C" __declspec(dllimport) void* __stdcall FindResourceW(void* module, const wchar_t* name, const wchar_t* type);
extern "C" __declspec(dllimport) void* __stdcall LoadResource(void* module, void* resource);
extern "C" __declspec(dllimport) void* __stdcall LockResource(void* loaded);
extern "C" __declspec(dllimport) unsigned long __stdcall SizeofResource(void* module, void* resource);

namespace nrembed {

inline void guard() {}

// The bytes of a resource of this DLL (type RCDATA): mapped from the file by the loader, not copied.
inline bool find(const wchar_t* name, const char** data, size_t* size) {
    void* module = nullptr;
    if (!GetModuleHandleExW(4 | 2, reinterpret_cast<const wchar_t*>(&guard), &module)) return false;
    void* resource = FindResourceW(module, name, reinterpret_cast<const wchar_t*>(static_cast<size_t>(10)));   // RT_RCDATA
    if (!resource) return false;
    void* loaded = LoadResource(module, resource);
    const char* bytes = loaded ? static_cast<const char*>(LockResource(loaded)) : nullptr;
    const unsigned long count = SizeofResource(module, resource);
    if (!bytes || !count) return false;
    *data = bytes;
    *size = count;
    return true;
}

// True when the engine has to take the model from inside the DLL: no file at `weights`, and a model in the DLL.
inline bool model_inside(const wchar_t* weights) {
    std::error_code ignored;
    if (weights && *weights && std::filesystem::exists(std::filesystem::path(weights), ignored)) return false;
    const char* data = nullptr;
    size_t size = 0;
    return find(L"NR_MODEL", &data, &size);
}

class Memory : public std::streambuf {
public:
    Memory(const char* data, size_t size) {
        char* begin = const_cast<char*>(data);
        setg(begin, begin, begin + size);
    }
protected:
    pos_type seekoff(off_type offset, std::ios_base::seekdir from, std::ios_base::openmode) override {
        char* to = (from == std::ios_base::beg ? eback() : from == std::ios_base::cur ? gptr() : egptr()) + offset;
        if (to < eback() || to > egptr()) return pos_type(off_type(-1));
        setg(eback(), to, egptr());
        return pos_type(to - eback());
    }
    pos_type seekpos(pos_type position, std::ios_base::openmode mode) override {
        return seekoff(off_type(position), std::ios_base::beg, mode);
    }
};

// What the three readers of engine.cu read from: a file, or a resource of the DLL. Not open: evaluates to false.
class Source : public std::istream {
public:
    Source() : std::istream(nullptr) { setstate(std::ios_base::badbit); }
    bool file(const std::filesystem::path& path) {
        if (!file_.open(path, std::ios_base::in | std::ios_base::binary)) return false;
        rdbuf(&file_);
        clear();
        return true;
    }
    bool resource(const wchar_t* name) {
        const char* data = nullptr;
        size_t size = 0;
        if (!find(name, &data, &size)) return false;
        memory_.reset(new Memory(data, size));
        rdbuf(memory_.get());
        clear();
        return true;
    }
private:
    std::filebuf file_;
    std::unique_ptr<Memory> memory_;
};

}   // namespace nrembed
