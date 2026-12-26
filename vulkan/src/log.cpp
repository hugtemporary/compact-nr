#include "log.h"
#include "../../native/log.cuh"

namespace nrvk {
void log_line(const std::string& text) { nrlog::line("%s", text.c_str()); }
void log_text(const std::string& text) {
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at);
        log_line(text.substr(at, end - at));
        at = end == std::string::npos ? text.size() : end + 1;
    }
}
std::string log_switches() { return nrlog::switches(); }
}
