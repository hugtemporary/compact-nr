// The engine's log file (native/log.cuh), reached from sources that include <windows.h>, which that header cannot stand.
#pragma once
#include <string>
namespace nrvk {
void log_line(const std::string& text);   // one line, with a time stamp
void log_text(const std::string& text);   // one line for each of the text's
std::string log_switches();               // the NR_* variables of the process
}
