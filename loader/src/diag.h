// What a tester's session leaves for us: a header (build, card, driver, path), the times of the frames, every event, what
// the network does to the picture, marks and short sequences the player asks for; and one zip of it all, without a user
// name, a folder of the machine or anything of the game's beyond the pictures the player chose to record.
#pragma once
#include <windows.h>
#include <d3d12.h>
#include <stdint.h>
#include <string>

namespace diag {
void open(HMODULE self);                    // the session's folder and header; starts its thread
void event(const char* format, ...);        // one line of the session's log, with the frame's number

// A frame the network ran: called by network.cpp on the thread that submits.
struct Frame {
    uint64_t number = 0;
    bool reset = false;
    float scale_x = 0, scale_y = 0;         // as handed to the engine
    uint32_t width = 0, height = 0, vectors_w = 0, vectors_h = 0;
    ID3D12Resource *input = nullptr, *output = nullptr;   // the engine's buffers, RGBA8, resting in COMMON
    uint32_t pitch = 0;
    ID3D12Resource* vectors = nullptr;      // our copy, resting in COMMON
};
// Whether this frame's pictures are wanted (a statistic is due, a mark, a sequence): then the list is given them.
bool wants(const Frame& f);
// Records the copies for it into a list of the network's that runs behind the engine, value `fence_value` behind it.
void take(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Frame& f, ID3D12Fence* fence, uint64_t fence_value);
// How much more the host may take of the card's memory before Windows moves something out, in MB; -1: not known.
int room(ID3D12Device* device);
void presented();                           // the host showed a picture (network on or off): the frame times

// The player's actions, from the panel; each answers with a line to show.
std::string mark(const char* from);
// FEW consecutive frames go into the report (about 5 MB each, packed); a longer sequence, asked for by a script, stays on
// the disk.
enum { FEW = 4, LONGER = 60 };
std::string record(int frames);
std::string report();
}
