// What the player can set: the switch, the split view, the faster mode (D62), the intensity and the model's own controls (docs/DECISIONS.md D55).
// Kept in dlss5-loader.ini beside the DLL; the file is read again whenever it changes, and written when the panel changes
// something. Every change acts on the next frame.
#pragma once
#include <windows.h>
#include <stdint.h>

namespace settings {
enum Row {
    ON, SPLIT, FAST, INTENSITY,
    STYLE, TONE, STRUCTURE, SKIN,
    ROWS
};
struct Range {
    const char* key;     // in the file
    const char* label;   // on the panel
    float low, step;
    int most;            // low + step * i, i up to most
    float normal;        // what holds without a file
    bool is_switch;
};
extern const Range ranges[ROWS];

struct Values { float v[ROWS]; };
Values defaults();

float value(const Values& v, int row);   // as the engine takes it: a skin structure that follows Structure is -1

void open(HMODULE self);          // reads the file, or writes one with the defaults and what each line means
Values now();
uint64_t version();               // changes with every change
void set(const Values& v);        // from the panel: takes effect at once, written to the file a little later
void poll();                      // from a thread of ours, a few times a second: the file read or written
int panel_key();                  // the virtual key that opens the panel (F2 unless the file says otherwise)
}
