// The panel in the game: every setting of settings.h and the actions of diag.h, over the picture and the
// interface. Opened by a key of its own (F2: no released LarpMoreBetter uses it), worked with the arrow keys. It is an
// image made by Windows' own text drawing and copied into the window's surface: no shader, no state of the host touched.
#pragma once
#include <windows.h>
#include <d3d12.h>

namespace panel {
typedef void(STDMETHODCALLTYPE* Submit)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
void open();                                            // starts its thread (keys, drawing)
bool visible();
void press(int key);                                    // as if the player had pressed it (tests)
// Whether the host must not see this key now: the panel is worked with it.
bool takes(int key);
// Behind the list that filled `surface`, which stands in PRESENT: the panel is copied into it.
void draw(ID3D12CommandQueue* queue, ID3D12Resource* surface, Submit submit);
}
