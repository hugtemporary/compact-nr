// Places in the virtual tables of the Direct3D and DXGI interfaces that the loader takes over, computed by the compiler
// from the SDK's own C declarations (slots.cpp), so that no number is written by hand.
#pragma once
#include <stddef.h>

namespace slot {
extern const size_t list_close, list_reset, list_copy_resource, list_barrier_legacy, list_barrier_enhanced, list_set_targets;
extern const size_t queue_execute;
extern const size_t device_make_view;
extern const size_t factory_swap_chain_hwnd;
extern const size_t swap_present, swap_present1, swap_resize;
}
