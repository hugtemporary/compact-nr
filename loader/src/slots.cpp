// The one file compiled against the C form of the interfaces (CINTERFACE): there each virtual table is a struct with
// named members, and a member's offset is its slot.
#define CINTERFACE
#define COBJMACROS
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "slots.h"

#define SLOT(table, member) (offsetof(table, member) / sizeof(void*))
namespace slot {
extern const size_t list_close = SLOT(ID3D12GraphicsCommandListVtbl, Close);
extern const size_t list_reset = SLOT(ID3D12GraphicsCommandListVtbl, Reset);
extern const size_t list_copy_resource = SLOT(ID3D12GraphicsCommandListVtbl, CopyResource);
extern const size_t list_barrier_legacy = SLOT(ID3D12GraphicsCommandListVtbl, ResourceBarrier);
extern const size_t list_barrier_enhanced = SLOT(ID3D12GraphicsCommandList7Vtbl, Barrier);
extern const size_t list_set_targets = SLOT(ID3D12GraphicsCommandListVtbl, OMSetRenderTargets);
extern const size_t queue_execute = SLOT(ID3D12CommandQueueVtbl, ExecuteCommandLists);
extern const size_t device_make_view = SLOT(ID3D12DeviceVtbl, CreateShaderResourceView);
extern const size_t factory_swap_chain_hwnd = SLOT(IDXGIFactory2Vtbl, CreateSwapChainForHwnd);
extern const size_t swap_present = SLOT(IDXGISwapChainVtbl, Present);
extern const size_t swap_present1 = SLOT(IDXGISwapChain1Vtbl, Present1);
extern const size_t swap_resize = SLOT(IDXGISwapChainVtbl, ResizeBuffers);
}
