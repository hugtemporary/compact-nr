# SM75 instruction autotuning

Use the December 23 development host on Turing. The search covers 18 kernel entries on the original model. All candidates keep FP16 arithmetic, weight packing and the original launch geometry of each entry. The shipped DLL always uses its embedded PTX. Only enable the development override for trusted, locally generated code.

## Run

Build with dll/src/build_step_e.ps1 using the package's prebuilt/headers as HeaderDir and an existing directory as OutDir. This host enables NR_DEV_CHECKS. Put ptxas with sm_75 support and nvidia-smi on PATH. From the DEV root, choose a new output folder for each run.

~~~powershell
python tools/ptx_gen/autotune_sm75.py --autotune --host build/nr_step_e_test.exe --weights path/to/weights --dataset-inputs path/to/dataset_b_inputs --out build/autotune-run --small-padding
~~~

The input folder holds eight 1920x1080 RGBA8 files color_0.raw through color_7.raw with matching interleaved FP16 motion vectors motion_0.raw through motion_7.raw. The small padding flag uses 1920x1088 internally. Omit it for 1920x1152.

## Search coverage

| Kernels | Entries | PTX choices |
| --- | ---: | --- |
| Fragment GEMM | 4 | Global or staged weight loads, cache operators, A prefetch, register caps, warp tiles, K unrolling and interleaved m16n8k8 instructions |
| C32 feed-forward | 3 | Input projection, standard and upsampling kernels vary gain lifetimes, shared matrix read timing and register limits. Upsampling derives both pixel coordinates with one division. |
| C32 depthwise | 3 | Standard, averaging and output kernels vary tap loop unrolling, early residual loads and gain reuse. The nine-tap order and channel mapping stay fixed. |
| C64 and C128 feed-forward | 6 | Standard, value, QKV and upsampling paths vary read-only versus cached weight loads, residual reloading, coordinate calculation and register caps. |
| C64 and C128 depthwise projection | 2 | Load tap weights one or three at a time and vary the cache operator and register limit. |

Eight block recipes bundle separate PTX files to measure several kernels in one profile. The generator options for each family are recorded under configurations in summary.json. A kernel is eligible only in a trial that actually replaced its entry. The two C32 upsampling resolutions are selected independently. Unused entries, unsupported model paths and shapes without a consistent improvement keep the embedded code.

## What is measured

- Exclude incompatible unroll factors before launch. Assemble each kernel for sm_75. If all the candidate's cubins match an earlier set, skip the duplicate. This is a heuristic since the Vulkan driver compiles the PTX itself. Log register counts and spills without assuming every spill loses.
- Reject black or changed real-frame pixels. Profile the remaining candidates in forward and reverse order on the host's synthetic workload. Use the untuned shader time to normalize clock drift. Keep embedded PTX unless both passes save over 1% and 0.0005 ms for an exact kernel entry, three dimensions and dispatch flags. Abort if untuned controls drift by 8% or more.
- At 70 C or higher, pause before a timed run until the GPU cools to 64 C or lower. Retry once when NVIDIA's thermal slowdown counters increase. Thermal monitoring depends on driver support. Close unrelated GPU workloads during the sweep.
- Check the combined plan against all eight reference frames. Compare it with the embedded PTX on the same GPU in one process, with per-dispatch profiling disabled. Alternate baseline-first and candidate-first pairs of eight real frames with identical history resets and seeds. Network time excludes CPU uploads and readback. The host takes at least 96 measured frames per arm, rounding up to a multiple of 16.

The summary reports the median of eight-frame block medians for each arm and the median of paired differences. These can differ. A winner needs over 0.5% improvement on both measures, wins in at least two thirds of pairs and positive median savings in both run orders. Unpublished trials remain in trial/ for inspection. The Python replay only enables published winners.

## Replay

~~~powershell
python tools/ptx_gen/autotune_sm75.py --benchmark-winner build/autotune-run --host build/nr_step_e_test.exe --weights path/to/weights --dataset-inputs path/to/dataset_b_inputs --out build/autotune-replay --small-padding
~~~

With no dataset inputs, replay uses the synthetic profile workload. Replay checks GPU model and driver, host, FP16 weights and manifest, padding and the hashes of the saved files. Use the host that generated the plan.

The development loader reads NR_SM75_AUTOTUNE_PTX_DIR. Each line of winner/shapes.txt names an entry followed by the three profile dimensions, dispatch flags and a numeric slot. GEMMs use the flags field for the split count. Other kernels can legitimately use zero. Matching dispatches load the corresponding entry_slot.ptx once. Other shapes keep embedded PTX. Without shapes.txt, an entry.ptx file applies to all dispatches of that entry. Each tune and replay verifies the loaded files and selected shape dispatches.

Read shape_candidates.csv for per-shape estimates, paired.json for the unprofiled comparison, thermal.csv for temperature and slowdown counters, and summary.json for recipes, deduplication, selection, validation and publication.
