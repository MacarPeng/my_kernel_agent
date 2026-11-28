---
entry_id: hw-l4-01
gpu_arch: NVIDIA-L4
topic: l4_memory_register_tuning
source: NVIDIA Ada Tuning Guide & Compiler Best Practices
scope: SM89 / GDDR6 bandwidth-constrained kernels and register residency
keywords: [register, spill, occupancy, l2, swizzle, fusion, compiler, ptx, sass]
bottleneck_tags: [register_spill, memory_bound, launch_overhead]
---
On NVIDIA L4 (~300 GB/s GDDR6), local memory spills and redundant global memory reads dominate latency.
Keep per-thread registers <= 128 when aiming for >= 2 CTAs/SM, avoid register spilling into local memory, fuse gating/decay/epilogue operations in registers or shared memory before global writeback, and inspect PTX/SASS spill bytes off-GPU when available.
