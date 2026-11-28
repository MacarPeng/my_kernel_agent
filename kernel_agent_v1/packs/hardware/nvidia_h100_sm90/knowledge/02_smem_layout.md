---
entry_id: hw-layout-02
gpu_arch: NVIDIA-H100-SXM
topic: smem_layout_swizzle
source: CUDA C++ Best Practices & Triton Shared Memory Layout Notes
scope: SM90 / chunked matrix & state recurrence tiles
keywords: [layout, shared, bank, swizzle, tma, memory, coalesce, sm90]
bottleneck_tags: [bank_conflict, memory_bound]
---
Use 128B swizzled shared memory layouts and vectorized 16B cp.async/TMA loads to eliminate shared-memory bank conflicts in chunkwise scans.
