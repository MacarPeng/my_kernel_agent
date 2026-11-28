---
entry_id: hw-l4-00
gpu_arch: NVIDIA-L4
topic: l4_ada_hardware_boundary
source: NVIDIA L4 Datasheet & Ada Lovelace Tuning Guide
scope: SM89 / 24 GB GDDR6 (~300 GB/s), 48 MB L2, 58 SMs, 100 KiB SMEM/SM
keywords: [l4, sm89, ada, l2, bandwidth, cp.async, smem, bf16, boundary]
bottleneck_tags: [memory_bound, smem_limit, unsupported_isa]
---
NVIDIA L4 (SM89 Ada) has 58 SMs, 24 GB GDDR6 (~300 GB/s), 48 MB L2 cache, 65536 32-bit registers/SM, and 100 KiB shared memory/SM (48 KiB static per CTA, up to 99 KiB opt-in).
It supports BF16/TF32/FP8 Tensor Cores and SM80 cp.async, but has NO TMA, NO WGMMA, NO thread-block clusters/DSM, and NO Blackwell TMEM/tcgen05.
Prioritize L2 cache reuse (48 MB), CTA swizzling, and kernel/epilogue fusion to cut GDDR6 roundtrips (~300 GB/s); keep per-CTA static SMEM <= 48 KiB.
