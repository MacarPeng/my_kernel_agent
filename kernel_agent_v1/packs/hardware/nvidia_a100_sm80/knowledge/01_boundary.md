---
entry_id: hw-a100-06
gpu_arch: NVIDIA-A100-SXM
topic: ampere_cp_async_smem
source: NVIDIA Ampere Tuning Guide
scope: SM80 / 164 KiB shared memory & cp.async.cg
keywords: [a100, sm80, cp.async, shared, ampere]
bottleneck_tags: [memory_bound, smem_limit]
---
Use cp.async.cg 16B bypass L1 for streaming K/V chunks and limit SMEM per CTA <= 80 KiB when targeting 2 CTAs/SM for latency hiding.

# Separate SM86 scope

The retained compatibility profile is NVIDIA RTX 3090, compute capability 8.6.
SM89 product capacities, FP8 support and register/shared-memory tuning decisions
must not be transferred to this profile as facts. Read runtime device attributes
and the NVIDIA Ampere tuning guide. This page prevents an Ada query fallback from
quietly assigning Ada limits to a 3090.

Source: https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
No measured speedup or benchmark result is supplied.
