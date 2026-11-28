---
entry_id: hw-tma-03
gpu_arch: NVIDIA-H100-SXM
topic: wgmma_tma_pipeline
source: NVIDIA Hopper Architecture Whitepaper
scope: SM90 / Hopper async TMA + WGMMA warpgroup pipeline
keywords: [tma, wgmma, hopper, sm90, pipeline, stage, async, h100]
bottleneck_tags: [compute_bound, pipeline_stall]
---
Align tensor tiles to 64x16 FP16/BF16 WGMMA shapes and overlap TMA bulk async copies with warpgroup MMA using 2-3 producer/consumer stages.
