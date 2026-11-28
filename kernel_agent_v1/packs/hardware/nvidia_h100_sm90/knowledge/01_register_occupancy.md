---
entry_id: hw-reg-01
gpu_arch: NVIDIA-H100-SXM
topic: register_pressure_occupancy
source: NVIDIA Hopper Tuning Guide & NCU Profiling Playbook
scope: SM90 / short-sequence & high-state-dim kernels
keywords: [register, spill, occupancy, short, probe, ncu, sm90, h100]
bottleneck_tags: [register_spill, register_pressure, low_occupancy]
---
Keep per-thread register count <= 128 to sustain >= 50% warp occupancy on SM90; local memory spills in short-sequence blocks sharply inflate latency.
