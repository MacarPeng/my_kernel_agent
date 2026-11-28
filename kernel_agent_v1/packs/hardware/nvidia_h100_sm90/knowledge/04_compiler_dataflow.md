---
entry_id: hw-compiler-05
gpu_arch: NVIDIA-H100-SXM
topic: ptx_sass_compiler_flags
source: NVCC/PTXAS & Triton Compiler Behavior Reference
scope: SM90 / off-GPU PTX/SASS compiler inspection and persistent dataflow
keywords: [compiler, ptx, sass, ir, unroll, spill, partition, dataflow, fusion, persistent]
bottleneck_tags: [register_spill, compiler_overhead]
---
Inspect PTX/SASS lmem spill bytes and unroll pragmas off-GPU via CPU compiler analysis before allocating a GPU profiling slot. Split long sequences across persistent CTAs and fuse intra-chunk state updates in registers/SMEM before global writeback.
