---
entry_id: task-atrex-gdn-state-01
gpu_arch: "*"
topic: chunk_gated_delta_rule_state_semantics
source: Atrex-Bench atrex_005 (vLLM/SGLang chunk_gated_delta_rule_fwd_h)
scope: chunk_gated_delta_rule_state / 25 production trace shapes (T=512..24576, Hv=2..32, K=V=128)
keywords: [gdn, chunk, state, recurrence, bmm, triton, fp32, bf16, dot, tile, l2]
bottleneck_tags: [memory_bound, register_spill, launch_overhead, compute_bound]
---
The Python reference loops over num_chunks = ceil(T / 64) on the host, launching two separate torch.bmm calls plus multiple elementwise kernels per chunk (up to 384 sequential chunk iterations for T=24576).
A single fused Triton kernel grid over (batch * num_v_heads, cdiv(V, BV)) can keep the [K, BV] FP32 hidden state resident in registers across all chunks, eliminating repeated global memory roundtrips for h and cutting hundreds of Python/CUDA kernel launches down to 1 launch.
Key numerical & edge-case invariants:
1. Keep recurrent state h in FP32 and cast operands to BF16 before tl.dot to use Tensor Cores while accumulating into FP32.
2. Clamp/mask g_last - g_blk safely for the final partial chunk (e.g., T=4195, T=11027 where cur_cs < 64).
3. Gather initial state using initial_state_indices and write back updated final_state without mutating caller's initial_state tensor in place.
