#!/usr/bin/env python3
"""Independent cold-L2 paired ABBA final evaluator for AKA vs KernelLab comparison.

Both candidates must expose the Atrex-Bench `chunk_gated_delta_rule_state` ABI:
    class Model(nn.Module):
        def __init__(self, chunk_size: int = 64): ...
        def forward(self, k, w, u, g, initial_state, initial_state_indices) -> dict[str, Tensor]: ...

Usage:
    python3 scripts/colab_aka_compare/paired_final_eval.py \
        --candidate-a /path/to/aka_best/model.py \
        --label-a AKA \
        --candidate-b /path/to/my_agent_best/kernel.py \
        --label-b KernelLab \
        --out /content/runs/paired_comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

from kernel_agent_v1.atrex_gpu_runner import (
    _build_reference_model_cls,
    _check_outputs,
    _fingerprint_initial_state,
    _initial_state_unchanged,
    _load_python_module,
    _load_task_assets,
    _make_deterministic_atrex_inputs,
    _make_l2_flush_buffer,
    _time_cuda_model,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Head-to-head cold-L2 ABBA evaluator (25 shapes)")
    parser.add_argument("--candidate-a", required=True, type=Path, help="Candidate A source (e.g. AKA winner)")
    parser.add_argument("--label-a", default="AKA")
    parser.add_argument("--candidate-b", required=True, type=Path, help="Candidate B source (e.g. KernelLab winner)")
    parser.add_argument("--label-b", default="KernelLab")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("[error] CUDA GPU is required for paired_final_eval.py", file=sys.stderr)
        return 2

    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(0)
    flush_buf = _make_l2_flush_buffer(torch, device)

    task_pack, rows, _ = _load_task_assets()
    ref_cls = _build_reference_model_cls(task_pack.definition)
    mod_a = _load_python_module(args.candidate_a.resolve(), "paired_cand_a")
    mod_b = _load_python_module(args.candidate_b.resolve(), "paired_cand_b")
    cls_a, cls_b = mod_a.Model, mod_b.Model

    results = []
    ratios_b_over_a = []
    ratios_a_vs_ref = []
    ratios_b_vs_ref = []
    a_pass = 0
    b_pass = 0

    print(f"GPU: {gpu_name} | Shapes: {len(rows)} | Cold-L2 flush: 64 MB | warmup={args.warmup} iters={args.iters}")
    print(f"{'Shape':<18} {'Ref(ms)':>9} {args.label_a+'(ms)':>10} {args.label_b+'(ms)':>10} {'B/A':>8} {'A_ok':>6} {'B_ok':>6}")
    print("-" * 74)

    for row in rows:
        init_kwargs = dict(row.get("init_kwargs") or {})
        inp = _make_deterministic_atrex_inputs(row, torch, device)
        ref_m = ref_cls(**init_kwargs)
        m_a = cls_a(**init_kwargs)
        m_b = cls_b(**init_kwargs)

        with torch.no_grad():
            ref_out = ref_m(**inp)
            fp_a = _fingerprint_initial_state(inp["initial_state"], inp["initial_state_indices"], torch)
            out_a = m_a(**inp)
        if not _initial_state_unchanged(inp["initial_state"], inp["initial_state_indices"], fp_a, torch):
            ok_a, msg_a = False, "Candidate A mutated initial_state in place"
            del out_a, inp
            torch.cuda.empty_cache()
            inp = _make_deterministic_atrex_inputs(row, torch, device)
        else:
            ok_a, msg_a = _check_outputs(out_a, ref_out, torch)
            del out_a
        del fp_a
        torch.cuda.empty_cache()

        with torch.no_grad():
            fp_b = _fingerprint_initial_state(inp["initial_state"], inp["initial_state_indices"], torch)
            out_b = m_b(**inp)
        if not _initial_state_unchanged(inp["initial_state"], inp["initial_state_indices"], fp_b, torch):
            ok_b, msg_b = False, "Candidate B mutated initial_state in place"
            del out_b, ref_out, inp
            torch.cuda.empty_cache()
            inp = _make_deterministic_atrex_inputs(row, torch, device)
        else:
            ok_b, msg_b = _check_outputs(out_b, ref_out, torch)
            del out_b, ref_out
        del fp_b
        torch.cuda.empty_cache()
        a_pass += int(ok_a)
        b_pass += int(ok_b)

        ref_ms = _time_cuda_model(ref_m, inp, torch, warmup=2, iters=5, flush_buf=flush_buf)
        a1 = _time_cuda_model(m_a, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        b1 = _time_cuda_model(m_b, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        b2 = _time_cuda_model(m_b, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        a2 = _time_cuda_model(m_a, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        del inp
        torch.cuda.empty_cache()
        a_ms = 0.5 * (a1 + a2)
        b_ms = 0.5 * (b1 + b2)
        b_vs_a = a_ms / max(b_ms, 1e-9)

        if ok_a:
            ratios_a_vs_ref.append(ref_ms / max(a_ms, 1e-9))
        if ok_b:
            ratios_b_vs_ref.append(ref_ms / max(b_ms, 1e-9))
        if ok_a and ok_b:
            ratios_b_over_a.append(b_vs_a)

        print(
            f"{row['uuid']:<18} {ref_ms:9.3f} {a_ms:10.3f} {b_ms:10.3f} {b_vs_a:7.3f}x "
            f"{'PASS' if ok_a else 'FAIL':>6} {'PASS' if ok_b else 'FAIL':>6}"
        )
        results.append(
            {
                "uuid": row["uuid"],
                "description": row.get("description", ""),
                "ref_ms": round(ref_ms, 4),
                f"{args.label_a}_ms": round(a_ms, 4),
                f"{args.label_b}_ms": round(b_ms, 4),
                "speedup_b_over_a": round(b_vs_a, 4),
                f"{args.label_a}_correct": ok_a,
                f"{args.label_a}_error": None if ok_a else msg_a,
                f"{args.label_b}_correct": ok_b,
                f"{args.label_b}_error": None if ok_b else msg_b,
            }
        )

    def _geomean(vals: list[float]) -> float | None:
        if not vals:
            return None
        return round(math.exp(sum(math.log(max(v, 1e-9)) for v in vals) / len(vals)), 4)

    summary = {
        "gpu": gpu_name,
        "total_shapes": len(rows),
        "label_a": args.label_a,
        "label_b": args.label_b,
        "candidate_a": str(args.candidate_a),
        "candidate_b": str(args.candidate_b),
        f"{args.label_a}_passed": a_pass,
        f"{args.label_b}_passed": b_pass,
        f"{args.label_a}_geomean_vs_ref": _geomean(ratios_a_vs_ref),
        f"{args.label_b}_geomean_vs_ref": _geomean(ratios_b_vs_ref),
        "geomean_b_over_a_on_both_pass": _geomean(ratios_b_over_a),
        "per_shape": results,
    }
    print("-" * 74)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_shape"}, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved detailed report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
