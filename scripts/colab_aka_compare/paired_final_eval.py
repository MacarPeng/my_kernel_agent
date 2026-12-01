#!/usr/bin/env python3
"""Independent cold-L2 paired ABBA final evaluator for any pluggable TaskPack.

Usage:
    python3 scripts/colab_aka_compare/paired_final_eval.py \
        --task atrex-gdn-state \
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

from kernel_agent_v1.gpu_runner import (
    build_reference_target,
    check_outputs_generic,
    fingerprint_guarded_inputs,
    instantiate_callable,
    invoke_callable,
    load_python_module,
    make_l2_flush_buffer,
    time_cuda_callable,
    verify_guarded_inputs_unchanged,
)
from kernel_agent_v1.plugins import resolve_hardware_pack, resolve_task_pack


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Head-to-head cold-L2 ABBA evaluator for any TaskPack")
    parser.add_argument("--task", default="atrex-gdn-state", help="TaskPack id or directory path")
    parser.add_argument("--hardware", default=None, help="Optional HardwarePack id or directory path")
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
    hw_pack = resolve_hardware_pack(args.hardware or gpu_name, fallback_generic=True)
    flush_bytes = hw_pack.l2_flush_bytes
    flush_buf = make_l2_flush_buffer(torch, device, flush_bytes)

    task_pack = resolve_task_pack(args.task)
    rows = task_pack.load_workloads()
    symbol = task_pack.spec.entrypoint_symbol
    ref_target = build_reference_target(task_pack)
    mod_a = load_python_module(args.candidate_a.resolve(), "paired_cand_a")
    mod_b = load_python_module(args.candidate_b.resolve(), "paired_cand_b")
    target_a = getattr(mod_a, symbol)
    target_b = getattr(mod_b, symbol)

    results = []
    ratios_b_over_a = []
    ratios_a_vs_ref = []
    ratios_b_vs_ref = []
    a_pass = 0
    b_pass = 0

    print(
        f"GPU: {gpu_name} | Task: {task_pack.spec.task_id} | Shapes: {len(rows)} | "
        f"Cold-L2 flush: {flush_bytes // (1024 * 1024)} MB | warmup={args.warmup} iters={args.iters}"
    )
    print(f"{'Shape':<18} {'Ref(ms)':>9} {args.label_a+'(ms)':>10} {args.label_b+'(ms)':>10} {'B/A':>8} {'A_ok':>6} {'B_ok':>6}")
    print("-" * 74)

    for row in rows:
        inp = task_pack.make_inputs(row, torch, device)
        ref_fn = instantiate_callable(ref_target, row)
        fn_a = instantiate_callable(target_a, row)
        fn_b = instantiate_callable(target_b, row)

        with torch.no_grad():
            ref_out = invoke_callable(ref_fn, inp)
            fp_a = fingerprint_guarded_inputs(
                inp, task_pack.spec.correctness.forbid_inplace_args, task_pack.spec.interface.required_args, torch
            )
            out_a = invoke_callable(fn_a, inp)
        unchanged_a, mut_msg_a = verify_guarded_inputs_unchanged(
            inp, fp_a, task_pack.spec.interface.required_args, torch
        )
        if not unchanged_a:
            ok_a, msg_a = False, mut_msg_a
            del out_a, inp
            torch.cuda.empty_cache()
            inp = task_pack.make_inputs(row, torch, device)
        else:
            custom_a = task_pack.check_correctness(out_a, ref_out, torch)
            ok_a, msg_a = (
                custom_a
                if custom_a is not None
                else check_outputs_generic(out_a, ref_out, task_pack.spec.correctness, torch)
            )
            del out_a
        del fp_a
        torch.cuda.empty_cache()

        with torch.no_grad():
            fp_b = fingerprint_guarded_inputs(
                inp, task_pack.spec.correctness.forbid_inplace_args, task_pack.spec.interface.required_args, torch
            )
            out_b = invoke_callable(fn_b, inp)
        unchanged_b, mut_msg_b = verify_guarded_inputs_unchanged(
            inp, fp_b, task_pack.spec.interface.required_args, torch
        )
        if not unchanged_b:
            ok_b, msg_b = False, mut_msg_b
            del out_b, ref_out, inp
            torch.cuda.empty_cache()
            inp = task_pack.make_inputs(row, torch, device)
        else:
            custom_b = task_pack.check_correctness(out_b, ref_out, torch)
            ok_b, msg_b = (
                custom_b
                if custom_b is not None
                else check_outputs_generic(out_b, ref_out, task_pack.spec.correctness, torch)
            )
            del out_b, ref_out
        del fp_b
        torch.cuda.empty_cache()
        a_pass += int(ok_a)
        b_pass += int(ok_b)

        ref_ms = time_cuda_callable(ref_fn, inp, torch, warmup=2, iters=5, flush_buf=flush_buf)
        a1 = time_cuda_callable(fn_a, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        b1 = time_cuda_callable(fn_b, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        b2 = time_cuda_callable(fn_b, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
        a2 = time_cuda_callable(fn_a, inp, torch, warmup=args.warmup, iters=args.iters, flush_buf=flush_buf)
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
        "task_id": task_pack.spec.task_id,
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
