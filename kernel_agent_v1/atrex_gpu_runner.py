"""Real single-GPU runner for Atrex-Bench `chunk_gated_delta_rule_state` TaskPack.

Invoked by RealSingleGpuBackend as:
    python3 -m kernel_agent_v1.atrex_gpu_runner --inputs inputs.json --output output.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback
from typing import Any

from kernel_agent_v1.ncu import parse_ncu_report_payload, run_bounded_ncu_capture
from kernel_agent_v1.plugins import resolve_task_pack
from kernel_agent_v1.protocol import BudgetConfig


PROTOCOL_NAME = "atrex-gdn-state-v1"
TASK_PACK_ID = "atrex-gdn-state"
L2_FLUSH_BYTES = 64 * 1024 * 1024  # 64 MB > NVIDIA L4 48 MB L2 cache


def _load_python_module(py_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_reference_model_cls(defn: dict[str, Any]):
    ns: dict[str, Any] = {}
    exec(defn["reference"], ns)  # Trusted frozen atrex-bench reference.py
    return ns["Model"]


def _make_deterministic_atrex_inputs(
    row: dict[str, Any], torch_mod, device: str
) -> dict[str, Any]:
    """Synthesize deterministic inputs matching atrex-bench/data/chunk_gated_delta_rule_state/input.py."""
    kw = row["input_kwargs"]
    batch_size = int(kw["batch_size"])
    token_count = int(kw["token_count"])
    num_k_heads = int(kw["num_k_heads"])
    num_v_heads = int(kw["num_v_heads"])
    key_dim = int(kw["key_dim"])
    value_dim = int(kw["value_dim"])
    state_count = int(kw["state_count"])

    seed = int(row.get("shape_id", 0)) * 1009 + 42
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(seed)

    k = (
        torch_mod.randn((batch_size, token_count, num_k_heads, key_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    w = (
        torch_mod.randn((batch_size, token_count, num_v_heads, key_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    u = (
        torch_mod.randn((batch_size, token_count, num_v_heads, value_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    g = -torch_mod.rand((batch_size, token_count, num_v_heads), generator=gen, dtype=torch_mod.float32).to(
        device=device
    )
    initial_state = (
        torch_mod.randn((state_count, num_v_heads, key_dim, value_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device)
    initial_state_indices = (
        torch_mod.arange(batch_size, dtype=torch_mod.int32, device=device) % state_count
    )
    return {
        "k": k,
        "w": w,
        "u": u,
        "g": g,
        "initial_state": initial_state,
        "initial_state_indices": initial_state_indices,
    }


def _clone_inputs(inp: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if hasattr(v, "clone") else v) for k, v in inp.items()}


def _make_l2_flush_buffer(torch_mod, device: str):
    if device.startswith("cuda") and torch_mod.cuda.is_available():
        return torch_mod.empty(L2_FLUSH_BYTES // 4, dtype=torch_mod.int32, device=device)
    return None


def _time_cuda_model(
    model,
    inp: dict[str, Any],
    torch_mod,
    *,
    warmup: int = 2,
    iters: int = 5,
    flush_buf=None,
) -> float:
    with torch_mod.no_grad():
        for _ in range(warmup):
            _out = model(**inp)
            del _out
        torch_mod.cuda.synchronize()
        start = torch_mod.cuda.Event(enable_timing=True)
        end = torch_mod.cuda.Event(enable_timing=True)
        times: list[float] = []
        for _ in range(iters):
            if flush_buf is not None:
                flush_buf.zero_()
            start.record()
            _out = model(**inp)
            end.record()
            torch_mod.cuda.synchronize()
            del _out
            times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _fingerprint_initial_state(state_tensor, indices_tensor, torch_mod) -> tuple[float, float, Any]:
    """Low-VRAM fingerprint to catch in-place mutation of initial_state without cloning multi-GB pools."""
    with torch_mod.no_grad():
        s1 = float(state_tensor.sum(dtype=torch_mod.float64).item())
        s2 = float(state_tensor.abs().sum(dtype=torch_mod.float64).item())
        indexed = state_tensor[indices_tensor.long()].clone()
    return s1, s2, indexed


def _initial_state_unchanged(state_tensor, indices_tensor, fp: tuple[float, float, Any], torch_mod) -> bool:
    s1, s2, indexed = fp
    with torch_mod.no_grad():
        if not bool(torch_mod.equal(state_tensor[indices_tensor.long()], indexed)):
            return False
        cur_s1 = float(state_tensor.sum(dtype=torch_mod.float64).item())
        cur_s2 = float(state_tensor.abs().sum(dtype=torch_mod.float64).item())
    return abs(cur_s1 - s1) <= 1e-6 * max(1.0, abs(s1)) and abs(cur_s2 - s2) <= 1e-6 * max(1.0, abs(s2))


def _check_outputs(cand_out: Any, ref_out: dict[str, Any], torch_mod) -> tuple[bool, str]:
    if not isinstance(cand_out, dict):
        return False, f"Expected dict output with keys {sorted(ref_out)}, got {type(cand_out).__name__}"
    expected_keys = ("h", "v_new", "final_state")
    chunk_elems = 16 * 1024 * 1024  # <= 128 MB peak temp per slice in FP32
    with torch_mod.no_grad():
        for key in expected_keys:
            if key not in cand_out:
                return False, f"Missing output key '{key}' in returned dict"
            ct = cand_out[key]
            rt = ref_out[key]
            if not isinstance(ct, torch_mod.Tensor):
                return False, f"Output '{key}' is not a torch.Tensor ({type(ct).__name__})"
            if tuple(ct.shape) != tuple(rt.shape):
                return False, f"Output '{key}' shape {tuple(ct.shape)} != expected {tuple(rt.shape)}"
            if ct.dtype != rt.dtype:
                return False, f"Output '{key}' dtype {ct.dtype} != expected {rt.dtype}"
            tol = 1e-2 if rt.dtype == torch_mod.float32 else 2e-2
            ct_flat = ct.reshape(-1)
            rt_flat = rt.reshape(-1)
            total = int(ct_flat.numel())
            for start in range(0, total, chunk_elems):
                end = min(start + chunk_elems, total)
                cs = ct_flat[start:end]
                rs = rt_flat[start:end]
                cs_f = cs if cs.dtype == torch_mod.float32 else cs.float()
                if not bool(torch_mod.isfinite(cs_f).all()):
                    return False, f"Output '{key}' contains NaN or Inf"
                rs_f = rs if rs.dtype == torch_mod.float32 else rs.float()
                if not bool(torch_mod.allclose(cs_f, rs_f, atol=tol, rtol=tol)):
                    diff = float((cs_f - rs_f).abs().max().item())
                    return False, f"Output '{key}' numerical mismatch (max_abs_diff={diff:.4e}, tol={tol})"
    return True, "ok"


def _candidate_failure(status: str, stage: str, error: str, workload_id: str | None = None):
    return {
        "candidate_failure": status,
        "failure_stage": stage,
        "error": error,
        "workload_id": workload_id,
    }


def _load_task_assets():
    task_pack = resolve_task_pack(TASK_PACK_ID)
    rows = task_pack.load_workloads()
    blocks = task_pack.load_workblocks()
    return task_pack, rows, blocks


def _run_benchmark_block(inputs: dict[str, Any], torch_mod) -> dict[str, Any]:
    task_pack, rows, blocks = _load_task_assets()
    by_uuid = {r["uuid"]: r for r in rows}

    block_id = str(inputs.get("block_id", "W1"))
    attempt_id = inputs["attempt_id"]
    uuids = blocks[block_id]
    if inputs.get("kind") == "probe" and inputs.get("workload_id"):
        workload_id = inputs["workload_id"]
        if workload_id not in uuids:
            raise ValueError(f"Probe workload {workload_id} outside {block_id}")
        uuids = (workload_id,)

    cuda_ok = bool(torch_mod.cuda.is_available())
    device = "cuda:0" if cuda_ok else "cpu"
    device_name = f"{torch_mod.cuda.get_device_name(0)}:0" if cuda_ok else "cpu:0"
    flush_buf = _make_l2_flush_buffer(torch_mod, device)

    ref_cls = _build_reference_model_cls(task_pack.definition)
    cand_path = Path(inputs["candidate_path"])
    try:
        cand_mod = _load_python_module(cand_path, "atrex_cand_kernel")
        cand_cls = cand_mod.Model
    except Exception:
        return _candidate_failure("compile_failed", "load", traceback.format_exc())

    max_cases = int(inputs.get("max_cases", 0))
    eval_uuids = uuids[:max_cases] if max_cases > 0 else uuids

    cases: list[dict[str, Any]] = []
    for uid in eval_uuids:
        row = by_uuid[uid]
        init_kwargs = dict(row.get("init_kwargs") or {})
        inp = _make_deterministic_atrex_inputs(row, torch_mod, device)
        ref_model = ref_cls(**init_kwargs)
        with torch_mod.no_grad():
            ref_out = ref_model(**inp)

        try:
            cand_model = cand_cls(**init_kwargs)
            state_fp = _fingerprint_initial_state(
                inp["initial_state"], inp["initial_state_indices"], torch_mod
            )
            with torch_mod.no_grad():
                cand_out = cand_model(**inp)
            if not _initial_state_unchanged(
                inp["initial_state"], inp["initial_state_indices"], state_fp, torch_mod
            ):
                return _candidate_failure(
                    "numerical_failed",
                    "in_place_mutation",
                    "Candidate mutated initial_state in place; clone before writing final_state.",
                    uid,
                )
            del state_fp
            ok, msg = _check_outputs(cand_out, ref_out, torch_mod)
            del cand_out, ref_out
            if cuda_ok:
                torch_mod.cuda.empty_cache()
            if not ok:
                return _candidate_failure("numerical_failed", "correctness", msg, uid)
            base_ms = (
                _time_cuda_model(ref_model, inp, torch_mod, warmup=1, iters=3, flush_buf=flush_buf)
                if cuda_ok
                else 1.0
            )
            cand_ms = (
                _time_cuda_model(cand_model, inp, torch_mod, warmup=2, iters=5, flush_buf=flush_buf)
                if cuda_ok
                else 1.0
            )
        except Exception as exc:
            is_compile_error = any(
                cls.__module__.startswith("triton.compiler.") for cls in type(exc).__mro__
            )
            return _candidate_failure(
                "compile_failed" if is_compile_error else "candidate_failed",
                "compile" if is_compile_error else "execution",
                traceback.format_exc(),
                uid,
            )
        finally:
            del inp
            if cuda_ok:
                torch_mod.cuda.empty_cache()

        cases.append(
            {
                "uuid": uid,
                "correct": True,
                "candidate_ms": cand_ms,
                "baseline_ms": base_ms,
                "artifact_id": inputs.get("artifact_id"),
                "version_id": inputs.get("version_id"),
                "protocol": PROTOCOL_NAME,
                "device_id": inputs.get("device_id", device_name),
                "attempt_id": attempt_id,
            }
        )

    return {
        "block_id": block_id,
        "version_id": inputs.get("version_id"),
        "artifact_id": inputs.get("artifact_id"),
        "protocol": PROTOCOL_NAME,
        "timing_baseline": "reference",
        "device_id": inputs.get("device_id", device_name),
        "attempt_id": attempt_id,
        "cases": cases,
    }


def _run_ncu_capture(inputs: dict[str, Any]) -> dict[str, Any]:
    cand_path = Path(inputs["candidate_path"])
    probe_code = (
        f"import torch; from pathlib import Path; "
        f"from kernel_agent_v1.atrex_gpu_runner import _load_python_module, _make_deterministic_atrex_inputs, _load_task_assets; "
        f"_, rows, _ = _load_task_assets(); "
        f"uid = {inputs.get('workload_id')!r}; "
        f"row = rows[0] if uid is None else next(r for r in rows if r['uuid'] == uid); "
        f"inp = _make_deterministic_atrex_inputs(row, torch, 'cuda:0'); "
        f"mod = _load_python_module(Path({str(cand_path)!r}), 'ncu_atrex_cand'); "
        f"m = mod.Model(**row.get('init_kwargs', {{}})); "
        f"m(**inp); torch.cuda.synchronize(); "
        f"torch.cuda.cudart().cudaProfilerStart(); m(**inp); "
        f"torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()"
    )
    timeout_s = float(inputs.get("timeout_s", BudgetConfig.default_job_timeout_s))
    return run_bounded_ncu_capture(
        probe_code,
        cand_path,
        timeout_s=timeout_s,
        version_id=inputs.get("version_id"),
        artifact_id=inputs.get("artifact_id"),
    )


def _run_abba_retest(inputs: dict[str, Any], torch_mod) -> dict[str, Any]:
    task_pack, rows, _ = _load_task_assets()
    cuda_ok = bool(torch_mod.cuda.is_available())
    device = "cuda:0" if cuda_ok else "cpu"
    device_name = f"{torch_mod.cuda.get_device_name(0)}:0" if cuda_ok else "cpu:0"
    flush_buf = _make_l2_flush_buffer(torch_mod, device)

    ref_cls = _build_reference_model_cls(task_pack.definition)
    cand_cls = _load_python_module(Path(inputs["candidate_path"]), "abba_atrex_cand").Model
    inc_path = inputs.get("incumbent_path")
    if not inc_path and inputs.get("incumbent_version_id") != "V0":
        raise ValueError(f"ABBA incumbent path missing for {inputs.get('incumbent_version_id')}")
    inc_cls = (
        _load_python_module(Path(inc_path), "abba_atrex_inc").Model if inc_path else ref_cls
    )

    paired_cases: list[dict[str, Any]] = []
    for row in rows:
        init_kwargs = dict(row.get("init_kwargs") or {})
        inp = _make_deterministic_atrex_inputs(row, torch_mod, device)
        ref_model = ref_cls(**init_kwargs)
        cand_model = cand_cls(**init_kwargs)
        inc_model = inc_cls(**init_kwargs)
        with torch_mod.no_grad():
            ref_out = ref_model(**inp)
            cand_out = cand_model(**inp)
        ok, _ = _check_outputs(cand_out, ref_out, torch_mod)
        del cand_out, ref_out
        if cuda_ok:
            torch_mod.cuda.empty_cache()
        if cuda_ok:
            a1 = _time_cuda_model(inc_model, inp, torch_mod, warmup=2, iters=5, flush_buf=flush_buf)
            b1 = _time_cuda_model(cand_model, inp, torch_mod, warmup=2, iters=5, flush_buf=flush_buf)
            b2 = _time_cuda_model(cand_model, inp, torch_mod, warmup=2, iters=5, flush_buf=flush_buf)
            a2 = _time_cuda_model(inc_model, inp, torch_mod, warmup=2, iters=5, flush_buf=flush_buf)
        else:
            a1 = b1 = b2 = a2 = 1.0
        del inp
        if cuda_ok:
            torch_mod.cuda.empty_cache()
        paired_cases.append(
            {
                "uuid": row["uuid"],
                "correct": ok,
                "a1_ms": a1,
                "b1_ms": b1,
                "b2_ms": b2,
                "a2_ms": a2,
            }
        )

    return {
        "incumbent_version_id": inputs.get("incumbent_version_id"),
        "incumbent_artifact_id": inputs.get("incumbent_artifact_id"),
        "candidate_version_id": inputs.get("version_id"),
        "candidate_artifact_id": inputs.get("artifact_id"),
        "protocol": PROTOCOL_NAME,
        "timing_baseline": "reference",
        "device_id": inputs.get("device_id", device_name),
        "paired_cases": paired_cases,
    }


def _run_final_eval(inputs: dict[str, Any], torch_mod) -> dict[str, Any]:
    task_pack, rows, _ = _load_task_assets()
    cuda_ok = bool(torch_mod.cuda.is_available())
    device = "cuda:0" if cuda_ok else "cpu"
    device_name = f"{torch_mod.cuda.get_device_name(0)}:0" if cuda_ok else "cpu:0"
    flush_buf = _make_l2_flush_buffer(torch_mod, device)

    ref_cls = _build_reference_model_cls(task_pack.definition)
    cand_cls = _load_python_module(Path(inputs["candidate_path"]), "final_atrex_cand").Model

    cases: list[dict[str, Any]] = []
    ratios: list[float] = []
    for row in rows:
        init_kwargs = dict(row.get("init_kwargs") or {})
        inp = _make_deterministic_atrex_inputs(row, torch_mod, device)
        ref_model = ref_cls(**init_kwargs)
        cand_model = cand_cls(**init_kwargs)
        with torch_mod.no_grad():
            ref_out = ref_model(**inp)
            cand_out = cand_model(**inp)
        ok, _ = _check_outputs(cand_out, ref_out, torch_mod)
        del cand_out, ref_out
        if cuda_ok:
            torch_mod.cuda.empty_cache()
        if cuda_ok:
            base_ms = _time_cuda_model(ref_model, inp, torch_mod, warmup=3, iters=10, flush_buf=flush_buf)
            cand_ms = _time_cuda_model(cand_model, inp, torch_mod, warmup=3, iters=10, flush_buf=flush_buf)
        else:
            base_ms = cand_ms = 1.0
        del inp
        if cuda_ok:
            torch_mod.cuda.empty_cache()
        ratios.append(base_ms / max(cand_ms, 1e-9))
        cases.append(
            {
                "uuid": row["uuid"],
                "correct": ok,
                "candidate_ms": cand_ms,
                "baseline_ms": base_ms,
            }
        )

    geomean = math.exp(sum(math.log(max(r, 1e-9)) for r in ratios) / max(len(ratios), 1))
    return {
        "final_block_id": inputs.get("block_id", "F1"),
        "version_id": inputs.get("version_id"),
        "artifact_id": inputs.get("artifact_id"),
        "protocol": PROTOCOL_NAME,
        "timing_baseline": "reference",
        "device_id": inputs.get("device_id", device_name),
        "geomean_speedup": geomean,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real single-GPU Atrex GDN State evaluator runner")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    inp = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    kind = str(inp.get("kind", "benchmark_block"))

    if kind == "ncu_capture":
        out = _run_ncu_capture(inp)
    elif kind == "ncu_parse":
        out = parse_ncu_report_payload(inp["raw_ncu_report"])
    else:
        import torch

        if kind == "abba_retest":
            out = _run_abba_retest(inp, torch)
        elif kind == "final_eval":
            out = _run_final_eval(inp, torch)
        else:
            out = _run_benchmark_block(inp, torch)

    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
