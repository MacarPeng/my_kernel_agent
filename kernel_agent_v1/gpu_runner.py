"""Unified, task-agnostic single-GPU evaluator and NCU runner for any TaskPack & HardwarePack.

Invoked by RealSingleGpuBackend as:
    python3 -m kernel_agent_v1.gpu_runner --inputs inputs.json --output output.json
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
from kernel_agent_v1.plugins import (
    TaskCorrectnessSpec,
    TaskPack,
    resolve_hardware_pack,
    resolve_task_pack,
)
from kernel_agent_v1.protocol import BudgetConfig


DEFAULT_L2_FLUSH_BYTES = 64 * 1024 * 1024
_CHUNK_ELEMS = 16 * 1024 * 1024  # <= 128 MB peak temp per FP32 comparison slice


def load_python_module(py_path: Path, module_name: str = "candidate_kernel"):
    spec = importlib.util.spec_from_file_location(module_name, str(py_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_reference_target(task_pack: TaskPack) -> Any:
    ref_code = task_pack.definition.get("reference")
    if not isinstance(ref_code, str) or not ref_code.strip():
        raise ValueError(
            f"TaskPack '{task_pack.spec.task_id}' definition.json has no 'reference' implementation"
        )
    ns: dict[str, Any] = {}
    exec(ref_code, ns)  # Trusted frozen task definition reference
    symbol = task_pack.spec.entrypoint_symbol
    if symbol not in ns:
        raise ValueError(
            f"Reference code for '{task_pack.spec.task_id}' does not define '{symbol}'"
        )
    return ns[symbol]


def instantiate_callable(target: Any, row: dict[str, Any]) -> Any:
    """Instantiate a class entrypoint (e.g. nn.Module) with row['init_kwargs'], or return fn directly."""
    if isinstance(target, type):
        init_kwargs = dict(row.get("init_kwargs") or {})
        return target(**init_kwargs)
    return target


def invoke_callable(fn: Any, inp: Any) -> Any:
    if isinstance(inp, dict):
        return fn(**inp)
    if isinstance(inp, (tuple, list)):
        return fn(*inp)
    return fn(inp)


def make_l2_flush_buffer(torch_mod: Any, device: str, flush_bytes: int = DEFAULT_L2_FLUSH_BYTES):
    if flush_bytes > 0 and device.startswith("cuda") and torch_mod.cuda.is_available():
        return torch_mod.empty(flush_bytes // 4, dtype=torch_mod.int32, device=device)
    return None


def time_cuda_callable(
    fn: Any,
    inp: Any,
    torch_mod: Any,
    *,
    warmup: int = 1,
    iters: int = 3,
    flush_buf: Any = None,
) -> float:
    with torch_mod.no_grad():
        for _ in range(warmup):
            _out = invoke_callable(fn, inp)
            del _out
        torch_mod.cuda.synchronize()
        start = torch_mod.cuda.Event(enable_timing=True)
        end = torch_mod.cuda.Event(enable_timing=True)
        times: list[float] = []
        for _ in range(iters):
            if flush_buf is not None:
                flush_buf.zero_()
            start.record()
            _out = invoke_callable(fn, inp)
            end.record()
            torch_mod.cuda.synchronize()
            del _out
            times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _extract_named_arg(inp: Any, arg_name: str, required_args: tuple[str, ...]) -> Any:
    if isinstance(inp, dict):
        return inp.get(arg_name)
    if isinstance(inp, (tuple, list)) and arg_name in required_args:
        idx = required_args.index(arg_name)
        if idx < len(inp):
            return inp[idx]
    return None


def fingerprint_guarded_inputs(
    inp: Any,
    arg_names: tuple[str, ...],
    required_args: tuple[str, ...],
    torch_mod: Any,
) -> dict[str, tuple[float, float, Any]]:
    """Low-VRAM fingerprint for inputs that must not be mutated in place."""
    fps: dict[str, tuple[float, float, Any]] = {}
    if not arg_names:
        return fps
    indices = _extract_named_arg(inp, "initial_state_indices", required_args)
    with torch_mod.no_grad():
        for name in arg_names:
            t = _extract_named_arg(inp, name, required_args)
            if t is None or not isinstance(t, torch_mod.Tensor):
                continue
            s1 = float(t.sum(dtype=torch_mod.float64).item())
            s2 = float(t.abs().sum(dtype=torch_mod.float64).item())
            sample = None
            if (
                name == "initial_state"
                and indices is not None
                and isinstance(indices, torch_mod.Tensor)
            ):
                sample = t[indices.long()].clone()
            fps[name] = (s1, s2, sample)
    return fps


def verify_guarded_inputs_unchanged(
    inp: Any,
    fps: dict[str, tuple[float, float, Any]],
    required_args: tuple[str, ...],
    torch_mod: Any,
) -> tuple[bool, str]:
    if not fps:
        return True, "ok"
    indices = _extract_named_arg(inp, "initial_state_indices", required_args)
    with torch_mod.no_grad():
        for name, (s1, s2, sample) in fps.items():
            t = _extract_named_arg(inp, name, required_args)
            if t is None or not isinstance(t, torch_mod.Tensor):
                continue
            if sample is not None and indices is not None:
                if not bool(torch_mod.equal(t[indices.long()], sample)):
                    return False, f"Candidate mutated '{name}' in place; clone before writing."
            cur_s1 = float(t.sum(dtype=torch_mod.float64).item())
            cur_s2 = float(t.abs().sum(dtype=torch_mod.float64).item())
            if (
                abs(cur_s1 - s1) > 1e-6 * max(1.0, abs(s1))
                or abs(cur_s2 - s2) > 1e-6 * max(1.0, abs(s2))
            ):
                return False, f"Candidate mutated '{name}' in place; clone before writing."
    return True, "ok"


def _compare_tensors_chunked(
    ct: Any,
    rt: Any,
    label: str,
    correctness: TaskCorrectnessSpec,
    torch_mod: Any,
) -> tuple[bool, str]:
    if not isinstance(ct, torch_mod.Tensor):
        return False, f"Output '{label}' is not a torch.Tensor ({type(ct).__name__})"
    if tuple(ct.shape) != tuple(rt.shape):
        return False, f"Output '{label}' shape {tuple(ct.shape)} != expected {tuple(rt.shape)}"
    if correctness.check_dtype and ct.dtype != rt.dtype:
        return False, f"Output '{label}' dtype {ct.dtype} != expected {rt.dtype}"

    is_fp32 = rt.dtype in (torch_mod.float32, torch_mod.float64)
    rtol = correctness.fp32_rtol if (is_fp32 and correctness.fp32_rtol is not None) else correctness.rtol
    atol = correctness.fp32_atol if (is_fp32 and correctness.fp32_atol is not None) else correctness.atol

    ct_flat = ct.reshape(-1)
    rt_flat = rt.reshape(-1)
    total = int(ct_flat.numel())
    with torch_mod.no_grad():
        for start in range(0, total, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, total)
            cs = ct_flat[start:end]
            rs = rt_flat[start:end]
            if not cs.is_floating_point() and not rs.is_floating_point():
                if not bool(torch_mod.equal(cs, rs)):
                    return False, f"Output '{label}' integer/bool mismatch"
                continue
            cs_f = cs if cs.dtype == torch_mod.float32 else cs.float()
            if not bool(torch_mod.isfinite(cs_f).all()):
                return False, f"Output '{label}' contains NaN or Inf"
            rs_f = rs if rs.dtype == torch_mod.float32 else rs.float()
            if not bool(torch_mod.allclose(cs_f, rs_f, atol=atol, rtol=rtol)):
                diff = float((cs_f - rs_f).abs().max().item())
                return (
                    False,
                    f"Output '{label}' numerical mismatch (max_abs_diff={diff:.4e}, rtol={rtol}, atol={atol})",
                )
    return True, "ok"


def check_outputs_generic(
    cand_out: Any,
    ref_out: Any,
    correctness: TaskCorrectnessSpec,
    torch_mod: Any,
    label: str = "output",
) -> tuple[bool, str]:
    """Generic recursive output checker supporting Tensor, dict, tuple/list, scalars, and None."""
    if ref_out is None:
        return (cand_out is None), "ok" if cand_out is None else f"Expected None for '{label}'"
    if isinstance(ref_out, torch_mod.Tensor):
        return _compare_tensors_chunked(cand_out, ref_out, label, correctness, torch_mod)
    if isinstance(ref_out, dict):
        if not isinstance(cand_out, dict):
            return False, f"Expected dict for '{label}' with keys {sorted(ref_out)}, got {type(cand_out).__name__}"
        for k, rv in ref_out.items():
            if k not in cand_out:
                return False, f"Missing output key '{k}' in returned dict"
            ok, msg = check_outputs_generic(cand_out[k], rv, correctness, torch_mod, label=str(k))
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(ref_out, (tuple, list)):
        if not isinstance(cand_out, (tuple, list)) or len(cand_out) != len(ref_out):
            return False, f"Output '{label}' sequence length mismatch"
        for idx, (cv, rv) in enumerate(zip(cand_out, ref_out)):
            ok, msg = check_outputs_generic(cv, rv, correctness, torch_mod, label=f"{label}[{idx}]")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(ref_out, (int, float)) and not isinstance(ref_out, bool):
        if not isinstance(cand_out, (int, float)) or isinstance(cand_out, bool):
            return False, f"Output '{label}' expected numeric scalar, got {type(cand_out).__name__}"
        if not math.isfinite(float(cand_out)):
            return False, f"Output '{label}' is non-finite ({cand_out})"
        if not math.isclose(float(cand_out), float(ref_out), rel_tol=correctness.rtol, abs_tol=correctness.atol):
            return False, f"Output '{label}' scalar mismatch: {cand_out} vs {ref_out}"
        return True, "ok"
    ok = cand_out == ref_out
    return ok, "ok" if ok else f"Output '{label}' mismatch: {cand_out!r} != {ref_out!r}"


def _check_outputs(task_pack: TaskPack, cand_out: Any, ref_out: Any, torch_mod: Any) -> tuple[bool, str]:
    custom = task_pack.check_correctness(cand_out, ref_out, torch_mod)
    if custom is not None:
        return custom
    return check_outputs_generic(cand_out, ref_out, task_pack.spec.correctness, torch_mod)


def _candidate_failure(status: str, stage: str, error: str, workload_id: str | None = None) -> dict[str, Any]:
    return {
        "candidate_failure": status,
        "failure_stage": stage,
        "error": error,
        "workload_id": workload_id,
    }


def _is_triton_compile_error(exc: Exception) -> bool:
    return any(cls.__module__.startswith("triton.compiler.") for cls in type(exc).__mro__)


def _resolve_packs(inputs: dict[str, Any]) -> tuple[TaskPack, int]:
    task_spec = inputs.get("task_pack") or inputs.get("task_id")
    if not task_spec:
        raise ValueError("gpu_runner requires 'task_pack' (pack id or directory path) in inputs.json")
    task_pack = resolve_task_pack(task_spec)
    flush_bytes = DEFAULT_L2_FLUSH_BYTES
    hw_spec = inputs.get("hardware_pack")
    if hw_spec:
        try:
            hw_pack = resolve_hardware_pack(hw_spec, fallback_generic=True)
            flush_bytes = hw_pack.l2_flush_bytes
        except Exception:
            pass
    if not task_pack.spec.evaluation.flush_l2_cache:
        flush_bytes = 0
    return task_pack, flush_bytes


def _run_benchmark_block(inputs: dict[str, Any], torch_mod: Any) -> dict[str, Any]:
    task_pack, flush_bytes = _resolve_packs(inputs)
    rows = task_pack.load_workloads()
    blocks = task_pack.load_workblocks()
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
    flush_buf = make_l2_flush_buffer(torch_mod, device, flush_bytes) if flush_bytes > 0 else None

    ref_target = build_reference_target(task_pack)
    ev_spec = task_pack.spec.evaluation
    baseline_mode = str(
        inputs.get("timing_baseline")
        or (ev_spec.default_timing_baseline if cuda_ok else "reference")
    )
    baseline_target, baseline_name = task_pack.build_timing_baseline(
        baseline_mode, ref_target, torch_mod, cuda_ok
    )

    cand_path = Path(inputs["candidate_path"])
    try:
        cand_mod = load_python_module(cand_path, "cand_kernel")
        cand_target = getattr(cand_mod, task_pack.spec.entrypoint_symbol)
    except Exception:
        return _candidate_failure("compile_failed", "load", traceback.format_exc())

    max_cases = int(inputs.get("max_cases", 0))
    eval_uuids = uuids[:max_cases] if max_cases > 0 else uuids

    cases: list[dict[str, Any]] = []
    extra_checked = False
    for uid in eval_uuids:
        row = by_uuid[uid]
        inp = task_pack.make_inputs(row, torch_mod, device)
        ref_fn = instantiate_callable(ref_target, row)
        base_fn = instantiate_callable(baseline_target, row)

        try:
            with torch_mod.no_grad():
                ref_out = invoke_callable(ref_fn, inp)
            cand_fn = instantiate_callable(cand_target, row)
            fps = fingerprint_guarded_inputs(
                inp,
                task_pack.spec.correctness.forbid_inplace_args,
                task_pack.spec.interface.required_args,
                torch_mod,
            )
            with torch_mod.no_grad():
                cand_out = invoke_callable(cand_fn, inp)
            unchanged, mut_msg = verify_guarded_inputs_unchanged(
                inp, fps, task_pack.spec.interface.required_args, torch_mod
            )
            del fps
            if not unchanged:
                return _candidate_failure("numerical_failed", "in_place_mutation", mut_msg, uid)

            ok, msg = _check_outputs(task_pack, cand_out, ref_out, torch_mod)
            del cand_out, ref_out
            if cuda_ok:
                torch_mod.cuda.empty_cache()
            if not ok:
                return _candidate_failure("numerical_failed", "correctness", msg, uid)

            if not extra_checked:
                ex_ok, ex_msg = task_pack.extra_correctness_check(cand_fn, ref_fn, torch_mod, device)
                if not ex_ok:
                    return _candidate_failure("numerical_failed", "extra_correctness", ex_msg, uid)
                extra_checked = True

            if cuda_ok:
                base_ms = time_cuda_callable(
                    base_fn,
                    inp,
                    torch_mod,
                    warmup=ev_spec.warmup_iters,
                    iters=ev_spec.bench_iters,
                    flush_buf=flush_buf,
                )
                cand_ms = time_cuda_callable(
                    cand_fn,
                    inp,
                    torch_mod,
                    warmup=ev_spec.warmup_iters,
                    iters=ev_spec.bench_iters,
                    flush_buf=flush_buf,
                )
            else:
                base_ms = 1.0
                cand_ms = 1.0
        except Exception as exc:
            is_compile = _is_triton_compile_error(exc)
            return _candidate_failure(
                "compile_failed" if is_compile else "candidate_failed",
                "compile" if is_compile else "execution",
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
                "protocol": task_pack.spec.protocol_name,
                "device_id": inputs.get("device_id", device_name),
                "attempt_id": attempt_id,
            }
        )

    return {
        "block_id": block_id,
        "version_id": inputs.get("version_id"),
        "artifact_id": inputs.get("artifact_id"),
        "protocol": task_pack.spec.protocol_name,
        "timing_baseline": baseline_name,
        "device_id": inputs.get("device_id", device_name),
        "attempt_id": attempt_id,
        "cases": cases,
    }


def run_ncu_probe(task_pack_spec: str, candidate_path: str, workload_id: str | None = None) -> None:
    """Target probe executed under `ncu --profile-from-start off` for any TaskPack."""
    import torch

    task_pack = resolve_task_pack(task_pack_spec)
    rows = task_pack.load_workloads()
    row = rows[0] if workload_id is None else next(r for r in rows if r["uuid"] == workload_id)
    inp = task_pack.make_inputs(row, torch, "cuda:0")
    mod = load_python_module(Path(candidate_path), "ncu_cand")
    target = getattr(mod, task_pack.spec.entrypoint_symbol)
    fn = instantiate_callable(target, row)
    with torch.no_grad():
        invoke_callable(fn, inp)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        invoke_callable(fn, inp)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


def _run_ncu_capture(inputs: dict[str, Any]) -> dict[str, Any]:
    task_pack, _ = _resolve_packs(inputs)
    cand_path = Path(inputs["candidate_path"])
    probe_code = (
        "from kernel_agent_v1.gpu_runner import run_ncu_probe; "
        f"run_ncu_probe({str(task_pack.source_dir)!r}, {str(cand_path)!r}, {inputs.get('workload_id')!r})"
    )
    timeout_s = float(inputs.get("timeout_s", BudgetConfig.default_job_timeout_s))
    return run_bounded_ncu_capture(
        probe_code,
        cand_path,
        timeout_s=timeout_s,
        version_id=inputs.get("version_id"),
        artifact_id=inputs.get("artifact_id"),
    )


def _run_abba_retest(inputs: dict[str, Any], torch_mod: Any) -> dict[str, Any]:
    task_pack, flush_bytes = _resolve_packs(inputs)
    rows = task_pack.load_workloads()
    cuda_ok = bool(torch_mod.cuda.is_available())
    device = "cuda:0" if cuda_ok else "cpu"
    device_name = f"{torch_mod.cuda.get_device_name(0)}:0" if cuda_ok else "cpu:0"
    flush_buf = make_l2_flush_buffer(torch_mod, device, flush_bytes) if flush_bytes > 0 else None

    ref_target = build_reference_target(task_pack)
    ev_spec = task_pack.spec.evaluation
    baseline_mode = str(
        inputs.get("timing_baseline")
        or (ev_spec.default_timing_baseline if cuda_ok else "reference")
    )
    baseline_target, baseline_name = task_pack.build_timing_baseline(
        baseline_mode, ref_target, torch_mod, cuda_ok
    )
    symbol = task_pack.spec.entrypoint_symbol
    cand_target = getattr(load_python_module(Path(inputs["candidate_path"]), "abba_cand"), symbol)
    inc_path = inputs.get("incumbent_path")
    if not inc_path and inputs.get("incumbent_version_id") != "V0":
        raise ValueError(f"ABBA incumbent path missing for {inputs.get('incumbent_version_id')}")
    inc_target = (
        getattr(load_python_module(Path(inc_path), "abba_inc"), symbol)
        if inc_path
        else baseline_target
    )

    extra_checked = False
    paired_cases: list[dict[str, Any]] = []
    for row in rows:
        inp = task_pack.make_inputs(row, torch_mod, device)
        ref_fn = instantiate_callable(ref_target, row)
        cand_fn = instantiate_callable(cand_target, row)
        inc_fn = instantiate_callable(inc_target, row)
        if not extra_checked:
            ex_ok, ex_msg = task_pack.extra_correctness_check(cand_fn, ref_fn, torch_mod, device)
            if not ex_ok:
                return _candidate_failure("numerical_failed", "extra_correctness", ex_msg)
            extra_checked = True
        with torch_mod.no_grad():
            ref_out = invoke_callable(ref_fn, inp)
            cand_out = invoke_callable(cand_fn, inp)
        ok, _ = _check_outputs(task_pack, cand_out, ref_out, torch_mod)
        del cand_out, ref_out
        if cuda_ok:
            torch_mod.cuda.empty_cache()
            a1 = time_cuda_callable(
                inc_fn, inp, torch_mod,
                warmup=ev_spec.abba_warmup_iters, iters=ev_spec.abba_iters, flush_buf=flush_buf,
            )
            b1 = time_cuda_callable(
                cand_fn, inp, torch_mod,
                warmup=ev_spec.abba_warmup_iters, iters=ev_spec.abba_iters, flush_buf=flush_buf,
            )
            b2 = time_cuda_callable(
                cand_fn, inp, torch_mod,
                warmup=ev_spec.abba_warmup_iters, iters=ev_spec.abba_iters, flush_buf=flush_buf,
            )
            a2 = time_cuda_callable(
                inc_fn, inp, torch_mod,
                warmup=ev_spec.abba_warmup_iters, iters=ev_spec.abba_iters, flush_buf=flush_buf,
            )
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
        "protocol": task_pack.spec.protocol_name,
        "timing_baseline": baseline_name,
        "device_id": inputs.get("device_id", device_name),
        "paired_cases": paired_cases,
    }


def _run_final_eval(inputs: dict[str, Any], torch_mod: Any) -> dict[str, Any]:
    task_pack, flush_bytes = _resolve_packs(inputs)
    rows = task_pack.load_workloads()
    cuda_ok = bool(torch_mod.cuda.is_available())
    device = "cuda:0" if cuda_ok else "cpu"
    device_name = f"{torch_mod.cuda.get_device_name(0)}:0" if cuda_ok else "cpu:0"
    flush_buf = make_l2_flush_buffer(torch_mod, device, flush_bytes) if flush_bytes > 0 else None

    ref_target = build_reference_target(task_pack)
    ev_spec = task_pack.spec.evaluation
    baseline_mode = str(
        inputs.get("timing_baseline")
        or (ev_spec.default_timing_baseline if cuda_ok else "reference")
    )
    baseline_target, baseline_name = task_pack.build_timing_baseline(
        baseline_mode, ref_target, torch_mod, cuda_ok
    )
    symbol = task_pack.spec.entrypoint_symbol
    cand_target = getattr(load_python_module(Path(inputs["candidate_path"]), "final_cand"), symbol)

    extra_checked = False
    cases: list[dict[str, Any]] = []
    ratios: list[float] = []
    for row in rows:
        inp = task_pack.make_inputs(row, torch_mod, device)
        ref_fn = instantiate_callable(ref_target, row)
        base_fn = instantiate_callable(baseline_target, row)
        cand_fn = instantiate_callable(cand_target, row)
        if not extra_checked:
            ex_ok, ex_msg = task_pack.extra_correctness_check(cand_fn, ref_fn, torch_mod, device)
            if not ex_ok:
                return _candidate_failure("numerical_failed", "extra_correctness", ex_msg)
            extra_checked = True
        with torch_mod.no_grad():
            ref_out = invoke_callable(ref_fn, inp)
            cand_out = invoke_callable(cand_fn, inp)
        ok, _ = _check_outputs(task_pack, cand_out, ref_out, torch_mod)
        del cand_out, ref_out
        if cuda_ok:
            torch_mod.cuda.empty_cache()
            base_ms = time_cuda_callable(
                base_fn, inp, torch_mod,
                warmup=ev_spec.final_warmup_iters, iters=ev_spec.final_iters, flush_buf=flush_buf,
            )
            cand_ms = time_cuda_callable(
                cand_fn, inp, torch_mod,
                warmup=ev_spec.final_warmup_iters, iters=ev_spec.final_iters, flush_buf=flush_buf,
            )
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
        "protocol": task_pack.spec.protocol_name,
        "timing_baseline": baseline_name,
        "device_id": inputs.get("device_id", device_name),
        "geomean_speedup": geomean,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified single-GPU TaskPack evaluator runner")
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
        import torch  # Imported lazily so CPU-only hosts don't require torch at import time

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
