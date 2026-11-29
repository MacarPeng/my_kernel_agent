"""Shared NVIDIA Nsight Compute (NCU) bounded capture and structured parsing utilities."""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


# Rich, strictly bounded SM80/SM89/SM90 NCU metric set (never --set full).
NCU_PRIMARY_METRICS: tuple[str, ...] = (
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "smsp__sass_lmem_bytes_per_thread.sum",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "launch__block_size",
    "launch__grid_size",
    "smsp__warps_issue_stalled_long_scoreboard_per_issue_active.pct",
    "smsp__warps_issue_stalled_short_scoreboard_per_issue_active.pct",
    "smsp__warps_issue_stalled_barrier_per_issue_active.pct",
    "smsp__warps_issue_stalled_math_pipe_throttle_per_issue_active.pct",
)

# Portable minimal fallback if a specific NCU build rejects stall/launch suffixes.
NCU_FALLBACK_METRICS: tuple[str, ...] = (
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "smsp__sass_lmem_bytes_per_thread.sum",
)

_STALL_METRIC_LABELS: dict[str, str] = {
    "smsp__warps_issue_stalled_long_scoreboard_per_issue_active.pct": "long_scoreboard_global_mem",
    "smsp__warps_issue_stalled_short_scoreboard_per_issue_active.pct": "short_scoreboard_smem_sfu",
    "smsp__warps_issue_stalled_barrier_per_issue_active.pct": "barrier_sync",
    "smsp__warps_issue_stalled_math_pipe_throttle_per_issue_active.pct": "math_pipe_throttle",
}


def discover_triton_kernels(source_path: Path) -> list[str]:
    """Return all top-level @triton.jit function names defined in a Python candidate file."""
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    names: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "triton"
                and target.attr == "jit"
            ):
                names.append(node.name)
                break
            if isinstance(target, ast.Name) and target.id == "jit":
                names.append(node.name)
                break
    return names


def _to_microseconds(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("ns", "nsecond", "nanosecond", "nanoseconds"):
        return value / 1000.0
    if u in ("ms", "msecond", "millisecond", "milliseconds"):
        return value * 1000.0
    if u in ("s", "second", "seconds"):
        return value * 1_000_000.0
    return value


def _to_bytes(value: float, unit: str) -> float:
    u = unit.strip().lower()
    if u in ("kbyte", "kb", "kib", "kilobyte", "kilobytes"):
        return value * 1024.0
    if u in ("mbyte", "mb", "mib", "megabyte", "megabytes"):
        return value * 1024.0 * 1024.0
    return value


def _summarize_kernel_metrics(
    raw_metrics: dict[str, float], units: dict[str, str]
) -> dict[str, Any]:
    spill = raw_metrics.get(
        "lmem_spill_bytes", raw_metrics.get("smsp__sass_lmem_bytes_per_thread.sum")
    )
    if spill is not None:
        spill_unit = units.get("smsp__sass_lmem_bytes_per_thread.sum", "")
        spill = _to_bytes(spill, spill_unit)

    occ_pct = raw_metrics.get("sm__warps_active.avg.pct_of_peak_sustained_active")
    occupancy = raw_metrics.get("achieved_occupancy")
    if occupancy is None and occ_pct is not None:
        occupancy = round(occ_pct / 100.0, 4)
    if occ_pct is None and occupancy is not None:
        occ_pct = round(occupancy * 100.0, 2)

    sm_pct = raw_metrics.get("sm__throughput.avg.pct_of_peak_sustained_elapsed")
    dram_pct = raw_metrics.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    l2_pct = raw_metrics.get("lts__t_sector_hit_rate.pct")

    dur_raw = raw_metrics.get("gpu__time_duration.sum")
    duration_us = (
        round(_to_microseconds(dur_raw, units.get("gpu__time_duration.sum", "us")), 3)
        if dur_raw is not None
        else None
    )

    smem_static = raw_metrics.get("launch__shared_mem_per_block_static")
    smem_dyn = raw_metrics.get("launch__shared_mem_per_block_dynamic")
    smem_bytes = None
    if smem_static is not None or smem_dyn is not None:
        s0 = _to_bytes(smem_static or 0.0, units.get("launch__shared_mem_per_block_static", "byte"))
        s1 = _to_bytes(smem_dyn or 0.0, units.get("launch__shared_mem_per_block_dynamic", "byte"))
        smem_bytes = round(s0 + s1, 1)

    stall_breakdown: dict[str, float] = {}
    for metric_key, label in _STALL_METRIC_LABELS.items():
        if metric_key in raw_metrics:
            stall_breakdown[label] = round(raw_metrics[metric_key], 2)
    top_stall_reason = None
    top_stall_pct = None
    if stall_breakdown:
        top_stall_reason, top_stall_pct = max(stall_breakdown.items(), key=lambda kv: kv[1])

    roofline_regime = None
    if dram_pct is not None or sm_pct is not None:
        d_val = dram_pct or 0.0
        s_val = sm_pct or 0.0
        if d_val >= 65.0 and d_val >= s_val + 10.0:
            roofline_regime = "memory_bandwidth_bound"
        elif s_val >= 65.0 and s_val >= d_val + 10.0:
            roofline_regime = "compute_bound"
        elif d_val < 40.0 and s_val < 40.0:
            roofline_regime = "latency_or_occupancy_bound"
        else:
            roofline_regime = "balanced"

    regs = raw_metrics.get("launch__registers_per_thread")
    block_size = raw_metrics.get("launch__block_size")
    grid_size = raw_metrics.get("launch__grid_size")

    counters: dict[str, Any] = {
        **raw_metrics,
        "lmem_spill_bytes": spill,
        "achieved_occupancy": occupancy,
        "achieved_occupancy_pct": occ_pct,
        "registers_per_thread": regs,
        "sm_throughput_pct": sm_pct,
        "dram_throughput_pct": dram_pct,
        "l2_hit_rate_pct": l2_pct,
        "duration_us": duration_us,
        "shared_mem_per_block_bytes": smem_bytes,
        "block_size": block_size,
        "grid_size": grid_size,
    }
    if stall_breakdown:
        counters["stall_breakdown"] = stall_breakdown
        counters["top_stall_reason"] = top_stall_reason
        counters["top_stall_pct"] = top_stall_pct
    if roofline_regime:
        counters["roofline_regime"] = roofline_regime
    return {
        "register_spill_detected": None if spill is None else spill > 0.0,
        "duration_us": duration_us,
        "roofline_regime": roofline_regime,
        "top_stall_reason": top_stall_reason,
        "top_stall_pct": top_stall_pct,
        "counters": counters,
    }


def parse_ncu_csv_rich(csv_text: str) -> dict[str, Any]:
    """Parse `ncu --csv` output with per-kernel attribution and normalized bottleneck metrics."""
    per_launch: dict[tuple[str, str], dict[str, float]] = {}
    per_launch_units: dict[tuple[str, str], dict[str, str]] = {}
    launch_order: list[tuple[str, str]] = []
    kernel_names: set[str] = set()

    lines = (
        line
        for line in csv_text.splitlines()
        if line.strip() and not line.lstrip().startswith("==")
    )
    reader = csv.DictReader(lines)
    for row in reader:
        kernel = (row.get("Kernel Name") or "").strip()
        launch_id = (row.get("ID") or "0").strip()
        if kernel:
            kernel_names.add(kernel)
        key = (launch_id, kernel)
        name = (row.get("Metric Name") or "").strip()
        val_raw = (row.get("Metric Value") or "").replace(",", "").strip()
        unit = (row.get("Metric Unit") or "").strip()
        if not name or not val_raw:
            continue
        try:
            value = float(val_raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if key not in per_launch:
            per_launch[key] = {}
            per_launch_units[key] = {}
            launch_order.append(key)
        per_launch[key][name] = value
        if unit:
            per_launch_units[key][name] = unit

    if not per_launch:
        return {
            "kernel_names": sorted(kernel_names),
            "counters": {},
            "error": "NCU report contains no usable counters",
        }

    per_kernel_summaries: list[dict[str, Any]] = []
    for key in launch_order:
        launch_id, kname = key
        summary = _summarize_kernel_metrics(per_launch[key], per_launch_units[key])
        per_kernel_summaries.append(
            {
                "launch_id": launch_id,
                "kernel_name": kname or "unknown",
                **summary,
            }
        )

    # Select primary kernel: longest measured GPU duration, else first profiled launch.
    primary = max(
        per_kernel_summaries,
        key=lambda item: (item["duration_us"] is not None, item["duration_us"] or -1.0),
    )

    out: dict[str, Any] = {
        "kernel_names": sorted(kernel_names),
        "primary_kernel": primary["kernel_name"],
        "register_spill_detected": primary["register_spill_detected"],
        "roofline_regime": primary["roofline_regime"],
        "top_stall_reason": primary["top_stall_reason"],
        "top_stall_pct": primary["top_stall_pct"],
        "counters": primary["counters"],
    }
    if len(per_kernel_summaries) > 1:
        out["per_kernel"] = per_kernel_summaries
    return out


def run_bounded_ncu_capture(
    probe_code: str,
    candidate_path: Path,
    *,
    timeout_s: float,
    version_id: str | None = None,
    artifact_id: str | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Run bounded `ncu --csv` targeting candidate Triton kernels with graceful metric fallback."""
    py = python_executable or sys.executable
    triton_kernels = discover_triton_kernels(candidate_path)
    if len(triton_kernels) == 1:
        requested_kernels = triton_kernels
        kernel_filter = [
            "--kernel-name-base",
            "function",
            "--kernel-name",
            f"regex:^{re.escape(triton_kernels[0])}$",
        ]
        launch_count = 1
        capture_scope = "named_kernel"
    elif len(triton_kernels) > 1:
        requested_kernels = triton_kernels
        union_re = "|".join(re.escape(name) for name in triton_kernels)
        kernel_filter = [
            "--kernel-name-base",
            "function",
            "--kernel-name",
            f"regex:^({union_re})$",
        ]
        launch_count = min(len(triton_kernels) * 2, 6)
        capture_scope = "candidate_kernels"
    else:
        requested_kernels = []
        kernel_filter = []
        launch_count = 1
        capture_scope = "first_launch"

    last_proc: subprocess.CompletedProcess[str] | None = None
    used_metric_set = "primary"
    for tier_name, metrics in (("primary", NCU_PRIMARY_METRICS), ("fallback", NCU_FALLBACK_METRICS)):
        cmd = [
            "ncu",
            "--csv",
            "--profile-from-start",
            "off",
            "--metrics",
            ",".join(metrics),
            "--launch-count",
            str(launch_count),
            *kernel_filter,
            py,
            "-c",
            probe_code,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        last_proc = proc
        if proc.returncode == 0 and '"Metric Name"' in proc.stdout:
            used_metric_set = tier_name
            break
        # Retry with portable fallback only if NCU rejected a metric name/suffix
        combined = f"{proc.stdout}\n{proc.stderr}".lower()
        if "metric" not in combined and "unknown" not in combined and proc.returncode == 0:
            break

    assert last_proc is not None
    if last_proc.returncode != 0:
        return {
            "raw_ncu_report": {
                "version_id": version_id,
                "artifact_id": artifact_id,
                "error": (last_proc.stderr or last_proc.stdout)[-1200:],
                "raw_counters": {},
            }
        }
    return {
        "raw_ncu_report": {
            "csv": last_proc.stdout,
            "stderr": last_proc.stderr,
            "requested_kernel": requested_kernels[0] if len(requested_kernels) == 1 else None,
            "requested_kernels": requested_kernels,
            "capture_scope": capture_scope,
            "metric_tier": used_metric_set,
        }
    }


def parse_ncu_report_payload(raw_report: dict[str, Any]) -> dict[str, Any]:
    """Convert raw_ncu_report into structured observations ready for Wiki & rule matching."""
    if raw_report.get("error"):
        return {"observations": {"error": raw_report["error"]}}
    if "csv" in raw_report:
        observations = parse_ncu_csv_rich(raw_report["csv"])
        observations["requested_kernel"] = raw_report.get("requested_kernel")
        if raw_report.get("requested_kernels"):
            observations["requested_kernels"] = raw_report["requested_kernels"]
        observations["capture_scope"] = raw_report.get("capture_scope") or (
            "named_kernel" if raw_report.get("requested_kernel") else "first_launch"
        )
        if raw_report.get("metric_tier"):
            observations["metric_tier"] = raw_report["metric_tier"]
    else:
        observations = dict(raw_report)
    if not observations.get("counters", observations.get("raw_counters")):
        observations.setdefault("error", "NCU report contains no usable counters")
    return {"observations": observations}
