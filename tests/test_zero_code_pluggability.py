"""End-to-end verification of zero-code TaskPack + HardwarePack pluggability and backend hardening."""

from __future__ import annotations

import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from kernel_agent_v1.backends import LocalSubprocessBackend, RealSingleGpuBackend
from kernel_agent_v1.cli import main as cli_main
from kernel_agent_v1.clock import RealClock, SimClock
from kernel_agent_v1.gpu_runner import (
    _run_abba_retest,
    _run_benchmark_block,
    _run_final_eval,
)
from kernel_agent_v1.plugins import (
    DiagnosticRule,
    list_hardware_packs,
    list_task_packs,
    resolve_hardware_pack,
    resolve_task_pack,
    validate_hardware_pack,
    validate_python_sources,
    validate_task_pack,
)
from kernel_agent_v1.plugins.task import TaskInterfaceSpec
from kernel_agent_v1.protocol import JobKind


class _FakeTorchTensor:
    """Minimal pure-Python Tensor stand-in so zero-code gpu_runner tests run without torch installed."""

    def __init__(self, data: list[float], dtype: str = "float32") -> None:
        self._data = [float(x) for x in data]
        self.dtype = dtype
        self.shape = (len(self._data),)

    def to(self, device: str | None = None, dtype: str | None = None) -> "_FakeTorchTensor":
        return _FakeTorchTensor(list(self._data), dtype=dtype or self.dtype)

    def clone(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(list(self._data), dtype=self.dtype)

    def float(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor(list(self._data), dtype="float32")

    def is_floating_point(self) -> bool:
        return self.dtype in ("float32", "float64", "float16", "bfloat16")

    def reshape(self, _shape: int) -> "_FakeTorchTensor":
        return self

    def numel(self) -> int:
        return len(self._data)

    def __getitem__(self, sl):
        if isinstance(sl, slice):
            return _FakeTorchTensor(self._data[sl], dtype=self.dtype)
        return self._data[sl]

    def __setitem__(self, idx, val):
        self._data[idx] = float(val)

    def __add__(self, other):
        if isinstance(other, _FakeTorchTensor):
            return _FakeTorchTensor([a + b for a, b in zip(self._data, other._data)], dtype=self.dtype)
        return _FakeTorchTensor([a + float(other) for a in self._data], dtype=self.dtype)

    def __sub__(self, other):
        if isinstance(other, _FakeTorchTensor):
            return _FakeTorchTensor([a - b for a, b in zip(self._data, other._data)], dtype=self.dtype)
        return _FakeTorchTensor([a - float(other) for a in self._data], dtype=self.dtype)

    def __mul__(self, other):
        if isinstance(other, _FakeTorchTensor):
            return _FakeTorchTensor([a * b for a, b in zip(self._data, other._data)], dtype=self.dtype)
        return _FakeTorchTensor([a * float(other) for a in self._data], dtype=self.dtype)

    def __rmul__(self, other):
        return self.__mul__(other)

    def abs(self) -> "_FakeTorchTensor":
        return _FakeTorchTensor([abs(a) for a in self._data], dtype=self.dtype)

    def sum(self, dtype=None) -> "_FakeScalar":
        return _FakeScalar(sum(self._data))

    def max(self) -> "_FakeScalar":
        return _FakeScalar(max(self._data) if self._data else 0.0)

    def all(self) -> bool:
        return all(bool(x) for x in self._data)


class _FakeScalar:
    def __init__(self, val: float) -> None:
        self._val = float(val)

    def item(self) -> float:
        return self._val


class _FakeGenerator:
    def __init__(self, device: str = "cpu") -> None:
        self._seed = 0

    def manual_seed(self, seed: int) -> None:
        self._seed = int(seed)

    def next_vals(self, n: int) -> list[float]:
        vals = []
        s = self._seed or 1
        for _ in range(n):
            s = (1103515245 * s + 12345) & 0x7FFFFFFF
            vals.append(((s % 1000) / 500.0) - 1.0)
        self._seed = s
        return vals


class _NoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


def _make_fake_torch() -> Any:
    import math

    def randn(shape, generator=None, dtype="float32"):
        n = 1
        for d in shape:
            n *= d
        gen = generator or _FakeGenerator()
        return _FakeTorchTensor(gen.next_vals(n), dtype=dtype)

    def isfinite(t: _FakeTorchTensor) -> _FakeTorchTensor:
        return _FakeTorchTensor([1.0 if math.isfinite(x) else 0.0 for x in t._data], dtype="bool")

    def allclose(a: _FakeTorchTensor, b: _FakeTorchTensor, atol=1e-5, rtol=1e-5) -> bool:
        return len(a._data) == len(b._data) and all(
            abs(x - y) <= atol + rtol * abs(y) for x, y in zip(a._data, b._data)
        )

    return types.SimpleNamespace(
        Tensor=_FakeTorchTensor,
        Generator=_FakeGenerator,
        float32="float32",
        float64="float64",
        float16="float16",
        bfloat16="bfloat16",
        int32="int32",
        int64="int64",
        bool="bool",
        randn=randn,
        isfinite=isfinite,
        allclose=allclose,
        no_grad=lambda: _NoGrad(),
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        ),
    )


def _create_zero_code_packs(root: Path) -> tuple[Path, Path]:
    """Create a brand-new HardwarePack + zero-code TaskPack (no plugin.py, no custom runner!)."""
    hw_dir = root / "hardware" / "acme_npu_v2"
    (hw_dir / "knowledge").mkdir(parents=True, exist_ok=True)
    (hw_dir / "hardware.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "pack_id": "acme-npu-v2",
                "aliases": ["ACME-NPU-V2"],
                "vendor": "acme",
                "gpu_name": "ACME-NPU-V2",
                "sm_arch": "npu2",
                "default_toolchain": "npucc-1.0",
                "specs": {"sm_count": 64, "l2_cache_mb": 32.0, "peak_memory_bandwidth_gb_s": 800.0},
            }
        ),
        encoding="utf-8",
    )
    (hw_dir / "knowledge" / "01_boundary.md").write_text(
        "---\nentry_id: hw-npu2-01\ntopic: npu2_boundary\nkeywords: [npu2, axpy]\n---\n"
        "ACME-NPU-V2 has 32 MB L2 cache and 64 compute units.\n",
        encoding="utf-8",
    )
    (hw_dir / "diagnostic_rules.json").write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "rule_id": "npu2-bw",
                        "bottleneck": "memory_bandwidth_bound",
                        "when": {"metric": "dram_throughput_pct", "op": ">=", "value": 75.0},
                        "severity": "high",
                        "explanation_template": "Bandwidth at {value}% (>= {threshold}%).",
                        "suggested_actions": ["Vectorize loads"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    task_dir = root / "tasks" / "zero_code_axpy"
    task_dir.mkdir(parents=True, exist_ok=True)
    # Note: NO plugin.py and NO seed/ directory (uses definition.reference automatically!)
    (task_dir / "definition.json").write_text(
        json.dumps(
            {
                "name": "axpy_f32",
                "description": "Compute out = alpha * x + y without mutating x.",
                "inputs": {
                    "x": {"shape": ["length"], "dtype": "float32", "init": "randn", "scale": 0.5},
                    "y": {"shape": ["length"], "dtype": "float32", "init": "randn", "scale": 0.5},
                    "alpha": {"type": "scalar", "value": 2.0},
                },
                "reference": (
                    "def run(x, y, alpha):\n"
                    "    return (x * alpha) + y\n"
                ),
            }
        ),
        encoding="utf-8",
    )
    workloads = [
        {"uuid": f"axpy-{i:03d}", "axes": {"length": 16 * (i + 1)}}
        for i in range(6)
    ]
    (task_dir / "workloads.jsonl").write_text(
        "\n".join(json.dumps(w) for w in workloads) + "\n",
        encoding="utf-8",
    )
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "task_id": "zero-code-axpy",
                "display_name": "Zero-Code AXPY",
                "protocol_name": "axpy-v1",
                "definition_file": "definition.json",
                "workloads_file": "workloads.jsonl",
                "entrypoint_file": "kernel.py",
                "entrypoint_symbol": "run",
                "interface": {
                    "required_args": ["x", "y", "alpha"],
                    "allowed_paths": ["kernel.py"],
                    "allowed_top_level_imports": ["math", "typing"],
                },
                "correctness": {
                    "rtol": 1e-4,
                    "atol": 1e-4,
                    "forbid_inplace_args": ["x"],
                },
                "evaluation": {
                    "num_blocks": 2,
                    "default_timing_baseline": "reference",
                    "supported_timing_baselines": ["reference"],
                    "baseline_artifact_id": "axpy-ref",
                    "flush_l2_cache": True,
                },
                "campaign": {
                    "root_route_id": "axpy-main",
                    "root_hypothesis": "Optimize axpy on target hardware",
                },
            }
        ),
        encoding="utf-8",
    )
    return hw_dir, task_dir


class TestZeroCodePluggability(unittest.TestCase):
    def test_zero_code_task_and_hardware_packs_work_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            packs_root = Path(tmp) / "custom_packs"
            hw_dir, task_dir = _create_zero_code_packs(packs_root)

            self.assertEqual(validate_hardware_pack(hw_dir), [])
            self.assertEqual(validate_task_pack(task_dir), [])

            # Discovery via --packs-dir & extra_roots without passing full paths
            hw = resolve_hardware_pack("acme-npu-v2", extra_roots=[packs_root])
            tp = resolve_task_pack("zero-code-axpy", extra_roots=[packs_root])
            self.assertEqual(hw.l2_flush_bytes, 44 * 1024 * 1024)  # ceil(32 * 1.35) MiB
            self.assertEqual(tp.spec.evaluation.runner_module, "kernel_agent_v1.gpu_runner")
            self.assertEqual(set(tp.load_workblocks().keys()), {"W1", "W2"})

            # Unified gpu_runner executes benchmark_block, ABBA, and final_eval with ZERO plugin.py!
            fake_torch = _make_fake_torch()
            good_cand = Path(tmp) / "good.py"
            good_cand.write_text("def run(x, y, alpha):\n    return y + alpha * x\n", encoding="utf-8")

            blk = _run_benchmark_block(
                {
                    "task_pack": str(task_dir),
                    "hardware_pack": str(hw_dir),
                    "block_id": "W1",
                    "attempt_id": "job-1/1",
                    "version_id": "V1",
                    "artifact_id": "art-good",
                    "candidate_path": str(good_cand),
                },
                fake_torch,
            )
            self.assertEqual(blk["protocol"], "axpy-v1")
            self.assertEqual(len(blk["cases"]), 3)
            self.assertTrue(all(c["correct"] for c in blk["cases"]))

            # In-place mutation of guarded arg `x` is automatically caught by gpu_runner!
            mutating_cand = Path(tmp) / "mutating.py"
            mutating_cand.write_text(
                "def run(x, y, alpha):\n"
                "    out = (x * alpha) + y\n"
                "    x[0] = 999.0\n"
                "    return out\n",
                encoding="utf-8",
            )
            mut_res = _run_benchmark_block(
                {
                    "task_pack": str(task_dir),
                    "block_id": "W1",
                    "attempt_id": "job-2/1",
                    "candidate_path": str(mutating_cand),
                },
                fake_torch,
            )
            self.assertEqual(mut_res["candidate_failure"], "numerical_failed")
            self.assertEqual(mut_res["failure_stage"], "in_place_mutation")

            # Wrong numeric answer is caught cleanly
            bad_cand = Path(tmp) / "bad.py"
            bad_cand.write_text("def run(x, y, alpha):\n    return x + y\n", encoding="utf-8")
            bad_res = _run_benchmark_block(
                {
                    "task_pack": str(task_dir),
                    "block_id": "W1",
                    "attempt_id": "job-3/1",
                    "candidate_path": str(bad_cand),
                },
                fake_torch,
            )
            self.assertEqual(bad_res["candidate_failure"], "numerical_failed")
            self.assertEqual(bad_res["failure_stage"], "correctness")

            # ABBA and Final Eval work across all 6 workloads via the same unified runner
            abba = _run_abba_retest(
                {
                    "task_pack": str(task_dir),
                    "incumbent_version_id": "V0",
                    "version_id": "V1",
                    "artifact_id": "art-good",
                    "candidate_path": str(good_cand),
                },
                fake_torch,
            )
            self.assertEqual(len(abba["paired_cases"]), 6)
            self.assertTrue(all(c["correct"] for c in abba["paired_cases"]))

            final = _run_final_eval(
                {
                    "task_pack": str(task_dir),
                    "block_id": "F1",
                    "version_id": "V1",
                    "artifact_id": "art-good",
                    "candidate_path": str(good_cand),
                },
                fake_torch,
            )
            self.assertEqual(len(final["cases"]), 6)
            self.assertAlmostEqual(final["geomean_speedup"], 1.0)

            # Full CLI sim run with custom 2-block TaskPack via --packs-dir
            run_dir = Path(tmp) / "cli-run"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        "--backend",
                        "sim",
                        "--packs-dir",
                        str(packs_root),
                        "--task",
                        "zero-code-axpy",
                        "--hardware",
                        "acme-npu-v2",
                        "--run-dir",
                        str(run_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["protocol"], "axpy-v1")
            self.assertEqual(res["versions_closed"], 1)
            snap = json.loads((run_dir / "controller_state.json").read_text(encoding="utf-8"))
            self.assertEqual(snap["closed_versions"]["V1"]["required_blocks"], ["W1", "W2"])

    def test_all_builtin_hardware_packs_have_valid_diagnostic_rules(self) -> None:
        packs = list_hardware_packs()
        self.assertGreaterEqual(len(packs), 4)
        for p in packs:
            self.assertEqual(validate_hardware_pack(p.source_dir), [])
            self.assertGreaterEqual(len(p.diagnostic_rules), 2, p.pack_id)

        # Malformed template does not crash DiagnosticRule.evaluate
        bad_rule = DiagnosticRule(
            rule_id="r1",
            bottleneck="test",
            metric="m",
            op=">",
            value=1.0,
            explanation_template="bad {unknown_placeholder}",
        )
        hit = bad_rule.evaluate({"m": 5.0})
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertIn("m=5.0", hit["explanation"])

    def test_local_subprocess_backend_large_output_no_pipe_deadlock_and_cleanup(self) -> None:
        backend = LocalSubprocessBackend()
        clock = RealClock()
        # Emit >200 KiB to BOTH stdout and stderr (far above typical 64 KiB OS pipe buffer)
        script = (
            "import json, sys; from pathlib import Path; "
            "sys.stdout.write('A' * 200000); sys.stdout.flush(); "
            "sys.stderr.write('B' * 200000); sys.stderr.flush(); "
            "Path('output.json').write_text(json.dumps({'ok': True}))"
        )
        handle = backend.start(
            job_id="job-biglog",
            attempt_id="job-biglog/1",
            task_id="t-biglog",
            kind=JobKind.PROBE.value,
            resource="cpu",
            package=None,
            inputs={"command": [sys.executable, "-c", script], "timeout_s": 10.0},
            clock=clock,
        )
        workdir = Path(handle.workdir)
        self.assertTrue(workdir.exists())

        outcome = asyncio.run(backend.async_wait(handle, clock))
        self.assertEqual(outcome.status, "completed")
        self.assertEqual(outcome.payload, {"ok": True})
        # Temp workdir must be cleaned up automatically
        self.assertFalse(workdir.exists())

    def test_real_single_gpu_backend_uses_generic_ncu_parse_and_gpu_index(self) -> None:
        backend = RealSingleGpuBackend(
            gpu_index=2,
            enable_gpu_probe=False,
            task_pack_ref="zero-code-axpy",
            hardware_pack_ref="acme-npu-v2",
        )
        # nvidia-smi command targets only gpu_index=2
        self.assertIn("-i", backend.nvidia_smi_cmd)
        self.assertIn("2", backend.nvidia_smi_cmd)

        # NCU_PARSE invokes generic kernel_agent_v1.gpu_runner cleanly without gdn_gpu_runner
        clock = RealClock()
        csv_sample = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","my_kernel","gpu__time_duration.sum","us","25.0"\n'
            '"0","my_kernel","launch__registers_per_thread","register/thread","64"\n'
        )
        handle = backend.start(
            job_id="job-ncu-parse",
            attempt_id="job-ncu-parse/1",
            task_id="t-ncu-parse",
            kind=JobKind.NCU_PARSE.value,
            resource="cpu",
            package=None,
            inputs={"kind": JobKind.NCU_PARSE.value, "raw_ncu_report": {"csv": csv_sample}},
            clock=clock,
        )
        outcome = backend.wait(handle, clock)
        self.assertEqual(outcome.status, "completed")
        self.assertEqual(outcome.payload["observations"]["primary_kernel"], "my_kernel")

    def test_ast_validator_relative_import_and_builtins_guard(self) -> None:
        iface = TaskInterfaceSpec(
            required_args=("x",),
            allowed_top_level_imports=("math",),
            forbid_relative_imports=False,
        )
        # Relative import of local helper file is allowed when forbid_relative_imports=False
        ok = validate_python_sources(
            {
                "helper.py": "def inc(x): return x + 1\n",
                "kernel.py": "from . import helper\ndef run(x): return helper.inc(x)\n",
            },
            interface=iface,
        )
        self.assertEqual(ok, [])

        # __builtins__ access is blocked
        bad = validate_python_sources(
            {"kernel.py": "def run(x): return __builtins__['eval']('1')\n"},
            interface=iface,
        )
        self.assertTrue(any("__builtins__" in v for v in bad))

    def test_cli_leader_researcher_flag_validation_and_env_packs_path(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli_main(["run", "--deepseek-live", "--leader-researcher"])
            self.assertEqual(ctx.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            packs_root = Path(tmp) / "env_packs"
            _create_zero_code_packs(packs_root)
            with patch.dict(os.environ, {"KERNELLAB_PACKS_PATH": str(packs_root)}):
                hw_ids = {p.pack_id for p in list_hardware_packs()}
                task_ids = {t.spec.task_id for t in list_task_packs()}
                self.assertIn("acme-npu-v2", hw_ids)
                self.assertIn("zero-code-axpy", task_ids)


if __name__ == "__main__":
    unittest.main()
