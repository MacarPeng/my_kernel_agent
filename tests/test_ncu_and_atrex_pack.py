"""Tests for upgraded rich NCU parsing/attribution, atrex-gdn-state TaskPack, and Colab AKA patcher."""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kernel_agent_v1.backends import parse_ncu_csv
from kernel_agent_v1.cli import main as cli_main
from kernel_agent_v1.clock import SimClock
from kernel_agent_v1.dual_research import DualResearch
from kernel_agent_v1.llm import ScriptedDeepSeekClient
from kernel_agent_v1.ncu import (
    NCU_FALLBACK_METRICS,
    NCU_PRIMARY_METRICS,
    discover_triton_kernels,
    parse_ncu_report_payload,
)
from kernel_agent_v1.plugins import (
    resolve_hardware_pack,
    resolve_task_pack,
    validate_task_pack,
)
from kernel_agent_v1.protocol import (
    CommandKind,
    EventType,
    EvidenceDelivery,
    ResultKind,
    RuntimeConfig,
    TargetRef,
)
from kernel_agent_v1.runtime import KernelLabRuntime


class TestNcuAndAtrexPack(unittest.TestCase):
    def test_rich_ncu_csv_parsing_units_stalls_and_multi_kernel_attribution(self) -> None:
        self.assertGreaterEqual(len(NCU_PRIMARY_METRICS), 12)
        self.assertGreaterEqual(len(NCU_FALLBACK_METRICS), 6)

        csv_sample = (
            '==PROF== Connected to process 1234\n'
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","copy_helper","gpu__time_duration.sum","us","12.5"\n'
            '"0","copy_helper","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","20.0"\n'
            '"1","_fused_chunk_state_kernel","gpu__time_duration.sum","ms","0.45"\n'
            '"1","_fused_chunk_state_kernel","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","38.2"\n'
            '"1","_fused_chunk_state_kernel","dram__throughput.avg.pct_of_peak_sustained_elapsed","%","78.6"\n'
            '"1","_fused_chunk_state_kernel","lts__t_sector_hit_rate.pct","%","61.4"\n'
            '"1","_fused_chunk_state_kernel","sm__warps_active.avg.pct_of_peak_sustained_active","%","42.0"\n'
            '"1","_fused_chunk_state_kernel","launch__registers_per_thread","register/thread","144"\n'
            '"1","_fused_chunk_state_kernel","smsp__sass_lmem_bytes_per_thread.sum","byte","32"\n'
            '"1","_fused_chunk_state_kernel","launch__shared_mem_per_block_static","Kbyte","16"\n'
            '"1","_fused_chunk_state_kernel","launch__shared_mem_per_block_dynamic","byte","2048"\n'
            '"1","_fused_chunk_state_kernel","launch__block_size","thread","128"\n'
            '"1","_fused_chunk_state_kernel","launch__grid_size","block","256"\n'
            '"1","_fused_chunk_state_kernel","smsp__warps_issue_stalled_long_scoreboard_per_issue_active.pct","%","54.3"\n'
            '"1","_fused_chunk_state_kernel","smsp__warps_issue_stalled_barrier_per_issue_active.pct","%","11.2"\n'
        )
        parsed = parse_ncu_csv(csv_sample)
        self.assertNotIn("error", parsed)
        # Must select longer-duration compute kernel as primary, not copy_helper
        self.assertEqual(parsed["primary_kernel"], "_fused_chunk_state_kernel")
        self.assertEqual(len(parsed["per_kernel"]), 2)
        self.assertTrue(parsed["register_spill_detected"])
        self.assertEqual(parsed["roofline_regime"], "memory_bandwidth_bound")
        self.assertEqual(parsed["top_stall_reason"], "long_scoreboard_global_mem")
        self.assertAlmostEqual(parsed["top_stall_pct"], 54.3)

        c = parsed["counters"]
        self.assertAlmostEqual(c["duration_us"], 450.0)
        self.assertAlmostEqual(c["dram_throughput_pct"], 78.6)
        self.assertAlmostEqual(c["sm_throughput_pct"], 38.2)
        self.assertAlmostEqual(c["l2_hit_rate_pct"], 61.4)
        self.assertAlmostEqual(c["achieved_occupancy_pct"], 42.0)
        self.assertAlmostEqual(c["achieved_occupancy"], 0.42)
        self.assertEqual(c["registers_per_thread"], 144.0)
        self.assertEqual(c["lmem_spill_bytes"], 32.0)
        self.assertEqual(c["shared_mem_per_block_bytes"], 16 * 1024 + 2048)

        # Verify L4 diagnostic_rules fire directly on parse_ncu_report_payload output inside DualResearch
        l4_pack = resolve_hardware_pack("nvidia-l4-sm89")
        with tempfile.TemporaryDirectory() as tmp:
            rt = KernelLabRuntime(
                run_dir=Path(tmp) / "run",
                config=RuntimeConfig(run_id="ncu-rule-test", gpu_name="NVIDIA-L4"),
                clock=SimClock(),
                hardware_pack=l4_pack,
            )
            payloads = []

            def _diag_fn(msgs):
                payloads.append(json.loads(msgs[1].content))
                return {
                    "observation": "memory bound with spill",
                    "explanation": "144 regs + 32B spill",
                    "limitations": "single shape",
                    "design_impact": "reduce tile size",
                }

            async def _noop(_e):
                return None

            dr = DualResearch(rt, ScriptedDeepSeekClient(_diag_fn), _noop, ncu_available=False)
            obs_payload = parse_ncu_report_payload({"csv": csv_sample, "capture_scope": "candidate_kernels"})
            delivery = EvidenceDelivery(
                delivery_id="deliv-1",
                recipient="res_main",
                receipt_id="rec-ncu-rich",
                producer="operator",
                result_kind=ResultKind.NCU_PARSED.value,
                direction_id="main",
                version_id="V1",
                artifact_id="art-1",
                command_id="cmd-1",
                block_id="W1",
                payload={**obs_payload, "workload_id": "case-0"},
                evidence_path="/tmp/rec-ncu-rich.json",
                timestamp=rt.clock.now_iso(),
            )
            rt.wiki.register_measurement("ncu-rule-test", delivery)
            asyncio.run(dr.diagnose(rt, delivery))
            self.assertEqual(len(payloads), 1)
            hit_bottlenecks = {r["bottleneck"] for r in payloads[0]["matched_diagnostic_rules"]}
            self.assertEqual(
                hit_bottlenecks,
                {"register_spill", "register_pressure", "memory_bandwidth_bound"},
            )

    def test_discover_triton_kernels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cand.py"
            p.write_text(
                "import triton\n"
                "@triton.jit\n"
                "def k_one(x): pass\n"
                "@triton.autotune(configs=[], key=['N'])\n"
                "@triton.jit\n"
                "def k_two(x): pass\n"
                "def host_fn(x): return x\n",
                encoding="utf-8",
            )
            self.assertEqual(discover_triton_kernels(p), ["k_one", "k_two"])

    def test_atrex_gdn_state_task_pack_and_cli_sim(self) -> None:
        pack = resolve_task_pack("atrex-gdn-state")
        self.assertEqual(resolve_task_pack("chunk_gated_delta_rule_state").spec.task_id, "atrex-gdn-state")
        self.assertEqual(validate_task_pack(pack.source_dir), [])

        rows = pack.load_workloads()
        self.assertEqual(len(rows), 25)
        blocks = pack.load_workblocks()
        self.assertEqual(set(blocks.keys()), {"W1", "W2", "W3", "W4"})
        all_uids = [u for uids in blocks.values() for u in uids]
        self.assertEqual(len(all_uids), 25)
        self.assertEqual(len(set(all_uids)), 25)

        # Valid seed Model passes AST/ABI validation
        self.assertEqual(pack.validate_sources(pack.seed_files()), [])
        # Wrong forward signature or disallowed import fails cleanly
        bad_sig = pack.validate_sources(
            {"kernel.py": "import torch\nclass Model:\n    def forward(self, k, w):\n        return {}\n"}
        )
        self.assertTrue(any("signature" in v for v in bad_sig))
        bad_imp = pack.validate_sources(
            {
                "kernel.py": (
                    "import os\nclass Model:\n"
                    "    def forward(self, k, w, u, g, initial_state, initial_state_indices):\n"
                    "        return {}\n"
                )
            }
        )
        self.assertTrue(any("disallowed import" in v for v in bad_imp))

        # End-to-end CLI sim run with atrex-gdn-state + nvidia-l4-sm89
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "atrex-sim"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        "--backend",
                        "sim",
                        "--task",
                        "atrex-gdn-state",
                        "--hardware",
                        "nvidia-l4-sm89",
                        "--run-id",
                        "atrex-l4-sim",
                        "--run-dir",
                        str(run_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            res = json.loads(buf.getvalue())
            self.assertEqual(res["protocol"], "atrex-gdn-state-v1")
            self.assertEqual(res["versions_closed"], 1)

    def test_colab_aka_patcher_idempotent(self) -> None:
        patcher = (
            Path(__file__).resolve().parent.parent
            / "scripts"
            / "colab_aka_compare"
            / "patch_aka_colab.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            fake_aka = Path(tmp) / "aka"
            sandbox = fake_aka / "src" / "aka" / "execution" / "gateway" / "sandbox.py"
            sandbox.parent.mkdir(parents=True)
            sandbox.write_text(
                "import hashlib, os, re, shlex\n"
                "from pathlib import PurePosixPath\n"
                "SSH_GPU_LOCK_ACQUIRED_MARKER = 'OK'\n"
                "ENVIRONMENT_TEMPFAIL = 75\n"
                "def _ssh_runtime_bind(v): return (v, v)\n"
                "def _ssh_bwrap_command(runtime_binds, command, *, gpu_index, gpu_uuid, remote_dir=None, lock_timeout=60):\n"
                "    binds = [_ssh_runtime_bind(value) for value in runtime_binds]\n"
                "    launcher = os.environ.get('ATREX_SANDBOX_SSH_BWRAP')\n"
                "    return str((binds, launcher))\n",
                encoding="utf-8",
            )
            r1 = subprocess.run([sys.executable, str(patcher), str(fake_aka)], capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("ATREX_COLAB_NO_BWRAP", sandbox.read_text(encoding="utf-8"))
            # Second run is cleanly idempotent
            r2 = subprocess.run([sys.executable, str(patcher), str(fake_aka)], capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("Already patched", r2.stdout)


if __name__ == "__main__":
    unittest.main()
