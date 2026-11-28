"""Tests for pluggable HardwarePack and TaskPack architecture, isolation, rules, and CLI."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from kernel_agent_v1.cli import main as cli_main
from kernel_agent_v1.clock import SimClock
from kernel_agent_v1.dual_research import DualResearch
from kernel_agent_v1.llm import (
    DeepSeekCoderAdapter,
    DeepSeekResearcherAdapter,
    ScriptedDeepSeekClient,
)
from kernel_agent_v1.plugins import (
    list_hardware_packs,
    list_task_packs,
    load_hardware_pack,
    load_task_pack,
    resolve_hardware_pack,
    resolve_task_pack,
    validate_hardware_pack,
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
from kernel_agent_v1.wiki import HardwareKnowledgePlugin, KernelWiki


def _create_custom_hardware_pack(root: Path) -> Path:
    hw_dir = root / "custom_xpu_z1"
    (hw_dir / "knowledge").mkdir(parents=True, exist_ok=True)
    (hw_dir / "hardware.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "pack_id": "custom-xpu-z1",
                "aliases": ["XPU-Z1"],
                "vendor": "acme",
                "gpu_name": "ACME-XPU-Z1",
                "arch_family": "Z-Series",
                "compute_capability": "1.0",
                "sm_arch": "z1",
                "default_toolchain": "zcc-2.0",
                "specs": {
                    "sm_count": 32,
                    "peak_memory_bandwidth_gb_s": 512.0,
                    "smem_per_sm_kib": 64,
                },
                "capabilities": {
                    "supported": ["fp16_vec", "async_dma"],
                    "unsupported": ["tma", "wgmma"],
                },
            }
        ),
        encoding="utf-8",
    )
    (hw_dir / "knowledge" / "01_z1_boundary.md").write_text(
        "---\n"
        "entry_id: hw-z1-01\n"
        "topic: z1_dma_boundary\n"
        "keywords: [z1, dma, vector, bandwidth]\n"
        "bottleneck_tags: [memory_bound, dma_stall]\n"
        "---\n"
        "ACME-XPU-Z1 supports 16B aligned async_dma with 64 KiB scratchpad per core.\n",
        encoding="utf-8",
    )
    (hw_dir / "diagnostic_rules.json").write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "rule_id": "z1-dma-stall",
                        "bottleneck": "dma_stall",
                        "when": {"metric": "dma_wait_pct", "op": ">=", "value": 40.0},
                        "severity": "high",
                        "explanation_template": "DMA stall is {value}% (>= {threshold}%).",
                        "suggested_actions": ["Double-buffer async_dma stages"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return hw_dir


def _create_custom_task_pack(root: Path) -> Path:
    task_dir = root / "vector_add_task"
    (task_dir / "seed").mkdir(parents=True, exist_ok=True)
    (task_dir / "knowledge").mkdir(parents=True, exist_ok=True)
    (task_dir / "definition.json").write_text(
        json.dumps(
            {
                "name": "vector_add_f32",
                "description": "Compute out = x + alpha * y for 1D float32 vectors.",
                "entrypoint": "vec_add",
            }
        ),
        encoding="utf-8",
    )
    workloads = [
        {"uuid": f"vadd-{i:03d}", "axes": {"length": 1024 * (i + 1)}}
        for i in range(12)
    ]
    (task_dir / "workloads.jsonl").write_text(
        "\n".join(json.dumps(w) for w in workloads) + "\n",
        encoding="utf-8",
    )
    (task_dir / "seed" / "vec.py").write_text(
        "import math\n\n"
        "def vec_add(x, y, alpha):\n"
        "    return [a + alpha * b for a, b in zip(x, y)]\n",
        encoding="utf-8",
    )
    (task_dir / "knowledge" / "01_vec_add.md").write_text(
        "---\n"
        "entry_id: task-vadd-01\n"
        "gpu_arch: '*'\n"
        "topic: vector_add_coalescing\n"
        "keywords: [vector, coalesce, align, vadd]\n"
        "---\n"
        "Vectorize 4-element loads to saturate memory bus on vector_add.\n",
        encoding="utf-8",
    )
    (task_dir / "task.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "task_id": "vector-add",
                "aliases": ["vadd"],
                "display_name": "Vector Add F32",
                "protocol_name": "vadd-v1",
                "definition_file": "definition.json",
                "workloads_file": "workloads.jsonl",
                "seed_dir": "seed",
                "entrypoint_file": "vec.py",
                "entrypoint_symbol": "vec_add",
                "artifact_prefix": "vadd",
                "interface": {
                    "required_args": ["x", "y", "alpha"],
                    "allowed_paths": ["vec.py"],
                    "allowed_top_level_imports": ["math", "typing"],
                    "forbidden_calls": ["eval", "exec", "open"],
                    "forbid_relative_imports": True,
                },
                "correctness": {"rtol": 1e-4, "atol": 1e-5},
                "evaluation": {
                    "num_blocks": 4,
                    "default_timing_baseline": "reference",
                    "supported_timing_baselines": ["reference"],
                    "baseline_artifact_id": "vadd-ref",
                },
                "prompt_requirements": {
                    "objective": "Optimize vector_add_f32 on target hardware.",
                    "researcher_rules": ["Preserve vec_add(x, y, alpha) exact signature."],
                    "coder_rules": ["Only edit vec.py."],
                    "branch_discovery_prompt": "Propose a new vector_add branch in JSON.",
                },
                "campaign": {
                    "root_route_id": "vadd-main",
                    "root_hypothesis": "Optimize vector_add_f32",
                    "discovered_prefix": "vadd-disc",
                    "initial_subroutes": [
                        {
                            "direction_id": "vadd-vec4",
                            "hypothesis": "Use 16B vectorized loads.",
                            "priority": 1.0,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return task_dir


class TestPluggablePacks(unittest.TestCase):
    def test_builtin_packs_discoverable_and_valid(self) -> None:
        hw_packs = list_hardware_packs()
        task_packs = list_task_packs()
        hw_ids = {p.pack_id for p in hw_packs}
        task_ids = {p.spec.task_id for p in task_packs}

        self.assertTrue(
            {"nvidia-l4-sm89", "nvidia-rtx6000-ada-sm89", "nvidia-h100-sm90", "nvidia-a100-sm80"}.issubset(
                hw_ids
            )
        )
        self.assertIn("gdn-prefill", task_ids)

        for p in hw_packs:
            self.assertEqual(validate_hardware_pack(p.source_dir), [])
        for t in task_packs:
            self.assertEqual(validate_task_pack(t.source_dir), [])

        # Alias resolution works for legacy CLI --gpu values
        self.assertEqual(resolve_hardware_pack("NVIDIA-L4").pack_id, "nvidia-l4-sm89")
        self.assertEqual(resolve_hardware_pack("NVIDIA-H100-SXM:0").pack_id, "nvidia-h100-sm90")
        self.assertEqual(resolve_task_pack("gdn").spec.task_id, "gdn-prefill")

    def test_cross_architecture_isolation_and_diagnostic_rules(self) -> None:
        l4_pack = resolve_hardware_pack("NVIDIA-L4")
        gdn_pack = resolve_task_pack("gdn-prefill")
        wiki = KernelWiki(
            hardware_plugin=HardwareKnowledgePlugin.from_hardware_pack(
                l4_pack, extra_entries=gdn_pack.knowledge_entries
            )
        )

        # Even if query mentions hopper/tma/wgmma, L4 pack must NEVER return SM90 entries
        lookup = wiki.query("NVIDIA-L4", None, ("tma", "wgmma", "sm90", "l4"), "2026-11-28T00:00:00Z")
        self.assertTrue(lookup.hardware_entries)
        for entry in lookup.hardware_entries:
            self.assertIn(entry.gpu_arch, ("NVIDIA-L4", "*"))
            self.assertNotIn("hopper", entry.topic.lower())
        self.assertEqual(lookup.hardware_spec["pack_id"], "nvidia-l4-sm89")

        # Diagnostic rules fire cleanly on measured compiler/NCU metrics
        hits = l4_pack.match_diagnostic_rules(
            {"lmem_spill_bytes": 64, "dram_throughput_pct": 81.5, "achieved_occupancy_pct": 50.0}
        )
        bottlenecks = {h["bottleneck"] for h in hits}
        self.assertEqual(bottlenecks, {"register_spill", "memory_bandwidth_bound"})
        for h in hits:
            self.assertTrue(h["suggested_actions"])

    def test_custom_hardware_and_task_packs_hot_swap_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hw_dir = _create_custom_hardware_pack(tmp_path)
            task_dir = _create_custom_task_pack(tmp_path)

            self.assertEqual(validate_hardware_pack(hw_dir), [])
            self.assertEqual(validate_task_pack(task_dir), [])

            hw_pack = load_hardware_pack(hw_dir)
            task_pack = load_task_pack(task_dir)

            rt = KernelLabRuntime(
                run_dir=tmp_path / "run",
                config=RuntimeConfig(run_id="vadd-z1-test", gpu_name=hw_pack.gpu_name),
                clock=SimClock(),
                hardware_pack=hw_pack,
                task_pack=task_pack,
            )
            self.assertEqual(rt.evaluator.protocol, "vadd-v1")
            self.assertEqual(len(rt.evaluator.uuids), 12)
            self.assertEqual(len(rt.evaluator.blocks), 4)

            rt.register_route("vadd-main", task_pack.spec.campaign.root_hypothesis, researcher_id="res_main")
            lookup = rt.wiki.query(hw_pack.gpu_name, "vadd-main", ("dma", "vector"), rt.clock.now_iso())
            entry_ids = {e.entry_id for e in lookup.hardware_entries}
            self.assertIn("hw-z1-01", entry_ids)
            self.assertIn("task-vadd-01", entry_ids)

            # Coder enforces custom TaskPack AST/ABI rules without touching any core file
            cmd = rt.leader.build_command(
                kind=CommandKind.IMPLEMENT_KERNEL.value,
                research_id=rt.leader.next_research_id(),
                direction_id="vadd-main",
                target=TargetRef("V0", "vadd-ref"),
                hypothesis="seed",
                evidence_refs=(lookup.lookup_id,),
                instruction="implement vec_add",
                deliverable="vec.py",
                allowed_paths=("vec.py",),
                preserve_target=False,
            )
            # Disallowed import `os` -> code_blocked
            evt_bad, pkg_bad = rt.coder.execute_command(
                cmd,
                {
                    "entrypoint": "vec.py",
                    "files": {"vec.py": "import os\ndef vec_add(x, y, alpha):\n    return x\n"},
                },
            )
            self.assertEqual(evt_bad.event, EventType.CODE_BLOCKED.value)
            self.assertIsNone(pkg_bad)

            # Wrong ABI arg list -> code_blocked
            evt_abi, pkg_abi = rt.coder.execute_command(
                cmd,
                {
                    "entrypoint": "vec.py",
                    "files": {"vec.py": "def vec_add(x, y):\n    return x\n"},
                },
            )
            self.assertEqual(evt_abi.event, EventType.CODE_BLOCKED.value)
            self.assertIsNone(pkg_abi)

            # Valid seed passes cleanly
            evt_ok, pkg_ok = rt.coder.execute_command(
                cmd,
                {
                    "artifact_id": "vadd-seed",
                    "entrypoint": "vec.py",
                    "files": task_pack.seed_files(),
                },
            )
            self.assertEqual(evt_ok.event, EventType.CODE_READY.value)
            self.assertIsNotNone(pkg_ok)

            # LLM adapters receive custom task_requirements, hardware_spec, and branch prompt
            seen_messages = []

            def _scripted(msgs):
                seen_messages.append(msgs)
                if "Propose a new vector_add branch" in msgs[0].content:
                    return {
                        "parent_direction_id": "vadd-main",
                        "hypothesis": "h",
                        "mechanism": "m",
                        "falsification_test": "f",
                        "receipt_id": "r1",
                    }
                if "KernelLab Coder" in msgs[0].content:
                    return {"entrypoint": "vec.py", "files": task_pack.seed_files()}
                return {
                    "observation": "dma wait high",
                    "explanation": "no double buffer",
                    "prediction": "faster",
                    "hypothesis": "double buffer dma",
                    "command_kind": "implement_kernel",
                    "instruction": "add double buffering",
                    "deliverable": "vec.py",
                    "allowed_paths": ["vec.py"],
                    "workload_ids": [],
                    "preserve_target": False,
                }

            client = ScriptedDeepSeekClient(_scripted)
            res_adapter = DeepSeekResearcherAdapter(client, rt.leader, task_pack=task_pack, hardware_pack=hw_pack)
            coder_adapter = DeepSeekCoderAdapter(client, rt.coder, task_pack=task_pack, hardware_pack=hw_pack)

            async def _exercise_adapters() -> None:
                prop, _ = await res_adapter.propose_branch({"direction_id": "vadd-main"})
                self.assertEqual(prop["parent_direction_id"], "vadd-main")
                c2, _, _ = await res_adapter.plan_from_evidence(
                    "res_main", "vadd-main", [], TargetRef("V1", "vadd-seed")
                )
                self.assertEqual(c2.body.constraints.allowed_paths, ("vec.py",))
                ev2, p2, _ = await coder_adapter.implement(c2, content_addressed=True)
                self.assertEqual(ev2.event, EventType.CODE_READY.value)
                self.assertIsNotNone(p2)
                assert p2 is not None
                self.assertTrue(p2.manifest.artifact_id.startswith("vadd-"))

            asyncio.run(_exercise_adapters())
            # Verify prompt payloads carried custom hardware_spec & task_requirements
            plan_payload = json.loads(seen_messages[1][1].content)
            self.assertEqual(plan_payload["hardware_spec"]["pack_id"], "custom-xpu-z1")
            self.assertEqual(plan_payload["task_requirements"]["task_id"], "vector-add")

            # Verify DualResearch passes matched_diagnostic_rules from custom HardwarePack
            diag_payloads = []

            def _diag_scripted(msgs):
                diag_payloads.append(json.loads(msgs[1].content))
                return {
                    "observation": "dma stall 55%",
                    "explanation": "single buffered",
                    "limitations": "sim",
                    "design_impact": "double buffer async_dma",
                }

            async def _noop_submit(_evt):
                return None

            dr = DualResearch(rt, ScriptedDeepSeekClient(_diag_scripted), _noop_submit, ncu_available=False)
            delivery = EvidenceDelivery(
                delivery_id="deliv-ncu-1",
                recipient="res_main",
                receipt_id="rec-ncu-1",
                producer="operator",
                result_kind=ResultKind.NCU_PARSED.value,
                direction_id="vadd-main",
                version_id="V1",
                artifact_id="vadd-seed",
                command_id="cmd-001",
                block_id="W1",
                payload={"observations": {"dma_wait_pct": 55.0}, "workload_id": "vadd-000"},
                evidence_path="/tmp/rec-ncu-1.json",
                timestamp=rt.clock.now_iso(),
            )
            rt.wiki.register_measurement(rt.config.run_id, delivery)
            asyncio.run(dr.diagnose(rt, delivery))
            self.assertEqual(len(diag_payloads), 1)
            self.assertEqual(diag_payloads[0]["hardware_spec"]["pack_id"], "custom-xpu-z1")
            self.assertEqual(diag_payloads[0]["matched_diagnostic_rules"][0]["bottleneck"], "dma_stall")

    def test_cli_list_validate_and_run_custom_packs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hw_dir = _create_custom_hardware_pack(tmp_path)
            task_dir = _create_custom_task_pack(tmp_path)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["list-packs", "--json"])
            self.assertEqual(rc, 0)
            listed = json.loads(buf.getvalue())
            self.assertTrue(any(p["pack_id"] == "nvidia-l4-sm89" for p in listed["hardware_packs"]))
            self.assertTrue(any(t["task_id"] == "gdn-prefill" for t in listed["task_packs"]))

            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["validate-pack", "hardware", str(hw_dir)]), 0)
                self.assertEqual(cli_main(["validate-pack", "task", str(task_dir)]), 0)

            run_dir = tmp_path / "cli-run"
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_run = cli_main(
                    [
                        "run",
                        "--backend",
                        "sim",
                        "--task",
                        str(task_dir),
                        "--hardware",
                        str(hw_dir),
                        "--run-id",
                        "vadd-cli-sim",
                        "--run-dir",
                        str(run_dir),
                    ]
                )
            self.assertEqual(rc_run, 0)
            res = json.loads(out_buf.getvalue())
            self.assertEqual(res["protocol"], "vadd-v1")
            self.assertEqual(res["versions_closed"], 1)
            run_cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(run_cfg["hardware_pack"]["pack_id"], "custom-xpu-z1")
            self.assertEqual(run_cfg["task_pack"]["task_id"], "vector-add")


if __name__ == "__main__":
    unittest.main()
