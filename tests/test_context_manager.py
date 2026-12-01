"""Tests for lightweight MVP context-window budgeter and cross-route RunMemory."""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from kernel_agent_v1.cli import main as cli_main
from kernel_agent_v1.clock import SimClock
from kernel_agent_v1.context_manager import (
    ContextArchive,
    ContextBudget,
    RunMemory,
    compact_branch_context,
    compact_diagnoses,
    compact_evidence_payload,
    compact_route_context,
    fit_user_payload,
)
from kernel_agent_v1.dual_research import DualResearch
from kernel_agent_v1.llm import DeepSeekResearcherAdapter, ScriptedDeepSeekClient
from kernel_agent_v1.plugins import resolve_hardware_pack, resolve_task_pack
from kernel_agent_v1.protocol import EvidenceDelivery, ResultKind, RuntimeConfig, TargetRef
from kernel_agent_v1.runtime import KernelLabRuntime


class TestContextManager(unittest.TestCase):
    def test_route_context_and_diagnoses_are_strictly_bounded(self) -> None:
        budget = ContextBudget(
            max_route_experiments=3,
            max_reusable_evidence=2,
            max_diagnoses=2,
            max_diagnosis_field_chars=120,
        )
        route_ctx = {
            "direction_id": "route-a",
            "hypothesis": "test",
            "experiments": [
                {
                    "version_id": f"V{i}",
                    "artifact_id": f"art-{i}",
                    "source_parent_version": f"V{i - 1}",
                    "changes": "x" * 500,
                    "final_verdict": "rejected_no_gain",
                    "trusted_results": {"geomean_speedup": 1.0 + i * 0.01},
                }
                for i in range(1, 25)
            ],
            "reusable_evidence": [
                {
                    "receipt_id": f"r-{i}",
                    "version_id": f"V{i}",
                    "kind": "ncu_parsed",
                    "scope": "W1",
                    "summary": {
                        "geomean_speedup": 1.05,
                        "observations": {
                            "primary_kernel": "k_main",
                            "roofline_regime": "memory_bandwidth_bound",
                            "huge_blob": "z" * 10000,
                        },
                    },
                }
                for i in range(1, 20)
            ],
        }
        c_route = compact_route_context(route_ctx, budget)
        self.assertEqual(len(c_route["experiments"]), 3)
        self.assertEqual(c_route["older_experiments_omitted"], 21)
        self.assertEqual(len(c_route["reusable_evidence"]), 2)
        self.assertEqual(c_route["older_reusable_evidence_omitted"], 17)
        self.assertNotIn("huge_blob", json.dumps(c_route))

        diags = [
            {
                "receipt_id": f"diag-{i}",
                "direction_id": "route-a",
                "version_id": f"V{i}",
                "artifact_id": f"art-{i}",
                "observation": "O" * 3000,
                "explanation": "E" * 3000,
                "design_impact": "D" * 3000,
            }
            for i in range(10)
        ]
        c_diags = compact_diagnoses(diags, budget)
        self.assertEqual(len(c_diags), 2)
        self.assertEqual(c_diags[-1]["receipt_id"], "diag-9")
        self.assertLessEqual(len(c_diags[-1]["observation"]), 120)

    def test_branch_context_keeps_at_least_one_receipt_per_route_under_cap(self) -> None:
        budget = ContextBudget(max_branch_evidence=5)
        evidence = {}
        for i in range(50):
            route = f"r-{i % 4}"
            evidence[f"rec-{i:03d}"] = {
                "direction_id": route,
                "version_id": f"V{i}",
                "status": "completed",
                "geomean_speedup": 1.0,
            }
        bounded = compact_branch_context({"routes": {}, "evidence": evidence}, budget)
        self.assertEqual(len(bounded["evidence"]), 5)
        self.assertEqual(bounded["older_evidence_omitted"], 45)
        dirs = {row["direction_id"] for row in bounded["evidence"].values()}
        self.assertEqual(dirs, {"r-0", "r-1", "r-2", "r-3"})

    def test_evidence_pruning_and_hard_budget_guardrail(self) -> None:
        budget = ContextBudget(max_user_chars=2500, max_cases_in_evidence=6, max_error_chars=200)
        cases = [
            {"uuid": f"c-{i}", "correct": i != 15, "baseline_ms": 10.0, "candidate_ms": 1.0 + i}
            for i in range(40)
        ]
        ev = compact_evidence_payload({"cases": cases, "error": "E" * 2000 + "ROOT_CAUSE"}, budget)
        self.assertLessEqual(len(ev["cases"]), 6)
        self.assertTrue(any(c["uuid"] == "c-15" for c in ev["cases"]))
        self.assertIn("ROOT_CAUSE", ev["error"])
        self.assertLessEqual(len(ev["error"]), 205)

        huge = {
            "parent_files": {"kernel.py": "def run(): return 1\n"},
            "task_definition": {"reference": "R" * 5000},
            "available_diagnoses": [{"receipt_id": f"d-{i}", "design_impact": "X" * 600} for i in range(6)],
            "wiki_lookup": {"route_context": {"reusable_evidence": [{"x": "Y" * 1000}] * 4, "experiments": []}},
        }
        fitted = fit_user_payload(huge, budget)
        self.assertLessEqual(len(json.dumps(fitted, ensure_ascii=False)), budget.max_user_chars)
        self.assertTrue(fitted.get("_context_trimmed"))
        # Parent files are never dropped by the budgeter
        self.assertEqual(fitted["parent_files"], huge["parent_files"])

    def test_run_memory_and_cross_route_diagnosis_lineage_inheritance(self) -> None:
        mem = RunMemory(ContextBudget(max_verified_wins=2, max_failure_patterns=2))
        mem.record_win(version_id="V2", direction_id="r1", geomean_speedup=1.2, summary="fuse gate")
        mem.record_win(version_id="V2", direction_id="r1", geomean_speedup=1.2, summary="duplicate")
        mem.record_win(version_id="V5", direction_id="r2", geomean_speedup=1.5, summary="tile V=32")
        mem.record_win(version_id="V9", direction_id="r3", geomean_speedup=1.8, summary="chunk scan")
        self.assertEqual([w["version_id"] for w in mem.verified_wins], ["V5", "V9"])

        mem.record_failure(version_id="V3", direction_id="r1", status="compile_failed", error="line 1\nSyntaxError: bad")
        mem.record_failure(version_id="V4", direction_id="r2", status="compile_failed", error="other\nSyntaxError: bad")
        self.assertEqual(len(mem.failure_patterns), 1)
        self.assertIn("SyntaxError: bad", mem.failure_patterns[0]["lesson"])

        # Cross-route lineage diagnosis visibility + no duplicate hardware_spec in Researcher payload
        with tempfile.TemporaryDirectory() as tmp:
            hw = resolve_hardware_pack("nvidia-l4-sm89")
            tp = resolve_task_pack("atrex-gdn-state")
            rt = KernelLabRuntime(
                run_dir=Path(tmp) / "run",
                config=RuntimeConfig(run_id="ctx-test", gpu_name=hw.gpu_name),
                clock=SimClock(),
                hardware_pack=hw,
                task_pack=tp,
            )
            rt.register_route("route-a", "hyp a", researcher_id="res_main")
            rt.register_route("route-b", "hyp b", researcher_id="res_main")
            rt.run_memory.record_win(version_id="V1", direction_id="route-a", geomean_speedup=1.3, summary="fused")

            # Seed V1 on route-a and V2 on route-b whose parent is V1
            from kernel_agent_v1.protocol import VersionRecord

            rt.controller.closed_versions["V1"] = VersionRecord(
                version_id="V1", artifact_id="art-1", source_parent_version="V0",
                direction_id="route-a", priority=1.0, reply_to="res_main",
                admitted_at=0.0, deadline_at=100.0, diag_budget_s=50.0, status="closed",
            )
            rt.controller.closed_versions["V2"] = VersionRecord(
                version_id="V2", artifact_id="art-2", source_parent_version="V1",
                direction_id="route-b", priority=1.0, reply_to="res_main",
                admitted_at=10.0, deadline_at=110.0, diag_budget_s=50.0, status="closed",
            )
            rt.wiki.diagnoses["diag-v1"] = {
                "receipt_id": "diag-v1",
                "direction_id": "route-a",
                "version_id": "V1",
                "artifact_id": "art-1",
                "observation": "High register spill on V1",
                "design_impact": "Reduce BV to 16",
            }

            async def _noop(_e):
                return None

            dr = DualResearch(rt, ScriptedDeepSeekClient(lambda _m: {}), _noop, ncu_available=False)
            d2 = EvidenceDelivery(
                delivery_id="d2", receipt_id="rec-2", recipient="res_main",
                result_kind=ResultKind.BENCHMARK_PARTIAL.value, producer="operator",
                timestamp=rt.clock.now_iso(), version_id="V2", artifact_id="art-2",
                direction_id="route-b", command_id=None, block_id="W1",
                evidence_path="/tmp/rec-2.json", payload={"status": "completed"},
            )
            # Ancestor diagnosis from route-a MUST be visible on route-b!
            rel = dr.relevant_diagnoses(d2)
            self.assertEqual([r["receipt_id"] for r in rel], ["diag-v1"])

            captured = []

            def _reply(msgs):
                captured.append(json.loads(msgs[1].content))
                return {"instruction": "apply bv=16", "diagnosis_refs": ["diag-v1"]}

            adapter = DeepSeekResearcherAdapter(
                ScriptedDeepSeekClient(_reply),
                rt.leader,
                task_pack=tp,
                hardware_pack=hw,
                run_memory=rt.run_memory,
            )
            asyncio.run(
                adapter.plan_from_evidence(
                    "res_main", "route-b", [d2], TargetRef("V2", "art-2"), dual_research=dr
                )
            )
            sent = captured[0]
            self.assertIn("hardware_spec", sent)
            self.assertNotIn("hardware_spec", sent["wiki_lookup"])
            self.assertEqual(sent["run_memory"]["verified_wins"][0]["version_id"], "V1")
            self.assertEqual(sent["available_diagnoses"][0]["receipt_id"], "diag-v1")

    def test_context_archive_persists_raw_pre_compaction_data_and_cli_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hw = resolve_hardware_pack("nvidia-l4-sm89")
            tp = resolve_task_pack("atrex-gdn-state")
            run_dir = Path(tmp) / "run"
            rt = KernelLabRuntime(
                run_dir=run_dir,
                config=RuntimeConfig(run_id="arch-test", gpu_name=hw.gpu_name),
                clock=SimClock(),
                hardware_pack=hw,
                task_pack=tp,
            )
            rt.register_route("route-a", "hyp a", researcher_id="res_main")
            # Inject 10 verbose diagnoses so compaction definitely prunes them
            from kernel_agent_v1.protocol import VersionRecord

            rt.controller.closed_versions["V1"] = VersionRecord(
                version_id="V1", artifact_id="art-1", source_parent_version="V0",
                direction_id="route-a", priority=1.0, reply_to="res_main",
                admitted_at=0.0, deadline_at=100.0, diag_budget_s=50.0, status="closed",
            )
            for idx in range(6):
                rt.wiki.diagnoses[f"diag-{idx}"] = {
                    "receipt_id": f"diag-{idx}",
                    "direction_id": "route-a",
                    "version_id": "V1",
                    "artifact_id": "art-1",
                    "observation": f"obs-{idx}-" + ("X" * 1200),
                    "design_impact": f"impact-{idx}-" + ("Y" * 1200),
                }

            async def _noop(_e):
                return None

            dr = DualResearch(rt, ScriptedDeepSeekClient(lambda _m: {}), _noop, ncu_available=False)
            d1 = EvidenceDelivery(
                delivery_id="d1", receipt_id="rec-101", recipient="res_main",
                result_kind=ResultKind.BENCHMARK_PARTIAL.value, producer="operator",
                timestamp=rt.clock.now_iso(), version_id="V1", artifact_id="art-1",
                direction_id="route-a", command_id=None, block_id="W1",
                evidence_path="/tmp/rec-101.json",
                payload={"status": "completed", "error": "E" * 3500 + "TAIL_ERR"},
            )
            captured = []
            adapter = DeepSeekResearcherAdapter(
                ScriptedDeepSeekClient(lambda msgs: (captured.append(json.loads(msgs[1].content)), {"instruction": "ok"})[1]),
                rt.leader,
                task_pack=tp,
                hardware_pack=hw,
                context_archive=rt.context_archive,
            )
            asyncio.run(
                adapter.plan_from_evidence(
                    "res_main", "route-a", [d1], TargetRef("V1", "art-1"), dual_research=dr
                )
            )
            sent = captured[0]
            ref = sent.get("_context_archive_ref")
            self.assertIsNotNone(ref)
            assert ref is not None
            aid = ref["archive_id"]
            self.assertTrue(aid.startswith("ctx-00001-design-V1-route-a"))
            self.assertGreater(ref["raw_chars"], ref["compacted_chars"])

            # Index queries by role, version, receipt_id
            by_receipt = rt.context_archive.list_entries(receipt_id="rec-101")
            self.assertEqual(len(by_receipt), 1)
            self.assertEqual(by_receipt[0]["archive_id"], aid)
            self.assertIn("diag-0", by_receipt[0]["receipt_ids"])

            # Exact raw recovery + section retrieval + SHA-256 verification
            raw_diags = rt.context_archive.get(aid, section="available_diagnoses")
            self.assertEqual(len(raw_diags), 6)
            self.assertEqual(len(raw_diags[0]["observation"]), len("obs-0-") + 1200)

            # CLI `inspect-context` lists and retrieves the exact raw section
            buf_list = io.StringIO()
            with redirect_stdout(buf_list):
                rc1 = cli_main(["inspect-context", str(run_dir), "--receipt", "rec-101", "--json"])
            self.assertEqual(rc1, 0)
            listed = json.loads(buf_list.getvalue())
            self.assertEqual(listed[0]["archive_id"], aid)

            buf_get = io.StringIO()
            with redirect_stdout(buf_get):
                rc2 = cli_main([
                    "inspect-context", str(run_dir), "--archive-id", aid, "--section", "evidence"
                ])
            self.assertEqual(rc2, 0)
            raw_ev = json.loads(buf_get.getvalue())
            self.assertEqual(len(raw_ev[0]["payload"]["error"]), 3500 + len("TAIL_ERR"))


if __name__ == "__main__":
    unittest.main()
