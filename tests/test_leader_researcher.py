"""Unit & integration tests for Leader Researcher (Regime Pareto + Non-Greedy Trajectories)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest

from kernel_agent_v1.campaign import RouteCampaign
from kernel_agent_v1.clock import SimClock
from kernel_agent_v1.leader_researcher import (
    LeaderResearcher,
    RegimeClassifier,
    RegimeParetoArchive,
    TrajectoryManager,
)
from kernel_agent_v1.llm import (
    DeepSeekCoderAdapter,
    DeepSeekResearcherAdapter,
    ScriptedDeepSeekClient,
)
from kernel_agent_v1.plugins import resolve_task_pack
from kernel_agent_v1.protocol import (
    CommandKind,
    EvidenceDelivery,
    ResultKind,
    RuntimeConfig,
    TargetRef,
)
from kernel_agent_v1.runtime import KernelLabRuntime


class TestRegimeClassifierAndArchive(unittest.TestCase):
    def test_explicit_atrex_taskpack_regimes_cover_all_25_shapes(self) -> None:
        pack = resolve_task_pack("atrex-gdn-state")
        self.assertEqual(len(pack.spec.regimes), 4)
        workloads = pack.load_workloads()
        clf = RegimeClassifier(workloads=workloads, rules=pack.spec.regimes)
        rmap = clf.regimes_map()
        self.assertEqual(
            set(rmap.keys()),
            {"low_hv_ultra_long_t", "low_hv_short_t", "high_hv_mid_state", "high_hv_huge_state"},
        )
        self.assertEqual(sum(len(v) for v in rmap.values()), 25)
        self.assertEqual(len(rmap["low_hv_ultra_long_t"]), 3)
        self.assertEqual(len(rmap["low_hv_short_t"]), 8)
        self.assertEqual(len(rmap["high_hv_huge_state"]), 2)
        self.assertEqual(len(rmap["high_hv_mid_state"]), 12)

    def test_zero_config_auto_regime_fallback(self) -> None:
        clf = RegimeClassifier(workloads=[], rules=())
        cases = [
            {"uuid": f"w-{i:02d}", "baseline_ms": float((i + 1) * 10), "candidate_ms": float(i + 1)}
            for i in range(9)
        ]
        clf.ensure_initialized(cases)
        rmap = clf.regimes_map()
        self.assertEqual(set(rmap.keys()), {"small_latency", "medium_latency", "large_latency"})
        self.assertEqual(len(rmap["small_latency"]), 3)
        self.assertEqual(len(rmap["medium_latency"]), 3)
        self.assertEqual(len(rmap["large_latency"]), 3)

    def test_pareto_archive_detects_cross_parent_synthesis_opportunity(self) -> None:
        pack = resolve_task_pack("atrex-gdn-state")
        clf = RegimeClassifier(workloads=pack.load_workloads(), rules=pack.spec.regimes)
        archive = RegimeParetoArchive(clf, oracle_gain_threshold=0.02)

        def make_cases(low_sp: float, mid_sp: float, huge_sp: float) -> list[dict]:
            out = []
            for row in pack.load_workloads():
                reg = clf.classify(row["uuid"])
                sp = {
                    "low_hv_ultra_long_t": low_sp,
                    "low_hv_short_t": low_sp,
                    "high_hv_mid_state": mid_sp,
                    "high_hv_huge_state": huge_sp,
                }[reg]
                base = 100.0
                out.append({"uuid": row["uuid"], "correct": True, "baseline_ms": base, "candidate_ms": base / sp})
            return out

        # V2 dominates low_hv (22x), weak on high_hv (4.5x) -> global ~8.9x (incumbent)
        archive.record_completed_version(
            version_id="V2", artifact_id="a2", parent_version_id="V1",
            direction_id="r1", cases=make_cases(22.0, 4.5, 4.5),
            global_geomean=8.9, incumbent_version_id="V2",
        )
        # V3 slightly weaker on low_hv (16x), strong on high_hv (7.0x) -> global ~8.7x (not incumbent!)
        improved = archive.record_completed_version(
            version_id="V3", artifact_id="a3", parent_version_id="V2",
            direction_id="r2", cases=make_cases(16.0, 7.0, 7.0),
            global_geomean=8.7, incumbent_version_id="V2",
        )
        self.assertIn("high_hv_mid_state", improved)
        self.assertIn("high_hv_huge_state", improved)
        self.assertEqual(archive.specialists["low_hv_ultra_long_t"].best_version_id, "V2")
        self.assertEqual(archive.specialists["high_hv_mid_state"].best_version_id, "V3")

        opp = archive.oracle_synthesis_opportunity("V2")
        self.assertIsNotNone(opp)
        assert opp is not None
        self.assertTrue(opp["actionable"])
        self.assertGreater(opp["oracle_hybrid_gm"], 11.0)
        self.assertGreater(opp["expected_gain_ratio"], 1.2)


class TestTrajectoryManager(unittest.TestCase):
    def test_non_greedy_abc_epistasis_valley_crossing(self) -> None:
        tm = TrajectoryManager()
        plan = tm.start(
            direction_id="route-a",
            title="BV64 + warps8 + Triton copy",
            rationale="Individual steps regress alone but combine for +15%",
            base_version_id="V4",
            base_geomean=9.0,
            steps=[
                {"goal": "A: Switch to BV=64 tile layout", "mechanism": "BV=64"},
                {"goal": "B: Rebalance num_warps=8, num_stages=3", "mechanism": "warps=8"},
                {"goal": "C: Add vectorized Triton initial_state copy", "mechanism": "triton_copy"},
            ],
            min_retention_ratio=0.85,
        )
        self.assertEqual(plan.current_parent_version_id, "V4")

        # Step 1 (A): regresses from 9.0 -> 8.2 (within 0.85 retention = 7.65), MUST pin V5!
        ev1 = tm.on_version_closed(version_id="V5", geomean_speedup=8.2, all_correct=True, failed=False)
        self.assertEqual(ev1, "advance")
        self.assertEqual(tm.active.current_parent_version_id, "V5")
        self.assertEqual(tm.active_step_directive()["step_index"], 2)

        # Step 2 (A+B): still slightly below 9.0 (8.7), MUST pin V6!
        ev2 = tm.on_version_closed(version_id="V6", geomean_speedup=8.7, all_correct=True, failed=False)
        self.assertEqual(ev2, "advance")
        self.assertEqual(tm.active.current_parent_version_id, "V6")
        self.assertTrue(tm.active_step_directive()["is_final_step"])

        # Step 3 (A+B+C): payoff hits 10.4 -> COMPLETED!
        ev3 = tm.on_version_closed(version_id="V7", geomean_speedup=10.4, all_correct=True, failed=False)
        self.assertEqual(ev3, "completed")
        self.assertIsNone(tm.active)
        self.assertEqual(len(tm.history), 1)
        self.assertEqual(tm.history[0].status, "completed")

    def test_abort_on_severe_regression_and_repair_exhaustion(self) -> None:
        tm = TrajectoryManager()
        tm.start(
            direction_id="route-a",
            title="Bad pivot",
            rationale="test",
            base_version_id="V2",
            base_geomean=10.0,
            steps=[{"goal": "A"}, {"goal": "B"}],
            min_retention_ratio=0.85,
            max_step_repairs=1,
        )
        # Severe regression (< 8.5) aborts immediately
        ev = tm.on_version_closed(version_id="V3", geomean_speedup=7.0, all_correct=True, failed=False)
        self.assertEqual(ev, "aborted")
        self.assertIsNone(tm.active)
        self.assertIn("severe_regression", tm.history[-1].abort_reason or "")

        # Repair limit exhaustion
        tm.start(
            direction_id="route-a",
            title="Buggy pivot",
            rationale="test",
            base_version_id="V2",
            base_geomean=10.0,
            steps=[{"goal": "A"}, {"goal": "B"}],
            max_step_repairs=1,
        )
        self.assertEqual(
            tm.on_version_closed(version_id="V4", geomean_speedup=None, all_correct=False, failed=True),
            "repair",
        )
        self.assertEqual(
            tm.on_version_closed(version_id="V5", geomean_speedup=None, all_correct=False, failed=True),
            "aborted",
        )
        self.assertIn("repair_limit_exceeded", tm.history[-1].abort_reason or "")


class TestLeaderResearcherIntegration(unittest.TestCase):
    def _setup_runtime_with_closed_versions(self, tmpdir: str) -> tuple[KernelLabRuntime, object]:
        pack = resolve_task_pack("atrex-gdn-state")
        cfg = RuntimeConfig(run_id="test-ldr", gpu_name="NVIDIA-L4", max_versions=10)
        rt = KernelLabRuntime(run_dir=tmpdir, config=cfg, clock=SimClock(), task_pack=pack)
        rt.register_route("atrex-gdn-main", "root", priority=2.0, researcher_id="res_main")
        rt.register_route("route-low", "low hv", priority=1.5, parent_direction_id="atrex-gdn-main", researcher_id="res_main")
        rt.register_route("route-high", "high hv", priority=1.2, parent_direction_id="atrex-gdn-main", researcher_id="res_main")

        def add_closed(ver: str, art: str, parent: str, direction: str, code: str, gm: float, low_sp: float, high_sp: float) -> None:
            lookup = rt.wiki.query(cfg.gpu_name, direction, ("atrex-gdn-state",), rt.clock.now_iso())
            cmd = rt.leader.build_command(
                kind=CommandKind.IMPLEMENT_KERNEL.value,
                research_id=rt.leader.next_research_id(),
                direction_id=direction,
                target=TargetRef(parent, f"art-{parent.lower()}"),
                hypothesis=f"hyp {ver}",
                evidence_refs=(lookup.lookup_id,),
                instruction=f"build {ver}",
                deliverable="kernel.py",
                reply_to="res_main",
                allowed_paths=("kernel.py",),
                preserve_target=False,
            )
            evt, pkg = rt.submit_command_and_package(
                cmd,
                {"artifact_id": art, "entrypoint": "kernel.py", "files": {"kernel.py": code}},
            )
            assert pkg is not None
            # Manually admit & mark version closed in controller for deterministic unit setup
            active = rt.controller.admit_next_version()
            assert active is not None
            active.status = "closed"
            active.close_reason = "completed"
            rt.controller.closed_versions[ver] = active
            rt.controller.active_version = None
            rt.controller.version_seq = int(ver[1:])
            if gm > rt.judge.incumbent.geomean_speedup or rt.controller.global_best_version_id is None:
                rt.controller.global_best_version_id = ver
                rt.controller.global_best_artifact_id = art
                rt.judge.incumbent.version_id = ver
                rt.judge.incumbent.artifact_id = art
                rt.judge.incumbent.geomean_speedup = gm

            # Record synthetic partial + complete deliveries
            cases = []
            for row in pack.load_workloads():
                hv = row["input_kwargs"]["num_v_heads"]
                sp = low_sp if hv <= 10 else high_sp
                cases.append({"uuid": row["uuid"], "correct": True, "baseline_ms": 100.0, "candidate_ms": 100.0 / sp})
            rt.deliveries_log.append(
                EvidenceDelivery(
                    delivery_id=f"deliv-{ver}-w1",
                    receipt_id=f"rec-{ver}-w1",
                    recipient="res_main",
                    result_kind=ResultKind.BENCHMARK_PARTIAL.value,
                    producer="operator",
                    timestamp=rt.clock.now_iso(),
                    version_id=ver,
                    artifact_id=art,
                    direction_id=direction,
                    command_id=cmd.head.command_id,
                    block_id="W1",
                    evidence_path="",
                    payload={"valid": True, "status": "completed", "cases": cases},
                )
            )
            rt.deliveries_log.append(
                EvidenceDelivery(
                    delivery_id=f"deliv-{ver}-comp",
                    receipt_id=f"rec-{ver}-comp",
                    recipient="judge",
                    result_kind=ResultKind.BENCHMARK_COMPLETE.value,
                    producer="operator",
                    timestamp=rt.clock.now_iso(),
                    version_id=ver,
                    artifact_id=art,
                    direction_id=direction,
                    command_id=cmd.head.command_id,
                    block_id=None,
                    evidence_path="",
                    payload={"valid": True, "all_correct": True, "geomean_speedup": gm},
                )
            )

        seed_code = "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self, chunk_size=64):\n        super().__init__()\n    def forward(self, k, w, u, g, initial_state, initial_state_indices):\n        return {'h': k, 'v_new': u, 'final_state': initial_state}\n"
        add_closed("V1", "art-v1", "V0", "atrex-gdn-main", seed_code + "# v1\n", 1.0, 1.0, 1.0)
        add_closed("V2", "art-v2", "V1", "route-low", seed_code + "# v2 low specialist\n", 8.9, 22.0, 4.5)
        add_closed("V3", "art-v3", "V2", "route-high", seed_code + "# v3 high specialist\n", 8.7, 15.0, 7.0)
        return rt, pack

    def test_cross_parent_synthesis_wires_secondary_parent_and_directive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)
            leader_calls: list[list] = []

            def handler(messages):
                leader_calls.append(messages)
                return {
                    "action": "cross_parent_synthesis",
                    "rationale": "V2 dominates low_hv (22x) while V3 dominates high_hv (7x)",
                    "direction_id": "route-high",
                    "primary_parent_version_id": "V2",
                    "secondary_parent_version_ids": ["V3"],
                    "target_regime": "high_hv_mid_state",
                    "guidance": "Dispatch V2 kernel for Hv<=10 and V3 kernel for Hv>10.",
                }

            llm = ScriptedDeepSeekClient(handler)
            ldr = LeaderResearcher(llm, task_pack=pack, review_interval=2, cooldown_versions=1)
            res_adapter = DeepSeekResearcherAdapter(llm, rt.leader, task_pack=pack)

            captured: dict = {}

            async def fake_generate(
                direction_id, deliveries, target, repair_context, parent_files,
                *, secondary_parent_files=None, strategic_directive=None,
            ):
                captured["direction_id"] = direction_id
                captured["target"] = target
                captured["parent_files"] = parent_files
                captured["secondary_parent_files"] = secondary_parent_files
                captured["strategic_directive"] = strategic_directive
                return True

            camp = RouteCampaign(rt, fake_generate, res_adapter, task_pack=pack, leader_researcher=ldr)
            # Pre-seed V1 and V2 into leader archive so V3 triggers pareto synthesis
            for vid, par, dir_id, gm in (("V1", "V0", "atrex-gdn-main", 1.0), ("V2", "V1", "route-low", 8.9)):
                cases, score, ok = camp._collect_version_cases_and_score(vid)
                ldr.on_version_closed(
                    version_id=vid, artifact_id=f"art-{vid.lower()}", parent_version_id=par,
                    direction_id=dir_id, cases=cases, global_geomean=score or gm,
                    all_correct=ok, failed=False, incumbent_version_id="V2",
                )

            asyncio.run(camp.advance(rt))

            self.assertEqual(len(leader_calls), 1)
            self.assertEqual(captured["target"].version_id, "V2")
            self.assertIsNotNone(captured["secondary_parent_files"])
            self.assertIn("V3", captured["secondary_parent_files"])
            self.assertIn("# v3 high specialist", captured["secondary_parent_files"]["V3"]["kernel.py"])
            self.assertEqual(captured["strategic_directive"]["action"], "cross_parent_synthesis")
            # Evidence audit persisted
            review_ev = rt.store.read_evidence("leader-review-0001")
            self.assertEqual(review_ev["applied"]["action"], "cross_parent_synthesis")

    def test_llm_adapters_accept_atomic_bundle_and_synthesis_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)
            seen_prompts: list[str] = []

            def handler(messages):
                seen_prompts.append(messages[0].content)
                if "KernelLab Coder" in messages[0].content:
                    return {
                        "artifact_id": "cand-synth",
                        "entrypoint": "kernel.py",
                        "files": {
                            "kernel.py": (
                                "import torch\nimport torch.nn as nn\n"
                                "class Model(nn.Module):\n"
                                "    def __init__(self, chunk_size=64):\n        super().__init__()\n"
                                "    def forward(self, k, w, u, g, initial_state, initial_state_indices):\n"
                                "        return {'h': k, 'v_new': u, 'final_state': initial_state}\n"
                            )
                        },
                    }
                return {
                    "observation": "obs",
                    "explanation": "exp",
                    "prediction": "pred",
                    "hypothesis": "coupled A+B+C",
                    "command_kind": "implement_kernel",
                    "instruction": "apply coupled bundle",
                    "deliverable": "kernel.py",
                    "allowed_paths": ["kernel.py"],
                    "workload_ids": [],
                    "preserve_target": False,
                }

            llm = ScriptedDeepSeekClient(handler)
            res = DeepSeekResearcherAdapter(llm, rt.leader, task_pack=pack)
            coder = DeepSeekCoderAdapter(llm, rt.coder, task_pack=pack)

            directive = {
                "action": "authorize_atomic_bundle",
                "coupled_changes": ["A: BV=64", "B: warps=8", "C: Triton copy"],
                "guidance": "Implement all 3 atomically.",
            }
            cmd, _, _ = asyncio.run(
                res.plan_from_evidence(
                    "res_main", "route-high", [], TargetRef("V2", "art-v2"),
                    parent_files={"kernel.py": "# v2"},
                    strategic_directive=directive,
                )
            )
            self.assertIn("lifted the single-change constraint", seen_prompts[0])
            evt, pkg, _ = asyncio.run(
                coder.implement(
                    cmd,
                    parent_files={"kernel.py": "# v2"},
                    secondary_parent_files={"V3": {"kernel.py": "# v3"}},
                    strategic_directive=directive,
                    content_addressed=True,
                )
            )
            self.assertIsNotNone(pkg)
            self.assertEqual(evt.event, "code_ready")
            self.assertIn("cross_parent_synthesis", seen_prompts[1])

    def test_staged_trajectory_pins_regressed_intermediate_parent_in_campaign(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)

            def handler(_messages):
                return {
                    "action": "start_staged_trajectory",
                    "trajectory_title": "A+B+C coupled pivot",
                    "rationale": "Single changes regress; 2-step trajectory crosses valley",
                    "direction_id": "route-high",
                    "primary_parent_version_id": "V2",
                    "target_regime": "high_hv_mid_state",
                    "min_retention_ratio": 0.85,
                    "steps": [
                        {"goal": "Step A: reshape tile to BV=64", "mechanism": "bv64"},
                        {"goal": "Step B: add warps=8 + Triton copy", "mechanism": "warps8_copy"},
                    ],
                }

            llm = ScriptedDeepSeekClient(handler)
            ldr = LeaderResearcher(llm, task_pack=pack, review_interval=2, cooldown_versions=1)
            res_adapter = DeepSeekResearcherAdapter(llm, rt.leader, task_pack=pack)
            calls: list[dict] = []

            async def fake_generate(
                direction_id, deliveries, target, repair_context, parent_files,
                *, secondary_parent_files=None, strategic_directive=None,
            ):
                calls.append({
                    "direction_id": direction_id,
                    "parent": target.version_id,
                    "directive": strategic_directive,
                })
                return True

            camp = RouteCampaign(rt, fake_generate, res_adapter, task_pack=pack, leader_researcher=ldr)
            for vid, par, dir_id, gm in (("V1", "V0", "atrex-gdn-main", 1.0), ("V2", "V1", "route-low", 8.9)):
                cases, score, ok = camp._collect_version_cases_and_score(vid)
                ldr.on_version_closed(
                    version_id=vid, artifact_id=f"art-{vid.lower()}", parent_version_id=par,
                    direction_id=dir_id, cases=cases, global_geomean=score or gm,
                    all_correct=ok, failed=False, incumbent_version_id="V2",
                )

            # Advance 1: Leader starts staged trajectory -> Step 1 runs on base V2
            asyncio.run(camp.advance(rt))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["parent"], "V2")
            self.assertEqual(calls[0]["directive"]["action"], "staged_trajectory")
            self.assertEqual(calls[0]["directive"]["step_index"], 1)

            # Simulate V4 (Step 1) closing with slight regression (8.1 < 8.9 incumbent, within 0.85x)
            lookup = rt.wiki.query("NVIDIA-L4", "route-high", ("atrex-gdn-state",), rt.clock.now_iso())
            cmd = rt.leader.build_command(
                kind=CommandKind.IMPLEMENT_KERNEL.value,
                research_id=rt.leader.next_research_id(),
                direction_id="route-high",
                target=TargetRef("V2", "art-v2"),
                hypothesis="step 1 bv64",
                evidence_refs=(lookup.lookup_id,),
                instruction="step 1",
                deliverable="kernel.py",
                reply_to="res_main",
                allowed_paths=("kernel.py",),
                preserve_target=False,
            )
            _, pkg4 = rt.submit_command_and_package(
                cmd,
                {
                    "artifact_id": "art-v4",
                    "entrypoint": "kernel.py",
                    "files": {
                        "kernel.py": (
                            "import torch\nimport torch.nn as nn\n"
                            "class Model(nn.Module):\n"
                            "    def __init__(self, chunk_size=64):\n        super().__init__()\n"
                            "    def forward(self, k, w, u, g, initial_state, initial_state_indices):\n"
                            "        return {'h': k, 'v_new': u, 'final_state': initial_state}\n# v4 step1\n"
                        )
                    },
                },
            )
            assert pkg4 is not None
            act = rt.controller.admit_next_version()
            assert act is not None
            act.status = "closed"
            act.close_reason = "completed"
            rt.controller.closed_versions["V4"] = act
            rt.controller.active_version = None
            rt.controller.version_seq = 4
            rt.deliveries_log.append(
                EvidenceDelivery(
                    delivery_id="deliv-V4-comp",
                    receipt_id="rec-V4-comp",
                    recipient="judge",
                    result_kind=ResultKind.BENCHMARK_COMPLETE.value,
                    producer="operator",
                    timestamp=rt.clock.now_iso(),
                    version_id="V4",
                    artifact_id="art-v4",
                    direction_id="route-high",
                    command_id=cmd.head.command_id,
                    block_id=None,
                    evidence_path="",
                    payload={"valid": True, "all_correct": True, "geomean_speedup": 8.1},
                )
            )

            # Advance 2: MUST pin parent=V4 (NOT revert to V2!) for Step 2
            asyncio.run(camp.advance(rt))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1]["parent"], "V4")
            self.assertEqual(calls[1]["directive"]["step_index"], 2)
            self.assertTrue(calls[1]["directive"]["is_final_step"])

    def test_consecutive_atomic_bundle_disallowed_and_escalates_to_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)
            call_num = [0]

            def handler(messages):
                call_num[0] += 1
                if call_num[0] == 1:
                    # Review 1: authorize_atomic_bundle (allowed first time)
                    return {
                        "action": "authorize_atomic_bundle",
                        "rationale": "Try 1-shot bundle first",
                        "direction_id": "route-high",
                        "primary_parent_version_id": "V2",
                        "coupled_changes": ["A: tile", "B: warps"],
                    }
                if call_num[0] == 2:
                    # Review 2 attempt 1: LLM lazily repeats authorize_atomic_bundle -> MUST be rejected!
                    return {
                        "action": "authorize_atomic_bundle",
                        "rationale": "Repeat bundle lazily",
                        "direction_id": "route-high",
                        "primary_parent_version_id": "V2",
                        "coupled_changes": ["A2", "B2"],
                    }
                # Review 2 attempt 2 (after rejection feedback): escalates to staged_trajectory!
                self.assertIn("previous_rejection", messages[-1].content)
                return {
                    "action": "start_staged_trajectory",
                    "trajectory_title": "Escalated 2-step trajectory",
                    "rationale": "Escalate after bundle failed to promote",
                    "direction_id": "route-high",
                    "primary_parent_version_id": "V2",
                    "steps": [
                        {"goal": "Step A: structural enabler", "mechanism": "enabler"},
                        {"goal": "Step B: payoff transform", "mechanism": "payoff"},
                    ],
                }

            llm = ScriptedDeepSeekClient(handler)
            ldr = LeaderResearcher(llm, task_pack=pack)
            r1 = asyncio.run(ldr.review(rt, "periodic_interval_3_versions"))
            self.assertIsNotNone(r1)
            assert r1 is not None
            self.assertEqual(r1["action"], "authorize_atomic_bundle")

            # No promotion occurred -> next review must disallow authorize_atomic_bundle and retry into trajectory
            r2 = asyncio.run(ldr.review(rt, "global_stagnation_3_versions"))
            self.assertIsNotNone(r2)
            assert r2 is not None
            self.assertEqual(r2["action"], "start_staged_trajectory")
            self.assertIsNotNone(ldr.trajectories.active)
            self.assertEqual(call_num[0], 3)

    def test_silence_gates_periodic_6_dominant_regime_35pct_and_1p5pct_synthesis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)
            llm = ScriptedDeepSeekClient(lambda _: {"action": "focus_regime"})
            ldr = LeaderResearcher(llm, task_pack=pack)

            self.assertEqual(ldr.review_interval, 6)
            self.assertAlmostEqual(ldr.archive.oracle_gain_threshold, 0.015)
            self.assertAlmostEqual(ldr.dominant_regime_share_pct, 35.0)
            self.assertEqual(ldr.dominant_regime_stagnation_versions, 3)

            workloads = pack.load_workloads()

            def cases_for(low_sp: float, mid_sp: float, huge_sp: float) -> list[dict]:
                out = []
                for row in workloads:
                    reg = ldr.classifier.classify(row["uuid"])
                    sp = {
                        "low_hv_ultra_long_t": low_sp,
                        "low_hv_short_t": low_sp,
                        "high_hv_mid_state": mid_sp,
                        "high_hv_huge_state": huge_sp,
                    }[reg]
                    out.append({"uuid": row["uuid"], "correct": True, "baseline_ms": 100.0, "candidate_ms": 100.0 / sp})
                return out

            def record_climb(vid: str, par: str, low_sp: float, mid_sp: float, huge_sp: float, inc: str) -> None:
                cs = cases_for(low_sp, mid_sp, huge_sp)
                import math
                exact_gm = math.exp(sum(math.log(c["baseline_ms"] / c["candidate_ms"]) for c in cs) / len(cs))
                ldr.on_version_closed(
                    version_id=vid, artifact_id=f"a-{vid}", parent_version_id=par, direction_id="route-low",
                    cases=cs, global_geomean=exact_gm, all_correct=True, failed=False, incumbent_version_id=inc,
                )
                rt.controller.global_best_version_id = inc

            # V1..V4 climbing on low_hv while high_hv_mid_state (~70% latency share) stagnates
            record_climb("V1", "V0", 1.0, 1.0, 1.0, "V1")
            record_climb("V2", "V1", 15.0, 4.0, 4.0, "V2")
            # Only 2 closed, periodic=6, stagnant=0 -> stays silent
            ok, reason = ldr.should_review(rt)
            self.assertFalse(ok)
            self.assertEqual(reason, "cooldown")

            # V3 improves low_hv -> incumbent promoted (no global stagnation!), high_hv stagnant_versions=1
            record_climb("V3", "V2", 18.0, 4.0, 4.0, "V3")
            # V4 improves low_hv -> incumbent promoted, high_hv stagnant_versions=2 (still < 3 -> silent!)
            record_climb("V4", "V3", 20.0, 4.0, 4.0, "V4")
            ok, reason = ldr.should_review(rt)
            self.assertFalse(ok)
            self.assertEqual(reason, "cooldown")

            # V5 improves low_hv again -> incumbent promoted, but high_hv_mid_state (>35% share) hits stagnant_versions=3!
            record_climb("V5", "V4", 22.0, 4.0, 4.0, "V5")
            ok, reason = ldr.should_review(rt)
            self.assertTrue(ok)
            self.assertTrue(reason.startswith("dominant_regime_stagnation:high_hv_mid_state:3v:"))

            # Oracle synthesis below 1.5% is NOT actionable, >= 1.5% IS actionable
            ldr2 = LeaderResearcher(llm, task_pack=pack)
            cs_v2 = cases_for(20.0, 5.0, 5.0)
            import math
            gm_v2 = math.exp(sum(math.log(c["baseline_ms"] / c["candidate_ms"]) for c in cs_v2) / len(cs_v2))
            ldr2.on_version_closed(
                version_id="V2", artifact_id="a2", parent_version_id="V1", direction_id="route-low",
                cases=cs_v2, global_geomean=gm_v2, all_correct=True, failed=False, incumbent_version_id="V2",
            )
            cs_v3 = cases_for(19.5, 5.05, 5.0)
            gm_v3 = math.exp(sum(math.log(c["baseline_ms"] / c["candidate_ms"]) for c in cs_v3) / len(cs_v3))
            ldr2.on_version_closed(
                version_id="V3", artifact_id="a3", parent_version_id="V2", direction_id="route-high",
                cases=cs_v3, global_geomean=gm_v3, all_correct=True, failed=False, incumbent_version_id="V2",
            )
            opp_small = ldr2.archive.oracle_synthesis_opportunity("V2")
            self.assertIsNotNone(opp_small)
            assert opp_small is not None
            self.assertFalse(opp_small["actionable"])
            self.assertFalse(ldr2._pending_pareto_breakthrough)

            cs_v4 = cases_for(18.0, 5.8, 5.5)
            gm_v4 = math.exp(sum(math.log(c["baseline_ms"] / c["candidate_ms"]) for c in cs_v4) / len(cs_v4))
            ldr2.on_version_closed(
                version_id="V4", artifact_id="a4", parent_version_id="V2", direction_id="route-high",
                cases=cs_v4, global_geomean=gm_v4, all_correct=True, failed=False, incumbent_version_id="V2",
            )
            opp_big = ldr2.archive.oracle_synthesis_opportunity("V2")
            self.assertIsNotNone(opp_big)
            assert opp_big is not None
            self.assertTrue(opp_big["actionable"])
            self.assertTrue(ldr2._pending_pareto_breakthrough)

    def test_invalid_leader_proposal_safely_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rt, pack = self._setup_runtime_with_closed_versions(tmpdir)
            llm = ScriptedDeepSeekClient(lambda _: {
                "action": "start_staged_trajectory",
                "direction_id": "route-high",
                "primary_parent_version_id": "V999",
                "steps": [{"goal": "only one step is invalid"}],
            })
            ldr = LeaderResearcher(llm, task_pack=pack)
            applied = asyncio.run(ldr.review(rt, "periodic_interval_3_versions"))
            self.assertIsNone(applied)
            self.assertIsNone(ldr.trajectories.active)


if __name__ == "__main__":
    unittest.main()
