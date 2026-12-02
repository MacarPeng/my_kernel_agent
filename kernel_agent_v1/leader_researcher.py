"""Leader Researcher: strategic portfolio coordinator for KernelLab.

Sits above Design Researcher (tactical kernel changes) and Diagnosis Researcher
(hardware/NCU forensics) on a slow, event-driven cadence without blocking the
single-GPU async pipeline or bypassing Judge adjudication authority.

Solves two structural failure modes of greedy single-step search:
1. Regime Imbalance: tracks per-regime Pareto specialists (RegimeParetoArchive)
   and coordinates targeted regime focus or cross-parent dispatch synthesis.
2. Epistasis Valleys (A, B, C individually regress/neutral, A+B+C wins):
   manages non-greedy multi-step staged trajectories (pinning intermediate
   enabling parents with bounded regression allowance and strict stop-loss) as
   well as Leader-authorized atomic coupled bundles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import sys
from typing import TYPE_CHECKING, Any
from urllib.error import URLError

from kernel_agent_v1.llm import LLMClient, LLMMessage, LLMResponseFormatError, _complete_json
from kernel_agent_v1.plugins.task import RegimeRuleSpec, TaskPack
from kernel_agent_v1.protocol import RouteStatus

if TYPE_CHECKING:
    from kernel_agent_v1.runtime import KernelLabRuntime


VALID_LEADER_ACTIONS = frozenset({
    "focus_regime",
    "start_staged_trajectory",
    "authorize_atomic_bundle",
    "cross_parent_synthesis",
    "reprioritize_or_pivot",
})


def _geomean(values: list[float]) -> float:
    if not values:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))


def _resolve_field(row: dict[str, Any], field_path: str) -> Any:
    cur: Any = row
    for part in field_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _eval_op(lhs: Any, op: str, rhs: float) -> bool:
    if lhs is None:
        return False
    try:
        val = float(lhs)
    except (TypeError, ValueError):
        return False
    if op == "<=":
        return val <= rhs
    if op == "<":
        return val < rhs
    if op == ">=":
        return val >= rhs
    if op == ">":
        return val > rhs
    if op == "==":
        return abs(val - rhs) <= 1e-9
    if op == "!=":
        return abs(val - rhs) > 1e-9
    return False


class RegimeClassifier:
    """Two-tier task-agnostic workload regime partitioner.

    Tier 1: Uses declarative `TaskSpec.regimes` when supplied by the TaskPack.
    Tier 2: Zero-config fallback that partitions workloads deterministically into
    baseline-latency terciles (`small_latency`, `medium_latency`, `large_latency`)
    once the first complete measurement arrives (or evenly by workload order if
    timings are unavailable).
    """

    def __init__(
        self,
        workloads: list[dict[str, Any]] | None = None,
        rules: tuple[RegimeRuleSpec, ...] = (),
    ) -> None:
        self.workloads: list[dict[str, Any]] = list(workloads or ())
        self.rules: tuple[RegimeRuleSpec, ...] = tuple(rules)
        self.descriptions: dict[str, str] = {r.regime_id: r.description for r in self.rules}
        self._uid_to_regime: dict[str, str] = {}
        self._frozen = False
        if self.rules and self.workloads:
            self._build_from_rules()

    def _build_from_rules(self) -> None:
        mapping: dict[str, str] = {}
        for row in self.workloads:
            uid = str(row.get("uuid", ""))
            if not uid:
                continue
            matched = "other"
            for rule in self.rules:
                if all(_eval_op(_resolve_field(row, f), op, v) for f, op, v in rule.conditions):
                    matched = rule.regime_id
                    break
            mapping[uid] = matched
        if mapping:
            self._uid_to_regime = mapping
            self._frozen = True

    def ensure_initialized(self, cases: list[dict[str, Any]]) -> None:
        if self._frozen:
            return
        if self.rules and self.workloads:
            self._build_from_rules()
            return
        # Zero-config Tier 2 fallback: deterministic baseline-latency terciles
        scored: list[tuple[float, str]] = []
        seen: set[str] = set()
        for c in cases:
            uid = str(c.get("uuid", ""))
            if not uid or uid in seen:
                continue
            seen.add(uid)
            base_ms = float(c.get("baseline_ms") or c.get("candidate_ms") or 1.0)
            scored.append((base_ms, uid))
        if not scored:
            return
        scored.sort(key=lambda item: (item[0], item[1]))
        n = len(scored)
        if n < 3:
            for _, uid in scored:
                self._uid_to_regime[uid] = "all_workloads"
            self.descriptions["all_workloads"] = "All task workloads"
        else:
            t1 = n // 3
            t2 = (2 * n) // 3
            for idx, (_, uid) in enumerate(scored):
                if idx < t1:
                    self._uid_to_regime[uid] = "small_latency"
                elif idx < t2:
                    self._uid_to_regime[uid] = "medium_latency"
                else:
                    self._uid_to_regime[uid] = "large_latency"
            self.descriptions.update({
                "small_latency": "Bottom tercile by baseline latency (launch/overhead sensitive)",
                "medium_latency": "Middle tercile by baseline latency",
                "large_latency": "Top tercile by baseline latency (throughput/memory-traffic dominant)",
            })
        self._frozen = True

    def classify(self, uid: str) -> str:
        return self._uid_to_regime.get(uid, "other")

    def regimes_map(self) -> dict[str, tuple[str, ...]]:
        buckets: dict[str, list[str]] = {}
        for uid, reg in self._uid_to_regime.items():
            buckets.setdefault(reg, []).append(uid)
        return {k: tuple(sorted(v)) for k, v in sorted(buckets.items())}


@dataclass
class RegimeSpecialist:
    regime_id: str
    description: str
    workload_ids: tuple[str, ...]
    best_version_id: str | None = None
    best_artifact_id: str | None = None
    best_geomean_speedup: float = 0.0
    incumbent_geomean_speedup: float = 0.0
    incumbent_latency_share_pct: float = 0.0
    stagnant_versions: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_id": self.regime_id,
            "description": self.description,
            "workload_count": len(self.workload_ids),
            "best_version_id": self.best_version_id,
            "best_artifact_id": self.best_artifact_id,
            "best_geomean_speedup": round(self.best_geomean_speedup, 4),
            "incumbent_geomean_speedup": round(self.incumbent_geomean_speedup, 4),
            "incumbent_latency_share_pct": round(self.incumbent_latency_share_pct, 2),
            "stagnant_versions": self.stagnant_versions,
        }


@dataclass
class VersionLineageEntry:
    version_id: str
    artifact_id: str
    parent_version_id: str | None
    direction_id: str
    status: str  # "completed" | "failed"
    all_geomean: float | None = None
    per_regime_geomean: dict[str, float] = field(default_factory=dict)
    summary: str = ""
    trajectory_id: str | None = None
    trajectory_step: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "parent": self.parent_version_id,
            "direction_id": self.direction_id,
            "status": self.status,
            "all_gm": round(self.all_geomean, 4) if self.all_geomean is not None else None,
            "per_regime_gm": {k: round(v, 4) for k, v in self.per_regime_geomean.items()},
            "summary": self.summary[:160],
            **(
                {"trajectory_id": self.trajectory_id, "step": self.trajectory_step}
                if self.trajectory_id
                else {}
            ),
        }


class RegimeParetoArchive:
    """Maintains per-regime specialists, latency shares, and oracle synthesis potential."""

    def __init__(self, classifier: RegimeClassifier, *, oracle_gain_threshold: float = 0.015) -> None:
        self.classifier = classifier
        self.oracle_gain_threshold = oracle_gain_threshold
        self.specialists: dict[str, RegimeSpecialist] = {}
        self.version_regime_scores: dict[str, dict[str, float]] = {}
        self.version_regime_latency_ms: dict[str, dict[str, float]] = {}
        self.version_all_scores: dict[str, float] = {}
        self.lineage: list[VersionLineageEntry] = []

    def record_failed_version(
        self,
        *,
        version_id: str,
        artifact_id: str,
        parent_version_id: str | None,
        direction_id: str,
        failure_summary: str,
        trajectory_id: str | None = None,
        trajectory_step: int | None = None,
    ) -> None:
        self.lineage.append(
            VersionLineageEntry(
                version_id=version_id,
                artifact_id=artifact_id,
                parent_version_id=parent_version_id,
                direction_id=direction_id,
                status="failed",
                summary=failure_summary,
                trajectory_id=trajectory_id,
                trajectory_step=trajectory_step,
            )
        )

    def record_completed_version(
        self,
        *,
        version_id: str,
        artifact_id: str,
        parent_version_id: str | None,
        direction_id: str,
        cases: list[dict[str, Any]],
        global_geomean: float,
        incumbent_version_id: str | None,
        summary: str = "",
        trajectory_id: str | None = None,
        trajectory_step: int | None = None,
    ) -> list[str]:
        """Record a completed, all-correct version and return regimes where Pareto frontier improved."""
        self.classifier.ensure_initialized(cases)
        regimes_map = self.classifier.regimes_map()
        for reg_id, uids in regimes_map.items():
            if reg_id not in self.specialists:
                self.specialists[reg_id] = RegimeSpecialist(
                    regime_id=reg_id,
                    description=self.classifier.descriptions.get(reg_id, ""),
                    workload_ids=uids,
                )

        ratios_by_reg: dict[str, list[float]] = {}
        cand_ms_by_reg: dict[str, float] = {}
        for c in cases:
            uid = str(c.get("uuid", ""))
            if not uid:
                continue
            reg_id = self.classifier.classify(uid)
            if reg_id not in self.specialists:
                self.specialists[reg_id] = RegimeSpecialist(
                    regime_id=reg_id,
                    description=self.classifier.descriptions.get(reg_id, ""),
                    workload_ids=(uid,),
                )
            base_ms = float(c.get("baseline_ms") or 0.0)
            cand_ms = float(c.get("candidate_ms") or 0.0)
            if base_ms > 0 and cand_ms > 0:
                ratios_by_reg.setdefault(reg_id, []).append(base_ms / cand_ms)
                cand_ms_by_reg[reg_id] = cand_ms_by_reg.get(reg_id, 0.0) + cand_ms

        per_reg_gm = {reg_id: _geomean(rs) for reg_id, rs in ratios_by_reg.items() if rs}
        self.version_regime_scores[version_id] = per_reg_gm
        self.version_regime_latency_ms[version_id] = cand_ms_by_reg
        self.version_all_scores[version_id] = global_geomean

        improved_regimes: list[str] = []
        for reg_id, sp in self.specialists.items():
            score = per_reg_gm.get(reg_id)
            if score is None:
                continue
            if sp.best_version_id is None or score > sp.best_geomean_speedup * 1.005:
                sp.best_version_id = version_id
                sp.best_artifact_id = artifact_id
                sp.best_geomean_speedup = score
                sp.stagnant_versions = 0
                improved_regimes.append(reg_id)
            else:
                sp.stagnant_versions += 1

        self.refresh_incumbent_view(incumbent_version_id)
        self.lineage.append(
            VersionLineageEntry(
                version_id=version_id,
                artifact_id=artifact_id,
                parent_version_id=parent_version_id,
                direction_id=direction_id,
                status="completed",
                all_geomean=global_geomean,
                per_regime_geomean=per_reg_gm,
                summary=summary,
                trajectory_id=trajectory_id,
                trajectory_step=trajectory_step,
            )
        )
        return improved_regimes

    def refresh_incumbent_view(self, incumbent_version_id: str | None) -> None:
        if not incumbent_version_id:
            return
        inc_scores = self.version_regime_scores.get(incumbent_version_id, {})
        inc_lat = self.version_regime_latency_ms.get(incumbent_version_id, {})
        total_ms = sum(inc_lat.values())
        for reg_id, sp in self.specialists.items():
            if reg_id in inc_scores:
                sp.incumbent_geomean_speedup = inc_scores[reg_id]
            if total_ms > 0 and reg_id in inc_lat:
                sp.incumbent_latency_share_pct = 100.0 * inc_lat[reg_id] / total_ms

    def oracle_synthesis_opportunity(self, incumbent_version_id: str | None) -> dict[str, Any] | None:
        """Compute theoretical hybrid geomean if distinct specialist versions are dispatched by regime."""
        if not self.specialists or not incumbent_version_id:
            return None
        inc_all = self.version_all_scores.get(incumbent_version_id)
        if not inc_all or inc_all <= 0:
            return None

        distinct_parents: set[str] = set()
        weighted_log = 0.0
        total_w = 0
        contributors: list[dict[str, Any]] = []
        for reg_id, sp in sorted(self.specialists.items()):
            if sp.best_version_id is None or sp.best_geomean_speedup <= 0:
                continue
            w = max(1, len(sp.workload_ids))
            distinct_parents.add(sp.best_version_id)
            weighted_log += w * math.log(sp.best_geomean_speedup)
            total_w += w
            contributors.append({
                "regime_id": reg_id,
                "specialist_version_id": sp.best_version_id,
                "specialist_gm": round(sp.best_geomean_speedup, 4),
                "incumbent_gm": round(sp.incumbent_geomean_speedup, 4),
                "workload_count": len(sp.workload_ids),
            })

        if len(distinct_parents) < 2 or total_w == 0:
            return None
        oracle_gm = math.exp(weighted_log / total_w)
        gain_ratio = oracle_gm / inc_all
        return {
            "incumbent_version_id": incumbent_version_id,
            "incumbent_gm": round(inc_all, 4),
            "oracle_hybrid_gm": round(oracle_gm, 4),
            "expected_gain_ratio": round(gain_ratio, 4),
            "actionable": gain_ratio >= (1.0 + self.oracle_gain_threshold),
            "contributors": contributors,
        }

    def scorecard(self, incumbent_version_id: str | None) -> dict[str, Any]:
        self.refresh_incumbent_view(incumbent_version_id)
        return {
            "regimes": [sp.to_dict() for _, sp in sorted(self.specialists.items())],
            "synthesis_opportunity": self.oracle_synthesis_opportunity(incumbent_version_id),
        }


@dataclass
class TrajectoryStep:
    step_index: int
    goal: str
    mechanism: str
    expected_intermediate_effect: str = ""
    produced_version_id: str | None = None
    produced_geomean: float | None = None
    status: str = "pending"  # "pending" | "completed" | "failed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrajectoryPlan:
    trajectory_id: str
    direction_id: str
    title: str
    rationale: str
    base_version_id: str
    base_geomean: float
    steps: list[TrajectoryStep]
    target_regime: str | None = None
    min_retention_ratio: float = 0.85
    max_step_repairs: int = 2
    current_step_index: int = 0
    current_parent_version_id: str = ""
    step_repairs_used: int = 0
    status: str = "active"  # "active" | "completed" | "aborted"
    abort_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.current_parent_version_id:
            self.current_parent_version_id = self.base_version_id

    @property
    def current_step(self) -> TrajectoryStep | None:
        if self.status != "active" or self.current_step_index >= len(self.steps):
            return None
        return self.steps[self.current_step_index]

    @property
    def is_final_step(self) -> bool:
        return self.current_step_index == len(self.steps) - 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "direction_id": self.direction_id,
            "title": self.title,
            "rationale": self.rationale,
            "base_version_id": self.base_version_id,
            "base_geomean": round(self.base_geomean, 4),
            "target_regime": self.target_regime,
            "min_retention_ratio": self.min_retention_ratio,
            "max_step_repairs": self.max_step_repairs,
            "current_step_index": self.current_step_index,
            "current_parent_version_id": self.current_parent_version_id,
            "step_repairs_used": self.step_repairs_used,
            "status": self.status,
            "abort_reason": self.abort_reason,
            "steps": [s.to_dict() for s in self.steps],
        }


class TrajectoryManager:
    """State machine managing non-greedy multi-step coupled trajectories (A -> A+B -> A+B+C)."""

    def __init__(self) -> None:
        self._seq = 0
        self.active: TrajectoryPlan | None = None
        self.history: list[TrajectoryPlan] = []
        self.just_ended: TrajectoryPlan | None = None

    def start(
        self,
        *,
        direction_id: str,
        title: str,
        rationale: str,
        base_version_id: str,
        base_geomean: float,
        steps: list[dict[str, Any]],
        target_regime: str | None = None,
        min_retention_ratio: float = 0.85,
        max_step_repairs: int = 2,
    ) -> TrajectoryPlan:
        if self.active is not None:
            self.abort("superseded_by_new_trajectory")
        self._seq += 1
        plan = TrajectoryPlan(
            trajectory_id=f"traj-{self._seq:03d}",
            direction_id=direction_id,
            title=title,
            rationale=rationale,
            base_version_id=base_version_id,
            base_geomean=max(base_geomean, 1e-6),
            steps=[
                TrajectoryStep(
                    step_index=idx,
                    goal=str(s["goal"]).strip(),
                    mechanism=str(s.get("mechanism", s["goal"])).strip(),
                    expected_intermediate_effect=str(s.get("expected_intermediate_effect", "")).strip(),
                )
                for idx, s in enumerate(steps)
            ],
            target_regime=target_regime,
            min_retention_ratio=max(0.5, min(float(min_retention_ratio), 1.0)),
            max_step_repairs=max(1, min(int(max_step_repairs), 3)),
        )
        self.active = plan
        self.just_ended = None
        return plan

    def abort(self, reason: str) -> TrajectoryPlan | None:
        if self.active is None:
            return None
        plan = self.active
        plan.status = "aborted"
        plan.abort_reason = reason
        self.history.append(plan)
        self.just_ended = plan
        self.active = None
        return plan

    def on_version_closed(
        self,
        *,
        version_id: str,
        geomean_speedup: float | None,
        all_correct: bool,
        failed: bool,
    ) -> str:
        """Update active trajectory upon version close.

        Returns one of: 'none', 'repair', 'advance', 'completed', 'aborted'.
        """
        if self.active is None:
            return "none"
        plan = self.active
        step = plan.current_step
        if step is None:
            return "none"

        if failed or not all_correct or geomean_speedup is None:
            plan.step_repairs_used += 1
            if plan.step_repairs_used > plan.max_step_repairs:
                step.status = "failed"
                self.abort(f"step_{step.step_index + 1}_repair_limit_exceeded")
                return "aborted"
            return "repair"

        # Intermediate step retention guardrail (prevents catastrophic structural derailment)
        if not plan.is_final_step:
            min_allowed = plan.base_geomean * plan.min_retention_ratio
            if geomean_speedup < min_allowed:
                step.produced_version_id = version_id
                step.produced_geomean = geomean_speedup
                step.status = "failed"
                self.abort(
                    f"step_{step.step_index + 1}_severe_regression:"
                    f"{geomean_speedup:.4f}<{min_allowed:.4f}"
                )
                return "aborted"

        # Step passed! Pin parent to this version for the next step (non-greedy carry-over)
        step.produced_version_id = version_id
        step.produced_geomean = geomean_speedup
        step.status = "completed"
        plan.current_parent_version_id = version_id
        plan.step_repairs_used = 0
        plan.current_step_index += 1

        if plan.current_step_index >= len(plan.steps):
            plan.status = "completed"
            self.history.append(plan)
            self.just_ended = plan
            self.active = None
            return "completed"
        return "advance"

    def active_step_directive(self) -> dict[str, Any] | None:
        plan = self.active
        if plan is None or plan.current_step is None:
            return None
        step = plan.current_step
        return {
            "action": "staged_trajectory",
            "trajectory_id": plan.trajectory_id,
            "trajectory_title": plan.title,
            "rationale": plan.rationale,
            "target_regime": plan.target_regime,
            "direction_id": plan.direction_id,
            "step_index": step.step_index + 1,
            "total_steps": len(plan.steps),
            "is_final_step": plan.is_final_step,
            "pinned_parent_version_id": plan.current_parent_version_id,
            "base_version_id": plan.base_version_id,
            "current_step_goal": step.goal,
            "current_step_mechanism": step.mechanism,
            "completed_steps": [
                {
                    "step": s.step_index + 1,
                    "goal": s.goal,
                    "version_id": s.produced_version_id,
                    "geomean": round(s.produced_geomean, 4) if s.produced_geomean else None,
                }
                for s in plan.steps[: step.step_index]
            ],
            "remaining_steps": [
                {"step": s.step_index + 1, "goal": s.goal}
                for s in plan.steps[step.step_index + 1 :]
            ],
        }


@dataclass
class PendingDirective:
    review_id: str
    action: str
    direction_id: str
    primary_parent_version_id: str
    secondary_parent_version_ids: tuple[str, ...] = ()
    target_regime: str | None = None
    rationale: str = ""
    guidance: str = ""
    coupled_changes: tuple[str, ...] = ()
    remaining_uses: int = 1
    regime_context: dict[str, Any] | None = None

    def to_design_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "review_id": self.review_id,
            "action": self.action,
            "direction_id": self.direction_id,
            "primary_parent_version_id": self.primary_parent_version_id,
            "rationale": self.rationale,
            "guidance": self.guidance,
        }
        if self.target_regime:
            payload["target_regime"] = self.target_regime
        if self.secondary_parent_version_ids:
            payload["secondary_parent_version_ids"] = list(self.secondary_parent_version_ids)
        if self.coupled_changes:
            payload["coupled_changes"] = list(self.coupled_changes)
        if self.regime_context:
            payload["regime_context"] = self.regime_context
        return payload


class LeaderResearcher:
    """Slow-cadence strategic coordinator over Design & Diagnosis Researchers."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        task_pack: TaskPack | None = None,
        review_interval: int = 6,
        cooldown_versions: int = 2,
        stagnation_trigger: int = 3,
        oracle_gain_threshold: float = 0.015,
        dominant_regime_share_pct: float = 35.0,
        dominant_regime_stagnation_versions: int = 3,
    ) -> None:
        self.llm = llm
        self.task_pack = task_pack
        self.review_interval = max(2, int(review_interval))
        self.cooldown_versions = max(1, int(cooldown_versions))
        self.stagnation_trigger = max(2, int(stagnation_trigger))
        self.dominant_regime_share_pct = max(0.0, float(dominant_regime_share_pct))
        self.dominant_regime_stagnation_versions = max(1, int(dominant_regime_stagnation_versions))

        workloads = task_pack.load_workloads() if task_pack is not None else []
        rules = task_pack.spec.regimes if task_pack is not None else ()
        self.classifier = RegimeClassifier(workloads=workloads, rules=rules)
        self.archive = RegimeParetoArchive(
            self.classifier, oracle_gain_threshold=oracle_gain_threshold
        )
        self.trajectories = TrajectoryManager()

        self.pending_directive: PendingDirective | None = None
        self.review_seq = 0
        self.reviews_history: list[dict[str, Any]] = []
        self.action_counts: dict[str, int] = {}
        self._closed_count = 0
        self._last_review_closed_count = 0
        self._versions_since_promotion = 0
        self._last_best_version_id: str | None = None
        self._pending_pareto_breakthrough = False
        self._last_trajectory_event: str = "none"
        self._last_applied_action: str | None = None
        self._last_action_promoted: bool = True

    def on_version_closed(
        self,
        *,
        version_id: str,
        artifact_id: str,
        parent_version_id: str | None,
        direction_id: str,
        cases: list[dict[str, Any]],
        global_geomean: float | None,
        all_correct: bool,
        failed: bool,
        incumbent_version_id: str | None,
        summary: str = "",
    ) -> str:
        """Update RegimeParetoArchive, stagnation counters, and active TrajectoryManager."""
        self._closed_count += 1

        traj_id = self.trajectories.active.trajectory_id if self.trajectories.active else None
        traj_step = (
            self.trajectories.active.current_step_index + 1
            if self.trajectories.active is not None
            else None
        )

        # Update promotion stagnation counter
        if incumbent_version_id and incumbent_version_id != self._last_best_version_id:
            self._last_best_version_id = incumbent_version_id
            self._versions_since_promotion = 0
            self._last_action_promoted = True
        elif version_id != "V1":
            self._versions_since_promotion += 1

        if failed or not all_correct or global_geomean is None:
            self.archive.record_failed_version(
                version_id=version_id,
                artifact_id=artifact_id,
                parent_version_id=parent_version_id,
                direction_id=direction_id,
                failure_summary=summary or "candidate_failed",
                trajectory_id=traj_id,
                trajectory_step=traj_step,
            )
        else:
            improved_regimes = self.archive.record_completed_version(
                version_id=version_id,
                artifact_id=artifact_id,
                parent_version_id=parent_version_id,
                direction_id=direction_id,
                cases=cases,
                global_geomean=global_geomean,
                incumbent_version_id=incumbent_version_id,
                summary=summary,
                trajectory_id=traj_id,
                trajectory_step=traj_step,
            )
            if improved_regimes:
                opp = self.archive.oracle_synthesis_opportunity(incumbent_version_id)
                if opp and opp.get("actionable"):
                    self._pending_pareto_breakthrough = True

        self._last_trajectory_event = self.trajectories.on_version_closed(
            version_id=version_id,
            geomean_speedup=global_geomean,
            all_correct=all_correct,
            failed=failed,
        )
        return self._last_trajectory_event

    def _dominant_stagnant_regime(
        self, incumbent_version_id: str | None
    ) -> RegimeSpecialist | None:
        """Return the highest-latency-share regime meeting the prolonged bottleneck threshold.

        Silence is broken only when a core regime holding >= dominant_regime_share_pct (default 35%)
        of total incumbent latency has stagnated for >= dominant_regime_stagnation_versions (default 3).
        """
        self.archive.refresh_incumbent_view(incumbent_version_id)
        candidates = [
            sp
            for sp in self.archive.specialists.values()
            if sp.incumbent_latency_share_pct >= self.dominant_regime_share_pct
            and sp.stagnant_versions >= self.dominant_regime_stagnation_versions
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda sp: (sp.incumbent_latency_share_pct, sp.stagnant_versions))

    def should_review(self, rt: KernelLabRuntime, *, repairing: bool = False) -> tuple[bool, str]:
        """Event-driven slow-cadence trigger policy."""
        if repairing:
            return False, "repairing_current_candidate"
        if rt.controller.ledger.model_cost_used >= rt.config.budgets.total_model_budget_cost:
            return False, "model_budget_exhausted"
        if rt.controller.version_search_finished or rt.controller.ledger.admission_frozen:
            return False, "search_finished"
        # Do not interfere mid-trajectory; let the trajectory finish or abort first
        if self.trajectories.active is not None:
            return False, "trajectory_in_progress"
        # Wait until at least V1 (seed) + 1 real candidate (V2) have closed
        if self._closed_count < 2:
            return False, "warmup_before_first_candidate"

        # Immediate trigger when a trajectory just completed or aborted
        if self._last_trajectory_event in ("completed", "aborted"):
            return True, f"trajectory_{self._last_trajectory_event}"

        since_last = self._closed_count - self._last_review_closed_count
        if since_last >= self.cooldown_versions:
            if self._pending_pareto_breakthrough:
                return True, "regime_pareto_synthesis_opportunity"
            dom = self._dominant_stagnant_regime(rt.controller.global_best_version_id)
            if dom is not None:
                return (
                    True,
                    f"dominant_regime_stagnation:{dom.regime_id}:"
                    f"{dom.stagnant_versions}v:{dom.incumbent_latency_share_pct:.1f}pct",
                )
            if self._versions_since_promotion >= self.stagnation_trigger:
                return True, f"global_stagnation_{self._versions_since_promotion}_versions"
        if since_last >= self.review_interval:
            return True, f"periodic_interval_{since_last}_versions"
        return False, "cooldown"

    def _build_hardware_digest(self, rt: KernelLabRuntime) -> list[dict[str, Any]]:
        digest: list[dict[str, Any]] = []
        # Pull most recent parsed NCU measurements and diagnosis conclusions (compact!)
        for entry in list(rt.wiki.diagnoses.values())[-6:]:
            digest.append({
                "receipt_id": entry.get("receipt_id"),
                "version_id": entry.get("version_id"),
                "block_id": entry.get("block_id"),
                "observation": str(entry.get("observation", ""))[:220],
                "design_impact": str(entry.get("design_impact", ""))[:220],
            })
        return digest

    def _policy_constraints(self, incumbent_version_id: str | None) -> tuple[list[str], str | None]:
        """Compute hard disallowed actions and recommended escalation for the upcoming review."""
        disallowed: list[str] = []
        recommended: str | None = None

        # Prevent repeating authorize_atomic_bundle when the previous bundle did not promote
        if self._last_applied_action == "authorize_atomic_bundle" and not self._last_action_promoted:
            disallowed.append("authorize_atomic_bundle")

        opp = self.archive.oracle_synthesis_opportunity(incumbent_version_id)
        if opp and opp.get("actionable"):
            recommended = "cross_parent_synthesis"
        elif "authorize_atomic_bundle" in disallowed or self._versions_since_promotion >= self.stagnation_trigger:
            recommended = "start_staged_trajectory"
        return disallowed, recommended

    def build_strategic_context(
        self, rt: KernelLabRuntime, trigger_reason: str
    ) -> dict[str, Any]:
        controller = rt.controller
        tree = rt.wiki.route_tree
        inc_ver = controller.global_best_version_id
        now_s = rt.clock.now()
        budgets = rt.config.budgets
        disallowed_actions, recommended_escalation = self._policy_constraints(inc_ver)

        routes_summary = {
            key: {
                "status": node.status,
                "priority": round(node.priority, 3),
                "best_version_id": node.best_version_id,
                "best_score": round(node.best_score, 4) if node.best_score is not None else None,
                "stagnation_count": node.stagnation_count,
                "pause_reason": node.pause_reason,
                "hypothesis": node.hypothesis[:160],
            }
            for key, node in tree.routes.items()
            if node.parent_direction_id is not None
        }
        closed_completed_versions = [
            e.version_id for e in self.archive.lineage if e.status == "completed"
        ]
        dom_stagnant = self._dominant_stagnant_regime(inc_ver)
        ctx: dict[str, Any] = {
            "trigger_reason": trigger_reason,
            "policy_constraints": {
                "disallowed_actions": disallowed_actions,
                "recommended_escalation": recommended_escalation,
                "last_applied_action": self._last_applied_action,
                "last_action_promoted": self._last_action_promoted,
                "dominant_stagnant_regime": dom_stagnant.to_dict() if dom_stagnant is not None else None,
            },
            "run_budget_status": {
                "wall_elapsed_s": round(now_s, 1),
                "wall_budget_s": budgets.total_wall_budget_s,
                "gpu_used_s": round(controller.ledger.gpu_seconds_used, 1),
                "gpu_budget_s": budgets.total_gpu_budget_s,
                "versions_closed": len(controller.closed_versions),
                "max_versions": rt.config.max_versions,
                "model_cost_used_usd": round(controller.ledger.model_cost_used, 4),
                "global_best_version_id": inc_ver,
                "global_best_score": round(rt.judge.incumbent.geomean_speedup, 4),
                "versions_since_last_promotion": self._versions_since_promotion,
            },
            "valid_parent_version_ids": closed_completed_versions,
            "version_lineage_table": [e.to_dict() for e in self.archive.lineage[-16:]],
            "regime_pareto_scorecard": self.archive.scorecard(inc_ver),
            "hardware_bottleneck_digest": self._build_hardware_digest(rt),
            "route_and_trajectory_state": {
                "routes": routes_summary,
                "completed_or_aborted_trajectories": [
                    {
                        "trajectory_id": t.trajectory_id,
                        "title": t.title,
                        "status": t.status,
                        "abort_reason": t.abort_reason,
                        "base": t.base_version_id,
                        "steps": [
                            {"goal": s.goal, "ver": s.produced_version_id, "gm": s.produced_geomean}
                            for s in t.steps
                        ],
                    }
                    for t in self.trajectories.history[-4:]
                ],
            },
        }
        hw_pack = getattr(rt, "hardware_pack", None)
        if hw_pack is not None:
            ctx["hardware_spec"] = hw_pack.prompt_summary()
        if self.task_pack is not None:
            ctx["task_objective"] = self.task_pack.spec.prompt_requirements.objective
        return ctx

    async def review(self, rt: KernelLabRuntime, trigger_reason: str) -> dict[str, Any] | None:
        """Run one slow-cadence strategic review and apply validated directive."""
        context = self.build_strategic_context(rt, trigger_reason)
        sys_prompt = (
            "You are the Leader Researcher of KernelLab — the strategic portfolio coordinator "
            "above Design Researcher and Diagnosis Researcher. "
            "Your job is to inspect the global version lineage, Regime Pareto Scorecard, and "
            "hardware NCU bottleneck digest, and issue ONE concrete strategic directive in JSON.\n"
            "Available actions (pick exactly one):\n"
            "1. 'cross_parent_synthesis': When two distinct versions dominate different regimes "
            "(see regime_pareto_scorecard.synthesis_opportunity), combine primary_parent_version_id "
            "and secondary_parent_version_ids into a shape/SM-dispatched hybrid kernel.\n"
            "2. 'focus_regime': When one regime holds large latency_share_pct and lags behind others, "
            "direct the next 1-2 versions to attack target_regime using primary_parent_version_id "
            "(global_best or that regime's specialist) with concrete hardware-grounded guidance.\n"
            "3. 'start_staged_trajectory': When single-step greedy edits stagnate because optimization "
            "requires coupled steps (A -> A+B -> A+B+C where A alone may temporarily regress <=15%), "
            "propose 2 or 3 incremental, independently compilable & correct steps in 'steps' "
            "([{\"goal\": ..., \"mechanism\": ..., \"expected_intermediate_effect\": ...}]). "
            "Each intermediate step pins its output as the next step's parent without reverting to global_best.\n"
            "4. 'authorize_atomic_bundle': When 2-3 tightly coupled changes (e.g., tile reshape + warp/stage "
            "rebalance + vectorized copy kernel) cannot be cleanly split across steps, list them in "
            "'coupled_changes' (2-3 strings) to temporarily lift Design Researcher's one-change rule.\n"
            "5. 'reprioritize_or_pivot': Re-weight or pause low-yield routes (route_priorities dict, "
            "pause_routes list) or open a brand-new direction (new_route: {hypothesis, mechanism}).\n\n"
            "STRICT RULES:\n"
            "- Respect policy_constraints.disallowed_actions (NEVER choose a disallowed action).\n"
            "- When policy_constraints.recommended_escalation is 'cross_parent_synthesis' and distinct "
            "specialists exist, strongly prefer cross_parent_synthesis to fuse their strengths via runtime dispatch.\n"
            "- When policy_constraints.recommended_escalation is 'start_staged_trajectory', prefer a genuine "
            "2-3 step non-greedy staged_trajectory (A -> A+B -> A+B+C) rather than another 1-shot tweak.\n"
            "- When targeting a lagging regime, instruct runtime shape/token/head dispatch so already-winning "
            "regimes are preserved without collateral regression.\n"
            "- Only reference version IDs present in valid_parent_version_ids.\n"
            "- Only reference existing subroute direction_ids (unless using reprioritize_or_pivot with new_route).\n"
            "- Do NOT repeat a recently failed/aborted trajectory verbatim.\n"
            "- Return ONE compact JSON object with keys: action, rationale, direction_id, "
            "primary_parent_version_id, target_regime (nullable), guidance, "
            "and action-specific fields (secondary_parent_version_ids, steps, coupled_changes, "
            "duration_versions, min_retention_ratio, route_priorities, pause_routes, new_route)."
        )

        self.review_seq += 1
        review_id = f"leader-review-{self.review_seq:04d}"
        self._last_review_closed_count = self._closed_count
        self._pending_pareto_breakthrough = False
        self._last_trajectory_event = "none"
        disallowed = set(context["policy_constraints"]["disallowed_actions"])

        parsed: dict[str, Any] = {}
        applied: dict[str, Any] | None = None
        messages = [
            LLMMessage("system", sys_prompt),
            LLMMessage("user", json.dumps(context, ensure_ascii=False)),
        ]
        for attempt in range(2):
            try:
                with rt.timeline.measure("Leader", f"Strategic review ({trigger_reason})"):
                    parsed, usage = await _complete_json(self.llm, messages)
            except LLMResponseFormatError as exc:
                rt.controller.ledger.model_cost_used += exc.usage.cost_usd
                print(f"[leader-error] review={review_id} error={exc}", file=sys.stderr)
                return None
            except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                print(f"[leader-error] review={review_id} error={exc}", file=sys.stderr)
                return None

            rt.controller.ledger.model_cost_used += usage.cost_usd
            req_action = str(parsed.get("action") or "").strip()
            if req_action in disallowed:
                if attempt == 0:
                    messages = [
                        messages[0],
                        LLMMessage(
                            "user",
                            json.dumps(
                                {
                                    **context,
                                    "previous_rejection": (
                                        f"Action '{req_action}' is disallowed by policy_constraints "
                                        "(previous atomic bundle did not promote). Escalate to "
                                        "start_staged_trajectory (2-3 steps), cross_parent_synthesis, "
                                        "focus_regime, or reprioritize_or_pivot."
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ]
                    continue
                applied = None
                break
            applied = self._validate_and_apply(rt, review_id, trigger_reason, parsed, disallowed=disallowed)
            break
        if applied is not None:
            self._last_applied_action = str(applied.get("action") or "")
            self._last_action_promoted = False
        record = {
            "review_id": review_id,
            "timestamp": rt.clock.now_iso(),
            "sim_time": rt.clock.now(),
            "trigger_reason": trigger_reason,
            "raw_directive": parsed,
            "applied": applied,
            "scorecard": context["regime_pareto_scorecard"],
        }
        rt.store.write_evidence(review_id, record)
        rt.store.append_lifecycle({
            "event": "leader_review",
            "timestamp": rt.clock.now_iso(),
            "review_id": review_id,
            "trigger_reason": trigger_reason,
            "action": applied.get("action") if applied else "rejected",
            "applied": applied is not None,
        })
        self.reviews_history.append(record)
        return applied

    def _pick_valid_route(self, rt: KernelLabRuntime, requested: str | None) -> str | None:
        routes = rt.wiki.route_tree.routes
        if requested and requested in routes and routes[requested].parent_direction_id is not None:
            # Re-activate if Leader explicitly chose a previously paused route
            if routes[requested].status != RouteStatus.ACTIVE.value:
                routes[requested].status = RouteStatus.ACTIVE.value
                routes[requested].pause_reason = None
                evt = rt.leader.set_route_priority_event(
                    requested, max(routes[requested].priority, 1.5), RouteStatus.ACTIVE.value
                )
                rt.controller.process_event(evt)
            return requested
        active = [
            key
            for key, node in routes.items()
            if node.parent_direction_id is not None and node.status == RouteStatus.ACTIVE.value
        ]
        if active:
            return max(active, key=lambda k: routes[k].priority)
        subroutes = [k for k, n in routes.items() if n.parent_direction_id is not None]
        return subroutes[0] if subroutes else None

    def _validate_and_apply(
        self,
        rt: KernelLabRuntime,
        review_id: str,
        trigger_reason: str,
        parsed: dict[str, Any],
        *,
        disallowed: set[str] | None = None,
    ) -> dict[str, Any] | None:
        action = str(parsed.get("action") or "").strip()
        if action not in VALID_LEADER_ACTIONS or (disallowed and action in disallowed):
            return None

        controller = rt.controller
        valid_parents = {
            e.version_id
            for e in self.archive.lineage
            if e.status == "completed" and e.version_id in controller.closed_versions
        }
        fallback_parent = (
            controller.global_best_version_id
            if controller.global_best_version_id in controller.closed_versions
            else ("V1" if "V1" in controller.closed_versions else None)
        )
        if fallback_parent:
            valid_parents.add(fallback_parent)

        primary = str(parsed.get("primary_parent_version_id") or "").strip()
        if primary not in valid_parents:
            primary = fallback_parent or ""
        if not primary:
            return None

        rationale = str(parsed.get("rationale") or "").strip()
        guidance = str(parsed.get("guidance") or rationale).strip()
        target_regime = parsed.get("target_regime")
        if not isinstance(target_regime, str) or target_regime not in self.archive.specialists:
            target_regime = None

        # Optional route priority adjustments allowed on any directive
        self._apply_route_updates(rt, parsed)

        direction_id = self._pick_valid_route(rt, parsed.get("direction_id"))
        if action == "reprioritize_or_pivot":
            new_route = parsed.get("new_route")
            if isinstance(new_route, dict) and str(new_route.get("hypothesis", "")).strip():
                hyp = str(new_route["hypothesis"]).strip()
                mech = str(new_route.get("mechanism", "")).strip()
                root_id = (
                    self.task_pack.spec.campaign.root_route_id
                    if self.task_pack is not None
                    else "main"
                )
                prefix = (
                    self.task_pack.spec.campaign.discovered_prefix
                    if self.task_pack is not None
                    else "leader-route"
                )
                new_id = f"{prefix}-ldr-{self.review_seq:03d}"
                full_hyp = f"{hyp} Mechanism: {mech}" if mech else hyp
                rt.register_route(
                    new_id,
                    full_hyp,
                    priority=2.5,
                    parent_direction_id=root_id,
                    researcher_id="res_main",
                )
                direction_id = new_id
            if direction_id is None:
                return None
            self.pending_directive = PendingDirective(
                review_id=review_id,
                action="reprioritize_or_pivot",
                direction_id=direction_id,
                primary_parent_version_id=primary,
                target_regime=target_regime,
                rationale=rationale,
                guidance=guidance,
                remaining_uses=1,
            )
            self.action_counts[action] = self.action_counts.get(action, 0) + 1
            return self.pending_directive.to_design_payload()

        if direction_id is None:
            return None

        if action == "start_staged_trajectory":
            raw_steps = parsed.get("steps")
            if not isinstance(raw_steps, list):
                return None
            clean_steps = [
                s for s in raw_steps
                if isinstance(s, dict) and str(s.get("goal", "")).strip()
            ][:3]
            if len(clean_steps) < 2:
                return None
            base_gm = self.archive.version_all_scores.get(
                primary, rt.judge.incumbent.geomean_speedup or 1.0
            )
            retention = float(parsed.get("min_retention_ratio", 0.85) or 0.85)
            plan = self.trajectories.start(
                direction_id=direction_id,
                title=str(parsed.get("trajectory_title") or guidance[:80] or "Coupled Trajectory"),
                rationale=rationale,
                base_version_id=primary,
                base_geomean=base_gm,
                steps=clean_steps,
                target_regime=target_regime,
                min_retention_ratio=retention,
            )
            self.pending_directive = None
            self.action_counts[action] = self.action_counts.get(action, 0) + 1
            return {"action": action, "trajectory": plan.to_dict()}

        if action == "cross_parent_synthesis":
            raw_sec = parsed.get("secondary_parent_version_ids")
            if not isinstance(raw_sec, list):
                return None
            sec_ids = tuple(
                dict.fromkeys(
                    str(v).strip()
                    for v in raw_sec
                    if str(v).strip() in valid_parents and str(v).strip() != primary
                )
            )[:2]
            if not sec_ids:
                return None
            self.pending_directive = PendingDirective(
                review_id=review_id,
                action=action,
                direction_id=direction_id,
                primary_parent_version_id=primary,
                secondary_parent_version_ids=sec_ids,
                target_regime=target_regime,
                rationale=rationale,
                guidance=guidance,
                remaining_uses=1,
                regime_context=self.archive.scorecard(controller.global_best_version_id),
            )
            self.action_counts[action] = self.action_counts.get(action, 0) + 1
            return self.pending_directive.to_design_payload()

        if action == "authorize_atomic_bundle":
            raw_changes = parsed.get("coupled_changes")
            if not isinstance(raw_changes, list):
                return None
            changes = tuple(str(c).strip() for c in raw_changes if str(c).strip())[:3]
            if len(changes) < 2:
                return None
            self.pending_directive = PendingDirective(
                review_id=review_id,
                action=action,
                direction_id=direction_id,
                primary_parent_version_id=primary,
                target_regime=target_regime,
                rationale=rationale,
                guidance=guidance,
                coupled_changes=changes,
                remaining_uses=1,
                regime_context=(
                    self.archive.specialists[target_regime].to_dict()
                    if target_regime and target_regime in self.archive.specialists
                    else None
                ),
            )
            self.action_counts[action] = self.action_counts.get(action, 0) + 1
            return self.pending_directive.to_design_payload()

        # Default: focus_regime
        dur = max(1, min(int(parsed.get("duration_versions", 2) or 2), 3))
        self.pending_directive = PendingDirective(
            review_id=review_id,
            action="focus_regime",
            direction_id=direction_id,
            primary_parent_version_id=primary,
            target_regime=target_regime,
            rationale=rationale,
            guidance=guidance,
            remaining_uses=dur,
            regime_context=(
                self.archive.specialists[target_regime].to_dict()
                if target_regime and target_regime in self.archive.specialists
                else self.archive.scorecard(controller.global_best_version_id)
            ),
        )
        self.action_counts[action] = self.action_counts.get(action, 0) + 1
        return self.pending_directive.to_design_payload()

    def _apply_route_updates(self, rt: KernelLabRuntime, parsed: dict[str, Any]) -> None:
        routes = rt.wiki.route_tree.routes
        prio_map = parsed.get("route_priorities")
        if isinstance(prio_map, dict):
            for key, val in prio_map.items():
                if key in routes and routes[key].parent_direction_id is not None:
                    try:
                        p = max(0.1, min(float(val), 5.0))
                    except (TypeError, ValueError):
                        continue
                    routes[key].priority = p
                    evt = rt.leader.set_route_priority_event(key, p, routes[key].status)
                    rt.controller.process_event(evt)
        pause_list = parsed.get("pause_routes")
        if isinstance(pause_list, list):
            active_subroutes = [
                k for k, n in routes.items()
                if n.parent_direction_id is not None and n.status == RouteStatus.ACTIVE.value
            ]
            for key in pause_list:
                # Never pause the very last active route
                if (
                    isinstance(key, str)
                    and key in active_subroutes
                    and len(active_subroutes) > 1
                ):
                    routes[key].status = RouteStatus.PAUSED.value
                    routes[key].pause_reason = "paused_by_leader_researcher"
                    active_subroutes.remove(key)
                    evt = rt.leader.set_route_priority_event(
                        key, routes[key].priority, RouteStatus.PAUSED.value
                    )
                    rt.controller.process_event(evt)

    def resolve_next_assignment(
        self, rt: KernelLabRuntime
    ) -> tuple[str, str, tuple[str, ...], dict[str, Any]] | None:
        """Return (direction_id, primary_parent_version_id, secondary_parent_ids, directive_dict)
        if Leader Researcher has an active trajectory step or pending strategic directive.
        """
        controller = rt.controller

        # 1. Active staged trajectory takes top priority (non-greedy parent pinning!)
        step_dir = self.trajectories.active_step_directive()
        if step_dir is not None:
            parent_id = step_dir["pinned_parent_version_id"]
            if parent_id in controller.closed_versions:
                return (step_dir["direction_id"], parent_id, (), step_dir)

        # 2. Pending one-shot or bounded-duration strategic directive
        if self.pending_directive is not None:
            d = self.pending_directive
            if d.primary_parent_version_id in controller.closed_versions:
                sec = tuple(
                    v for v in d.secondary_parent_version_ids if v in controller.closed_versions
                )
                payload = d.to_design_payload()
                d.remaining_uses -= 1
                if d.remaining_uses <= 0:
                    self.pending_directive = None
                return (d.direction_id, d.primary_parent_version_id, sec, payload)
            self.pending_directive = None

        return None

    def summary_dict(self, incumbent_version_id: str | None) -> dict[str, Any]:
        return {
            "reviews": len(self.reviews_history),
            "action_counts": dict(self.action_counts),
            "trajectories_completed": sum(
                1 for t in self.trajectories.history if t.status == "completed"
            ),
            "trajectories_aborted": sum(
                1 for t in self.trajectories.history if t.status == "aborted"
            ),
            "active_trajectory": (
                self.trajectories.active.to_dict() if self.trajectories.active else None
            ),
            "regime_scorecard": self.archive.scorecard(incumbent_version_id),
        }
