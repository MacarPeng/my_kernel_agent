"""Task-agnostic route campaign manager driven by pluggable TaskPack specs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import inspect
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from kernel_agent_v1.llm import DeepSeekResearcherAdapter, LLMResponseFormatError
from kernel_agent_v1.protocol import EvidenceDelivery, ResultKind, RouteStatus, TargetRef
from kernel_agent_v1.runtime import KernelLabRuntime

if TYPE_CHECKING:
    from kernel_agent_v1.leader_researcher import LeaderResearcher
    from kernel_agent_v1.plugins.task import RouteTemplate, TaskPack


DEFAULT_CANDIDATE_FAILURES = frozenset({"compile_failed", "candidate_failed", "numerical_failed"})


@dataclass(frozen=True)
class CandidateRequest:
    """Explicit structured payload passed to RouteCampaign's candidate generator."""

    direction_id: str
    deliveries: list[EvidenceDelivery]
    target: TargetRef
    repair_context: dict[str, Any] | None = None
    parent_files: dict[str, str] | None = None
    secondary_parent_files: dict[str, dict[str, str]] | None = None
    strategic_directive: dict[str, Any] | None = None


class RouteCampaign:
    """Task-agnostic multi-route search campaign with dynamic branch discovery."""

    def __init__(
        self,
        runtime: KernelLabRuntime,
        generate: Callable[..., Awaitable[bool]],
        researcher: DeepSeekResearcherAdapter,
        *,
        task_pack: TaskPack | None = None,
        root_route_id: str | None = None,
        initial_subroutes: dict[str, str] | tuple[RouteTemplate, ...] | None = None,
        discovered_prefix: str | None = None,
        candidate_failures: frozenset[str] | None = None,
        leader_researcher: LeaderResearcher | None = None,
    ) -> None:
        self.runtime = runtime
        self.generate = generate
        self.researcher = researcher
        self.task_pack = task_pack
        self.leader_researcher = leader_researcher
        params = list(inspect.signature(generate).parameters.values())
        self._generate_mode = (
            "request"
            if len(params) == 1 and params[0].kind != inspect.Parameter.VAR_POSITIONAL
            else (
                "strategic"
                if any(
                    p.name in ("secondary_parent_files", "strategic_directive")
                    or p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in params
                )
                else "legacy"
            )
        )

        if task_pack is not None:
            self.root_route_id = root_route_id or task_pack.spec.campaign.root_route_id
            self.discovered_prefix = discovered_prefix or task_pack.spec.campaign.discovered_prefix
            self.candidate_failures = (
                candidate_failures
                if candidate_failures is not None
                else frozenset(task_pack.spec.evaluation.candidate_failure_statuses)
            )
            subroutes_src = (
                initial_subroutes
                if initial_subroutes is not None
                else task_pack.spec.campaign.initial_subroutes
            )
        else:
            self.root_route_id = root_route_id or "main"
            self.discovered_prefix = discovered_prefix or "discovered"
            self.candidate_failures = candidate_failures or DEFAULT_CANDIDATE_FAILURES
            subroutes_src = initial_subroutes or ()

        self.discovered: dict[str, dict[str, str]] = {}
        self.evidence_by_version: dict[str, EvidenceDelivery] = {}
        self.repairs_in_chain: Counter[str] = Counter()
        self.opened_routes: set[str] = set()
        self.last_processed_version: str | None = None

        if isinstance(subroutes_src, dict):
            for route, hypothesis in subroutes_src.items():
                runtime.register_route(
                    route,
                    hypothesis,
                    parent_direction_id=self.root_route_id,
                    researcher_id="res_main",
                )
        else:
            for tmpl in subroutes_src:
                runtime.register_route(
                    tmpl.direction_id,
                    tmpl.hypothesis,
                    priority=tmpl.priority,
                    parent_direction_id=self.root_route_id,
                    researcher_id="res_main",
                )
        self.save_routes()

    def save_routes(self) -> None:
        payload: dict[str, Any] = {
            "routes": {
                key: node.to_dict()
                for key, node in self.runtime.wiki.route_tree.routes.items()
            },
            "repairs_in_chain": dict(self.repairs_in_chain),
            "discovered": self.discovered,
        }
        if self.leader_researcher is not None:
            payload["leader_researcher"] = self.leader_researcher.summary_dict(
                self.runtime.controller.global_best_version_id
            )
        self.runtime.store.write_json("run_routes", payload)

    async def _discover_branch(self, rt: KernelLabRuntime) -> bool:
        routes = rt.wiki.route_tree.routes
        evidence = {row.receipt_id: row for row in self.evidence_by_version.values()}
        if not evidence:
            return False
        context: dict[str, Any] = {
            "direction_id": self.root_route_id,
            "routes": {
                key: {
                    "hypothesis": node.hypothesis,
                    "parent": node.parent_direction_id,
                    "pause_reason": node.pause_reason,
                    "best_score": node.best_score,
                    **self.discovered.get(key, {}),
                }
                for key, node in routes.items()
            },
            "evidence": {
                key: {
                    "direction_id": row.direction_id,
                    "version_id": row.version_id,
                    "status": row.payload.get("status"),
                    "error": row.payload.get("error"),
                    "geomean_speedup": row.payload.get("geomean_speedup"),
                }
                for key, row in evidence.items()
            },
        }
        if self.task_pack is not None:
            context["task_requirements"] = self.task_pack.prompt_requirements_dict()
        hw_pack = getattr(rt, "hardware_pack", None)
        if hw_pack is not None:
            context["hardware_spec"] = hw_pack.prompt_summary()

        fields = (
            "parent_direction_id",
            "hypothesis",
            "mechanism",
            "falsification_test",
            "receipt_id",
        )

        def normalize(value: str) -> str:
            return " ".join(re.findall(r"\w+", value.casefold()))

        known = {normalize(node.hypothesis) for node in routes.values()}
        known.update(normalize(row["mechanism"]) for row in self.discovered.values())
        known.update(normalize(row["hypothesis"]) for row in self.discovered.values())
        for _ in range(3):
            if rt.controller.ledger.model_cost_used >= rt.config.budgets.total_model_budget_cost:
                rt.controller.freeze_admissions("budget_near_exhaustion")
                return False
            try:
                with rt.timeline.measure("Design", "Discover a new optimization branch"):
                    proposal, usage = await self.researcher.propose_branch(context)
            except LLMResponseFormatError as exc:
                rt.controller.ledger.model_cost_used += exc.usage.cost_usd
                context["previous_rejection"] = str(exc)
                continue
            rt.controller.ledger.model_cost_used += usage.cost_usd
            if not all(
                isinstance(proposal.get(key), str) and proposal[key].strip() for key in fields
            ):
                context["previous_rejection"] = "All five fields must be nonempty strings."
                continue
            branch = {key: proposal[key].strip() for key in fields}
            parent = branch["parent_direction_id"]
            receipt = evidence.get(branch["receipt_id"])
            if parent not in routes or receipt is None or receipt.direction_id != parent:
                context["previous_rejection"] = (
                    "Cite a supplied receipt belonging to your chosen parent."
                )
                continue
            if any(
                not normalize(branch[key]) or normalize(branch[key]) in known
                for key in ("hypothesis", "mechanism")
            ):
                context["previous_rejection"] = (
                    "Choose a distinct hypothesis and optimization mechanism."
                )
                continue
            route = f"{self.discovered_prefix}-{len(self.discovered) + 1:04d}"
            objective = (
                f"{branch['hypothesis']} Mechanism: {branch['mechanism']} "
                f"Falsification test: {branch['falsification_test']}"
            )
            rt.register_route(
                route, objective, parent_direction_id=parent, researcher_id="res_main"
            )
            self.discovered[route] = branch
            rt.store.append_lifecycle(
                {
                    "event": "route_discovered",
                    "timestamp": rt.clock.now_iso(),
                    "direction_id": route,
                    **branch,
                }
            )
            self.save_routes()
            return True
        rt.store.append_lifecycle(
            {
                "event": "route_discovery_exhausted",
                "timestamp": rt.clock.now_iso(),
                "reason": context.get("previous_rejection", "exhausted"),
            }
        )
        return False

    def _pause_route(self, direction_id: str, reason: str) -> None:
        rt = self.runtime
        node = rt.wiki.route_tree.routes[direction_id]
        node.status = RouteStatus.PAUSED.value
        node.pause_reason = reason
        event = rt.leader.set_route_priority_event(direction_id, node.priority, node.status)
        event.extra["reason"] = reason
        rt.controller.process_event(event)

    def _collect_evidence(self, version_id: str) -> EvidenceDelivery | None:
        first_block = None
        for delivery in reversed(self.runtime.deliveries_log):
            if delivery.version_id != version_id or delivery.producer != "operator":
                continue
            if delivery.result_kind == ResultKind.BENCHMARK_PARTIAL.value:
                if delivery.payload.get("status") in self.candidate_failures:
                    return delivery
                if delivery.block_id == "W1" and delivery.payload.get("valid"):
                    first_block = delivery
            if delivery.result_kind == ResultKind.ABBA_RETEST.value:
                if delivery.payload.get("status") in self.candidate_failures:
                    return delivery
                failed_cases = [
                    case["uuid"]
                    for case in delivery.payload.get("paired_cases", [])
                    if case.get("correct") is False
                ]
                if failed_cases:
                    return replace(
                        delivery,
                        payload={
                            "status": "numerical_failed",
                            "error": "ABBA correctness failed.",
                            "workload_ids": failed_cases,
                        },
                    )
        return first_block

    def _collect_version_cases_and_score(
        self, version_id: str
    ) -> tuple[list[dict[str, Any]], float | None, bool]:
        cases_by_uid: dict[str, dict[str, Any]] = {}
        complete_score: float | None = None
        all_correct = True
        for delivery in self.runtime.deliveries_log:
            if delivery.version_id != version_id:
                continue
            if delivery.producer == "operator" and delivery.result_kind == ResultKind.BENCHMARK_PARTIAL.value:
                if delivery.payload.get("status") in self.candidate_failures:
                    all_correct = False
                for c in delivery.payload.get("cases", ()):
                    uid = c.get("uuid")
                    if uid:
                        cases_by_uid[str(uid)] = c
                        if c.get("correct") is False:
                            all_correct = False
            elif delivery.result_kind == ResultKind.BENCHMARK_COMPLETE.value:
                gm = delivery.payload.get("geomean_speedup")
                if gm is not None:
                    complete_score = float(gm)
                if delivery.payload.get("all_correct") is False:
                    all_correct = False
                for blk in (delivery.payload.get("blocks") or {}).values():
                    if isinstance(blk, dict):
                        for c in blk.get("cases", ()):
                            uid = c.get("uuid")
                            if uid and str(uid) not in cases_by_uid:
                                cases_by_uid[str(uid)] = c
        return list(cases_by_uid.values()), complete_score, all_correct

    def _version_summary_text(self, version_id: str, artifact_id: str) -> str:
        for cmd in reversed(self.runtime.leader.commands_issued):
            if cmd.head.direction_id and cmd.body.hypothesis:
                pkg = next(
                    (
                        p for p in self.runtime.packages_by_id.values()
                        if p.manifest.artifact_id == artifact_id and p.manifest.command_id == cmd.head.command_id
                    ),
                    None,
                )
                if pkg is not None:
                    return cmd.body.hypothesis
        return ""

    def _read_version_files(self, version_id: str) -> dict[str, str]:
        controller = self.runtime.controller
        target = controller.closed_versions[version_id]
        package_id = controller._benchmark_package_id(version_id, target.artifact_id)
        package = self.runtime.packages_by_id[package_id]
        return {
            name: (Path(package.root_dir) / name).read_text(encoding="utf-8")
            for name in package.manifest.file_digests
        }

    async def advance(self, rt: KernelLabRuntime) -> bool:
        controller, tree = rt.controller, rt.wiki.route_tree
        if controller.active_version is not None or controller.pending_candidates:
            return False
        previous = controller.closed_versions.get(f"V{controller.version_seq}")
        if previous is None:
            return False
        newly_closed = previous.version_id != self.last_processed_version
        evidence = (
            self._collect_evidence(previous.version_id)
            if newly_closed
            else self.evidence_by_version.get(previous.version_id)
        )
        failed = (
            evidence is not None
            and evidence.payload.get("status") in self.candidate_failures
        )
        traj_event = "none"
        if newly_closed:
            self.last_processed_version = previous.version_id
            if evidence is not None:
                self.evidence_by_version[previous.version_id] = evidence
            if self.leader_researcher is not None:
                cases, complete_gm, all_ok = self._collect_version_cases_and_score(previous.version_id)
                if complete_gm is None and previous.version_id == controller.global_best_version_id:
                    complete_gm = rt.judge.incumbent.geomean_speedup
                summary_txt = (
                    str(evidence.payload.get("error", ""))[:140]
                    if failed and evidence is not None
                    else self._version_summary_text(previous.version_id, previous.artifact_id)
                )
                traj_event = self.leader_researcher.on_version_closed(
                    version_id=previous.version_id,
                    artifact_id=previous.artifact_id,
                    parent_version_id=previous.source_parent_version,
                    direction_id=previous.direction_id,
                    cases=cases,
                    global_geomean=complete_gm,
                    all_correct=all_ok and not failed,
                    failed=failed,
                    incumbent_version_id=controller.global_best_version_id,
                    summary=summary_txt,
                )
            if previous.direction_id != self.root_route_id and failed:
                assert evidence is not None
                status = evidence.payload["status"]
                failure_kind = {
                    "compile_failed": "compile_failure",
                    "numerical_failed": "correctness_failure",
                    "candidate_failed": "execution_failure",
                }.get(status, "execution_failure")
                tree.record_failure_repair(
                    previous.direction_id,
                    failure_kind,
                    previous.version_id,
                    previous.artifact_id,
                    evidence.receipt_id,
                )
                rt.run_memory.record_failure(
                    version_id=previous.version_id,
                    direction_id=previous.direction_id,
                    status=str(status),
                    error=str(evidence.payload.get("error") or failure_kind),
                )
                if (
                    self.repairs_in_chain[previous.direction_id]
                    >= rt.config.budgets.max_compile_correctness_repairs
                ):
                    self._pause_route(previous.direction_id, "repair_limit_reached")
            elif previous.close_reason == "completed":
                self.repairs_in_chain.pop(previous.direction_id, None)
                if (
                    previous.version_id == controller.global_best_version_id
                    and previous.version_id != "V1"
                ):
                    win_summary = self._version_summary_text(
                        previous.version_id, previous.artifact_id
                    ) or f"Promoted {previous.version_id} on {previous.direction_id}"
                    win_score = rt.judge.incumbent.geomean_speedup
                    rt.run_memory.record_win(
                        version_id=previous.version_id,
                        direction_id=previous.direction_id,
                        geomean_speedup=win_score,
                        summary=win_summary,
                    )
                    rt.wiki.hardware_plugin.add_verified_lesson(
                        topic=f"verified_{previous.direction_id}",
                        scope=f"{rt.config.gpu_name} / {rt.config.protocol_name}",
                        guidance=f"{previous.version_id} achieved {win_score:.3f}x: {win_summary}",
                        source=f"run:{rt.config.run_id}:{previous.version_id}",
                        keywords=(previous.direction_id, "verified", "promoted"),
                    )
            self.save_routes()

        if controller.version_search_finished or controller.gpu_halt_reason:
            return False

        # Trigger slow-cadence Leader Researcher strategic review when conditions hold
        in_repair_now = failed and (
            traj_event == "repair"
            or (
                previous.direction_id in tree.routes
                and tree.routes[previous.direction_id].status == RouteStatus.ACTIVE.value
            )
        )
        if self.leader_researcher is not None:
            should_run, reason = self.leader_researcher.should_review(rt, repairing=in_repair_now)
            if should_run:
                await self.leader_researcher.review(rt, reason)
                self.save_routes()
                if controller.version_search_finished or controller.ledger.admission_frozen:
                    return False

        # Resolve route, parent(s), and optional strategic directive
        strategic_directive: dict[str, Any] | None = None
        secondary_parent_ids: tuple[str, ...] = ()
        override_parent_id: str | None = None

        if (
            self.leader_researcher is not None
            and traj_event == "repair"
            and self.leader_researcher.trajectories.active is not None
        ):
            # Repairing the failing step inside an active non-greedy trajectory
            strategic_directive = self.leader_researcher.trajectories.active_step_directive()
            route = self.leader_researcher.trajectories.active.direction_id
        elif (
            self.leader_researcher is not None
            and not in_repair_now
            and (assignment := self.leader_researcher.resolve_next_assignment(rt)) is not None
        ):
            route, override_parent_id, secondary_parent_ids, strategic_directive = assignment
        else:
            route = max(
                (
                    key
                    for key, node in tree.routes.items()
                    if node.parent_direction_id is not None
                    and node.status == RouteStatus.ACTIVE.value
                ),
                key=lambda key: tree.routes[key].priority,
                default=None,
            )

        if route is None:
            if not await self._discover_branch(rt):
                controller.freeze_admissions("routes_exhausted")
            return True

        node = tree.routes[route]
        if route not in self.opened_routes:
            self.opened_routes.add(route)
            if controller.global_best_version_id and controller.global_best_artifact_id:
                node.reference_version_id = controller.global_best_version_id
                node.reference_artifact_id = controller.global_best_artifact_id
                node.reference_score = rt.judge.incumbent.geomean_speedup

        repair = failed and route == previous.direction_id and override_parent_id is None
        if repair:
            version_id = previous.version_id
        elif override_parent_id and override_parent_id in controller.closed_versions:
            version_id = override_parent_id
        elif node.reference_version_id in controller.closed_versions:
            version_id = node.reference_version_id
        else:
            version_id = node.best_version_id or controller.global_best_version_id or "V1"
        target = controller.closed_versions[version_id]
        files = self._read_version_files(version_id)
        secondary_parent_files: dict[str, dict[str, str]] | None = None
        if secondary_parent_ids and not repair:
            secondary_parent_files = {
                vid: self._read_version_files(vid)
                for vid in secondary_parent_ids
                if vid in controller.closed_versions and vid != version_id
            } or None

        parent_evidence = self.evidence_by_version.get(version_id)
        deliveries = [item for item in (parent_evidence, evidence) if item is not None]
        if len(deliveries) == 2 and deliveries[0].receipt_id == deliveries[1].receipt_id:
            deliveries.pop()
        if route in self.discovered:
            cited = self.discovered[route]["receipt_id"]
            if all(item.receipt_id != cited for item in deliveries):
                deliveries.extend(
                    item
                    for item in self.evidence_by_version.values()
                    if item.receipt_id == cited
                )
        repair_context = None
        if repair:
            assert evidence is not None
            repair_context = {
                "diagnostic": evidence.payload,
                "gpu": rt.config.gpu_name,
                "files": files,
            }
        req = CandidateRequest(
            direction_id=route,
            deliveries=deliveries,
            target=TargetRef(version_id, target.artifact_id),
            repair_context=repair_context,
            parent_files=None if repair else files,
            secondary_parent_files=secondary_parent_files,
            strategic_directive=strategic_directive,
        )
        if self._generate_mode == "request":
            submitted = await self.generate(req)
        elif self._generate_mode == "strategic":
            submitted = await self.generate(
                req.direction_id,
                req.deliveries,
                req.target,
                req.repair_context,
                req.parent_files,
                secondary_parent_files=req.secondary_parent_files,
                strategic_directive=req.strategic_directive,
            )
        else:
            submitted = await self.generate(
                req.direction_id,
                req.deliveries,
                req.target,
                req.repair_context,
                req.parent_files,
            )
        if submitted and repair:
            self.repairs_in_chain[route] += 1
            node.repair_count += 1
        elif not submitted and not controller.ledger.admission_frozen:
            if (
                self.leader_researcher is not None
                and self.leader_researcher.trajectories.active is not None
                and strategic_directive
                and strategic_directive.get("action") == "staged_trajectory"
            ):
                self.leader_researcher.trajectories.abort("candidate_generation_exhausted")
            else:
                self._pause_route(route, "candidate_generation_exhausted")
        self.save_routes()
        return True
