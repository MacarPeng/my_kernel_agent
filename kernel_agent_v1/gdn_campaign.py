"""Backwards-compatible GDN route campaign wrapper delegating to generic RouteCampaign."""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from kernel_agent_v1.campaign import DEFAULT_CANDIDATE_FAILURES, RouteCampaign
from kernel_agent_v1.llm import DeepSeekResearcherAdapter
from kernel_agent_v1.plugins.registry import resolve_task_pack
from kernel_agent_v1.protocol import EvidenceDelivery, TargetRef
from kernel_agent_v1.runtime import KernelLabRuntime


GDN_ROOT_ROUTE = "gdn-prefill-main"
GDN_SUBROUTES = {
    "gdn-state-tiling": "Build and tune a fused Triton recurrent kernel with independent V-axis state tiles.",
    "gdn-short-prefill": "Improve short-prefill latency with a low-overhead size-specialized recurrent path.",
    "gdn-chunked-recurrence": "Parallelize long sequences over time using an exact chunked delta-rule recurrence.",
    "gdn-ragged-mapping": "Improve work assignment for variable-length sequences and uneven batch shapes.",
    "gdn-state-layout": "Improve state memory access and register pressure by changing internal layout or staging.",
    "gdn-gate-fusion": "Reduce gating overhead and repeated decay/beta work without changing the recurrence.",
}
GDN_CANDIDATE_FAILURES = DEFAULT_CANDIDATE_FAILURES


class GdnRouteCampaign(RouteCampaign):
    """Legacy GDN campaign facade backed by the built-in gdn-prefill TaskPack."""

    def __init__(
        self,
        runtime: KernelLabRuntime,
        generate: Callable[
            [str, list[EvidenceDelivery], TargetRef, dict[str, Any] | None, dict[str, str] | None],
            Awaitable[bool],
        ],
        researcher: DeepSeekResearcherAdapter,
    ) -> None:
        task_pack = runtime.task_pack or resolve_task_pack("gdn-prefill")
        super().__init__(
            runtime,
            generate,
            researcher,
            task_pack=task_pack,
            root_route_id=GDN_ROOT_ROUTE,
            initial_subroutes=GDN_SUBROUTES,
            discovered_prefix="gdn-discovered",
            candidate_failures=GDN_CANDIDATE_FAILURES,
        )
