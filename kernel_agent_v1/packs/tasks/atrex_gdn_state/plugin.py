"""Load-balanced 4-block stratification for Atrex-Bench chunk_gated_delta_rule_state (25 shapes)."""

from __future__ import annotations

from typing import Any


def split_workblocks(rows: list[dict[str, Any]], task_pack: Any) -> dict[str, tuple[str, ...]]:
    """Distribute the 25 shapes across W1..W4 balancing token*head compute cost and tail coverage."""
    num_blocks = max(1, int(task_pack.spec.evaluation.num_blocks))

    def _cost(r: dict[str, Any]) -> int:
        kw = r.get("input_kwargs") or {}
        return int(kw.get("token_count", 1)) * int(kw.get("num_v_heads", 1))

    ordered = sorted(rows, key=lambda r: (-_cost(r), str(r["uuid"])))
    groups: list[list[dict[str, Any]]] = [[] for _ in range(num_blocks)]
    loads = [0] * num_blocks
    for row in ordered:
        idx = min(range(num_blocks), key=lambda i: (len(groups[i]), loads[i], i))
        groups[idx].append(row)
        loads[idx] += _cost(row)

    out: dict[str, tuple[str, ...]] = {}
    for idx, g in enumerate(groups):
        g_sorted = sorted(g, key=lambda r: (_cost(r), str(r["uuid"])))
        out[f"W{idx + 1}"] = tuple(str(r["uuid"]) for r in g_sorted)
    return out
