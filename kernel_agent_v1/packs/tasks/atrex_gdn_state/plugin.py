"""Task-specific hooks for Atrex-Bench chunk_gated_delta_rule_state (workblock split & input synthesis)."""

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


def make_inputs(row: dict[str, Any], torch_mod: Any, device: str, _task_pack: Any = None) -> dict[str, Any]:
    """Synthesize deterministic inputs matching atrex-bench/data/chunk_gated_delta_rule_state/input.py."""
    kw = row["input_kwargs"]
    batch_size = int(kw["batch_size"])
    token_count = int(kw["token_count"])
    num_k_heads = int(kw["num_k_heads"])
    num_v_heads = int(kw["num_v_heads"])
    key_dim = int(kw["key_dim"])
    value_dim = int(kw["value_dim"])
    state_count = int(kw["state_count"])

    seed = int(row.get("shape_id", 0)) * 1009 + 42
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(seed)

    k = (
        torch_mod.randn((batch_size, token_count, num_k_heads, key_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    w = (
        torch_mod.randn((batch_size, token_count, num_v_heads, key_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    u = (
        torch_mod.randn((batch_size, token_count, num_v_heads, value_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device, dtype=torch_mod.bfloat16)
    g = -torch_mod.rand((batch_size, token_count, num_v_heads), generator=gen, dtype=torch_mod.float32).to(
        device=device
    )
    initial_state = (
        torch_mod.randn((state_count, num_v_heads, key_dim, value_dim), generator=gen, dtype=torch_mod.float32)
        * 0.02
    ).to(device=device)
    initial_state_indices = (
        torch_mod.arange(batch_size, dtype=torch_mod.int32, device=device) % state_count
    )
    return {
        "k": k,
        "w": w,
        "u": u,
        "g": g,
        "initial_state": initial_state,
        "initial_state_indices": initial_state_indices,
    }
