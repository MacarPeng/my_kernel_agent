"""Task-specific hooks for the built-in GDN Prefill TaskPack (stratified split, inputs, FLA baseline, decay check)."""

from __future__ import annotations

from collections import Counter
import importlib
import math
import os
from typing import Any


FLA_COMMIT = "9c8e42e762fce087c27b673af4922795d9edb85e"
FLA_BASELINE_NAME = "fla-v0-5-2-gdn-adapter"
FLA_ENVIRONMENT = {
    "FLA_DISABLE_BACKEND_DISPATCH": "1",
    "FLA_USE_TMA": "0",
    "FLA_USE_FAST_OPS": "0",
    "FLA_TRIL_PRECISION": "ieee",
}
_DECAY_REGRESSION_ERROR = (
    "GDN state-decay regression failed: project the decayed state (g * S) onto k "
    "before computing the gated delta update, and store the outer product in [V, K] order."
)


def _workload_features(row: dict[str, Any]) -> set[str]:
    axes = row["axes"]
    t, n = int(axes["total_seq_len"]), int(axes["num_seqs"])
    tb = "tiny" if t <= 64 else "small" if t <= 512 else "medium" if t <= 4096 else "large"
    nb = "single" if n == 1 else "few" if n <= 4 else "many"
    avg = t / max(n, 1)
    ab = "short" if avg <= 64 else "mid" if avg <= 512 else "long"
    return {
        f"tokens:{tb}",
        f"sequences:{nb}",
        f"mean_length:{ab}",
        f"joint:{tb}:{nb}",
        f"tail:{t % 64 != 0}",
        "dispatch:" + ("recurrent" if t <= 64 else "chunk"),
        "state:" + ("none" if row.get("inputs", {}).get("state") is None else "present"),
    }


def split_workblocks(rows: list[dict[str, Any]], _task_pack: Any = None) -> dict[str, tuple[str, ...]]:
    """Deterministic, disjoint 4x25 stratification across GDN prefill workload features."""
    if len(rows) != 100 or len({r["uuid"] for r in rows}) != 100:
        raise ValueError("GDN protocol requires exactly 100 distinct official workloads")

    ordered = sorted(rows, key=lambda r: r["uuid"])
    tags = {r["uuid"]: _workload_features(r) for r in ordered}
    totals = Counter(t for vals in tags.values() for t in vals)
    target_load = sum(r["axes"]["total_seq_len"] for r in ordered) / 4.0

    groups: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    counts: list[Counter[str]] = [Counter() for _ in range(4)]
    loads = [0] * 4

    pool = sorted(
        ordered,
        key=lambda r: (
            min(totals[t] for t in tags[r["uuid"]]),
            -r["axes"]["total_seq_len"],
            r["uuid"],
        ),
    )
    for row in pool:
        ts = tags[row["uuid"]]
        eligible = [i for i in range(4) if len(groups[i]) < 25]

        def rank(i: int) -> tuple[float, int, int, int]:
            spread = sum((counts[i][t] + 1) ** 2 / totals[t] for t in ts)
            load_pen = 0.2 * ((loads[i] + row["axes"]["total_seq_len"]) / target_load) ** 2
            return (spread + load_pen, len(groups[i]), loads[i], i)

        idx = min(eligible, key=rank)
        groups[idx].append(row)
        counts[idx].update(ts)
        loads[idx] += row["axes"]["total_seq_len"]

    def score() -> float:
        coverage = sum(
            min(4, total) - sum(c[t] > 0 for c in counts)
            for t, total in totals.items()
        )
        balance = sum(
            sum((c[t] - total / 4.0) ** 2 for c in counts) / total
            for t, total in totals.items()
        )
        cost = sum((load / target_load - 1.0) ** 2 for load in loads)
        return coverage * 10000.0 + balance + 2.0 * cost

    for _ in range(8):
        before = score()
        best = before
        chosen: tuple[int, int, int, int] | None = None
        for i in range(4):
            for j in range(i + 1, 4):
                for a, left in enumerate(groups[i]):
                    for b, right in enumerate(groups[j]):
                        lt, rt = tags[left["uuid"]], tags[right["uuid"]]
                        delta = right["axes"]["total_seq_len"] - left["axes"]["total_seq_len"]
                        counts[i].subtract(lt)
                        counts[i].update(rt)
                        counts[j].subtract(rt)
                        counts[j].update(lt)
                        loads[i] += delta
                        loads[j] -= delta
                        val = score()
                        if val < best - 1e-9:
                            best = val
                            chosen = (i, j, a, b)
                        counts[i].subtract(rt)
                        counts[i].update(lt)
                        counts[j].subtract(lt)
                        counts[j].update(rt)
                        loads[i] -= delta
                        loads[j] += delta
        if chosen is None:
            break
        i, j, a, b = chosen
        left, right = groups[i][a], groups[j][b]
        counts[i].subtract(tags[left["uuid"]])
        counts[i].update(tags[right["uuid"]])
        counts[j].subtract(tags[right["uuid"]])
        counts[j].update(tags[left["uuid"]])
        delta = right["axes"]["total_seq_len"] - left["axes"]["total_seq_len"]
        loads[i] += delta
        loads[j] -= delta
        groups[i][a], groups[j][b] = right, left

    result: dict[str, tuple[str, ...]] = {}
    for idx, g in enumerate(groups):
        sorted_g = sorted(
            g, key=lambda r: (r["axes"]["total_seq_len"], r["axes"]["num_seqs"], r["uuid"])
        )
        result[f"W{idx + 1}"] = tuple(r["uuid"] for r in sorted_g)
    return result


def make_inputs(row: dict[str, Any], torch_mod: Any, device: str, task_pack: Any) -> tuple[Any, ...]:
    """Synthesize deterministic GDN ragged-sequence inputs matching official workload axes."""
    axes = row["axes"]
    total_seq_len = int(axes["total_seq_len"])
    num_seqs = int(axes["num_seqs"])
    task_axes = task_pack.definition["axes"]
    hq, hk, hv, d = (
        task_axes[name]["value"]
        for name in ("num_q_heads", "num_k_heads", "num_v_heads", "head_size")
    )

    seed = int(row["uuid"].replace("-", "")[:8], 16) % (2**31 - 1)
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(seed)

    base_len = total_seq_len // num_seqs
    rem = total_seq_len % num_seqs
    lens = [base_len + (1 if i < rem else 0) for i in range(num_seqs)]
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)

    q = (
        torch_mod.randn((total_seq_len, hq, d), generator=gen, dtype=torch_mod.float32).to(
            device=device, dtype=torch_mod.bfloat16
        )
        * 0.1
    )
    k = (
        torch_mod.randn((total_seq_len, hk, d), generator=gen, dtype=torch_mod.float32).to(
            device=device, dtype=torch_mod.bfloat16
        )
        * 0.1
    )
    v = (
        torch_mod.randn((total_seq_len, hv, d), generator=gen, dtype=torch_mod.float32).to(
            device=device, dtype=torch_mod.bfloat16
        )
        * 0.1
    )
    has_state = row.get("inputs", {}).get("state") is not None
    state = (
        torch_mod.randn((num_seqs, hv, d, d), generator=gen, dtype=torch_mod.float32).to(
            device=device
        )
        * 0.05
        if has_state
        else None
    )
    A_log = torch_mod.randn((hv,), generator=gen, dtype=torch_mod.float32).to(device=device) * 0.1
    a = (
        torch_mod.randn((total_seq_len, hv), generator=gen, dtype=torch_mod.float32).to(
            device=device, dtype=torch_mod.bfloat16
        )
        * 0.1
    )
    dt_bias = torch_mod.randn((hv,), generator=gen, dtype=torch_mod.float32).to(device=device) * 0.1
    b = (
        torch_mod.randn((total_seq_len, hv), generator=gen, dtype=torch_mod.float32).to(
            device=device, dtype=torch_mod.bfloat16
        )
        * 0.1
    )
    cu_seqlens = torch_mod.tensor(cu, dtype=torch_mod.int64, device=device)
    scale = 1.0 / math.sqrt(d)
    return (q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale)


def build_timing_baseline(
    mode: str,
    ref_fn: Any,
    _torch_mod: Any,
    cuda_available: bool,
    _task_pack: Any = None,
) -> tuple[Any, str]:
    """Return (baseline_fn, baseline_name); supports pinned FLA v0.5.2 adapter on CUDA."""
    if mode == "reference" or not cuda_available:
        return ref_fn, "reference"
    if mode != "fla":
        raise ValueError(f"Unsupported timing_baseline mode: {mode}")

    os.environ.update(FLA_ENVIRONMENT)
    try:
        fla_mod = importlib.import_module("fla.ops.gated_delta_rule")
    except ImportError as exc:
        raise RuntimeError(
            "FLA baseline requested (timing_baseline='fla') but 'flash-linear-attention' is not installed. "
            "Install pinned FLA v0.5.2 via: "
            f"pip install --no-deps git+https://github.com/fla-org/flash-linear-attention.git@{FLA_COMMIT} "
            "or pass --timing-baseline reference explicitly."
        ) from exc

    chunk_gdn = fla_mod.chunk_gated_delta_rule
    recurrent_gdn = fla_mod.fused_recurrent_gated_delta_rule

    def _run_fla(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
        op = recurrent_gdn if q.shape[0] <= 64 else chunk_gdn
        output, new_state = op(
            q=q.unsqueeze(0),
            k=k.unsqueeze(0),
            v=v.unsqueeze(0),
            g=a.unsqueeze(0),
            beta=b.unsqueeze(0),
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=state,
            output_final_state=True,
            scale=128 ** -0.5 if scale is None or scale == 0.0 else scale,
            use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
        )
        return output.squeeze(0), new_state

    return _run_fla, FLA_BASELINE_NAME


def extra_correctness_check(
    cand_fn: Any, ref_fn: Any, torch_mod: Any, device: str, task_pack: Any
) -> tuple[bool, str]:
    """One untimed token distinguishes projection before and after state decay."""
    axes = task_pack.definition["axes"]
    hq, hk, hv, dim = (
        axes[name]["value"]
        for name in ("num_q_heads", "num_k_heads", "num_v_heads", "head_size")
    )
    q = torch_mod.zeros((1, hq, dim), dtype=torch_mod.bfloat16, device=device)
    k = torch_mod.zeros((1, hk, dim), dtype=torch_mod.bfloat16, device=device)
    v = torch_mod.zeros((1, hv, dim), dtype=torch_mod.bfloat16, device=device)
    state = torch_mod.zeros((1, hv, dim, dim), dtype=torch_mod.float32, device=device)
    q[..., 0] = 1
    k[..., 0] = 1
    v[..., 1] = 1
    state[..., 0, 0] = 1
    per_head = torch_mod.zeros(hv, dtype=torch_mod.float32, device=device)
    per_token = torch_mod.zeros((1, hv), dtype=torch_mod.bfloat16, device=device)
    cu = torch_mod.tensor([0, 1], dtype=torch_mod.int64, device=device)
    args = (q, k, v, state, per_head, per_token, per_head, per_token, cu, 1 / math.sqrt(dim))
    c_o, c_s = cand_fn(*args)
    r_o, r_s = ref_fn(*args)
    ok = (
        c_o.shape == r_o.shape
        and c_s.shape == r_s.shape
        and bool(torch_mod.allclose(c_o.float(), r_o.float(), atol=2e-2, rtol=2e-2))
        and bool(torch_mod.allclose(c_s.float(), r_s.float(), atol=2e-2, rtol=2e-2))
    )
    return ok, "ok" if ok else _DECAY_REGRESSION_ERROR
