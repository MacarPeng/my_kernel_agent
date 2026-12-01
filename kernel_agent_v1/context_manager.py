"""Lightweight context-window budgeter and cross-route run memory (MVP guardrail).

Keeps every LLM request payload bounded in size (preventing context overflow on
long campaigns like V500) while retaining high-signal recent evidence, ancestor
diagnoses, and distilled cross-route lessons (wins + failure anti-patterns).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class ContextBudget:
    """Hard bounds for LLM user payloads and per-section sliding windows."""

    max_user_chars: int = 36_000
    max_route_experiments: int = 6
    max_reusable_evidence: int = 4
    max_diagnoses: int = 4
    max_diagnosis_field_chars: int = 600
    max_branch_evidence: int = 24
    max_error_chars: int = 2_000
    max_cases_in_evidence: int = 12
    max_verified_wins: int = 8
    max_failure_patterns: int = 8


def _truncate_str(text: Any, limit: int) -> str:
    s = str(text or "")
    if len(s) <= limit:
        return s
    return s[: max(0, limit - 15)] + "...[truncated]"


def _json_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False))


def compact_route_context(
    route_ctx: dict[str, Any], budget: ContextBudget = ContextBudget()
) -> dict[str, Any]:
    """Bound route_context experiments & reusable_evidence so wiki_lookup never grows unbounded."""
    if not route_ctx:
        return {}
    out = dict(route_ctx)

    exps = route_ctx.get("experiments")
    if isinstance(exps, list):
        omitted = max(0, len(exps) - budget.max_route_experiments)
        tail = exps[-budget.max_route_experiments :] if budget.max_route_experiments > 0 else []
        compact_exps: list[dict[str, Any]] = []
        for e in tail:
            if not isinstance(e, dict):
                continue
            tr = e.get("trusted_results") or {}
            compact_exps.append(
                {
                    "version_id": e.get("version_id"),
                    "artifact_id": e.get("artifact_id"),
                    "parent": e.get("source_parent_version"),
                    "changes": _truncate_str(e.get("changes", ""), 180),
                    "verdict": e.get("final_verdict"),
                    "geomean_speedup": tr.get("geomean_speedup"),
                }
            )
        out["experiments"] = compact_exps
        if omitted:
            out["older_experiments_omitted"] = omitted

    rev = route_ctx.get("reusable_evidence")
    if isinstance(rev, list):
        omitted_ev = max(0, len(rev) - budget.max_reusable_evidence)
        tail_ev = rev[-budget.max_reusable_evidence :] if budget.max_reusable_evidence > 0 else []
        compact_rev: list[dict[str, Any]] = []
        for item in tail_ev:
            if not isinstance(item, dict):
                continue
            entry = {
                "receipt_id": item.get("receipt_id"),
                "version_id": item.get("version_id"),
                "kind": item.get("kind"),
                "scope": item.get("scope"),
            }
            summary = item.get("summary")
            if isinstance(summary, dict):
                pruned_sum: dict[str, Any] = {}
                if summary.get("geomean_speedup") is not None:
                    pruned_sum["geomean_speedup"] = summary["geomean_speedup"]
                obs = summary.get("observations")
                if isinstance(obs, dict):
                    pruned_sum["observations"] = {
                        k: obs[k]
                        for k in (
                            "primary_kernel",
                            "roofline_regime",
                            "top_stall_reason",
                            "top_stall_pct",
                            "register_spill_detected",
                            "error",
                        )
                        if k in obs and obs[k] is not None
                    }
                    if not pruned_sum["observations"] and _json_len(obs) <= 400:
                        pruned_sum["observations"] = obs
                elif obs is not None:
                    pruned_sum["observations"] = _truncate_str(obs, 300)
                if pruned_sum:
                    entry["summary"] = pruned_sum
            compact_rev.append(entry)
        out["reusable_evidence"] = compact_rev
        if omitted_ev:
            out["older_reusable_evidence_omitted"] = omitted_ev

    return out


def compact_wiki_lookup(
    lookup_dict: dict[str, Any],
    *,
    budget: ContextBudget = ContextBudget(),
    strip_hardware_spec: bool = False,
) -> dict[str, Any]:
    """Compact a serialized WikiLookupResult and optionally strip duplicated hardware_spec."""
    out = dict(lookup_dict)
    if strip_hardware_spec:
        out.pop("hardware_spec", None)
    rc = out.get("route_context")
    if isinstance(rc, dict) and rc:
        out["route_context"] = compact_route_context(rc, budget)
    return out


def compact_diagnoses(
    diagnoses: list[dict[str, Any]], budget: ContextBudget = ContextBudget()
) -> list[dict[str, Any]]:
    """Keep the most recent diagnoses and cap verbose narrative fields."""
    if not diagnoses:
        return []
    tail = diagnoses[-budget.max_diagnoses :] if budget.max_diagnoses > 0 else []
    compact: list[dict[str, Any]] = []
    for item in tail:
        if not isinstance(item, dict):
            continue
        row: dict[str, Any] = {
            "receipt_id": item.get("receipt_id"),
            "direction_id": item.get("direction_id"),
            "version_id": item.get("version_id"),
            "artifact_id": item.get("artifact_id"),
            "block_id": item.get("block_id"),
        }
        for key in ("observation", "explanation", "limitations", "design_impact"):
            if item.get(key):
                row[key] = _truncate_str(item[key], budget.max_diagnosis_field_chars)
        compact.append(row)
    return compact


def compact_evidence_payload(
    payload: dict[str, Any], budget: ContextBudget = ContextBudget()
) -> dict[str, Any]:
    """Prune oversized per-case arrays and tracebacks while preserving failures & extremes."""
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)

    for err_key in ("error", "compiler_stderr", "stderr"):
        if isinstance(out.get(err_key), str) and len(out[err_key]) > budget.max_error_chars:
            raw = out[err_key]
            # Keep the tail of tracebacks (root error is usually at the end)
            out[err_key] = "...[truncated]...\n" + raw[-(budget.max_error_chars - 20) :]

    cases = out.get("cases")
    if isinstance(cases, list) and len(cases) > budget.max_cases_in_evidence:
        failed = [c for c in cases if isinstance(c, dict) and not c.get("correct", True)]
        passed = [c for c in cases if isinstance(c, dict) and c.get("correct", True)]
        # Sort passed cases by speedup (baseline/candidate) to surface slowest bottlenecks first
        def _speedup(c: dict[str, Any]) -> float:
            b = float(c.get("baseline_ms") or 0.0)
            t = float(c.get("candidate_ms") or 1.0)
            return b / max(t, 1e-9) if b > 0 else 1.0

        passed_sorted = sorted(passed, key=_speedup)
        slots = max(2, budget.max_cases_in_evidence - len(failed))
        slowest_n = max(1, (slots * 2) // 3)
        fastest_n = max(1, slots - slowest_n)
        kept = failed[: budget.max_cases_in_evidence] + passed_sorted[:slowest_n]
        if len(passed_sorted) > slowest_n:
            kept += passed_sorted[-fastest_n:]
        out["cases"] = kept
        out["cases_omitted"] = max(0, len(cases) - len(kept))

    return out


def compact_branch_context(
    context: dict[str, Any], budget: ContextBudget = ContextBudget()
) -> dict[str, Any]:
    """Bound branch-discovery payload while keeping at least one valid receipt per route."""
    out = dict(context)
    evidence = out.get("evidence")
    if isinstance(evidence, dict) and len(evidence) > budget.max_branch_evidence:
        items = list(evidence.items())
        kept: dict[str, Any] = {}
        # Guarantee at least one latest receipt per direction_id so parent/receipt validation succeeds
        for rid, row in reversed(items):
            d_id = row.get("direction_id") if isinstance(row, dict) else None
            if d_id and not any(
                isinstance(v, dict) and v.get("direction_id") == d_id for v in kept.values()
            ):
                kept[rid] = row
        # Fill remaining budget with most recent receipts
        for rid, row in reversed(items):
            if len(kept) >= budget.max_branch_evidence:
                break
            if rid not in kept:
                kept[rid] = row
        out["evidence"] = kept
        out["older_evidence_omitted"] = len(evidence) - len(kept)

    routes = out.get("routes")
    if isinstance(routes, dict):
        out["routes"] = {
            k: {
                **v,
                "hypothesis": _truncate_str(v.get("hypothesis", ""), 200),
            }
            if isinstance(v, dict)
            else v
            for k, v in routes.items()
        }
    return out


def fit_user_payload(
    payload: dict[str, Any], budget: ContextBudget = ContextBudget()
) -> dict[str, Any]:
    """Final hard safety guardrail ensuring serialized JSON stays within budget.max_user_chars."""
    out = dict(payload)
    if _json_len(out) <= budget.max_user_chars:
        return out

    trimmed: list[str] = []

    # Priority order of low-to-medium priority context sections to prune first
    if isinstance(out.get("available_diagnoses"), list) and len(out["available_diagnoses"]) > 2:
        out["available_diagnoses"] = out["available_diagnoses"][-2:]
        trimmed.append("available_diagnoses:tail2")
        if _json_len(out) <= budget.max_user_chars:
            out["_context_trimmed"] = trimmed
            return out

    if isinstance(out.get("prior_diagnostic_evidence"), list) and len(out["prior_diagnostic_evidence"]) > 1:
        out["prior_diagnostic_evidence"] = out["prior_diagnostic_evidence"][-1:]
        trimmed.append("prior_diagnostic_evidence:tail1")
        if _json_len(out) <= budget.max_user_chars:
            out["_context_trimmed"] = trimmed
            return out

    if isinstance(out.get("related_measurements"), list) and len(out["related_measurements"]) > 4:
        out["related_measurements"] = out["related_measurements"][-4:]
        trimmed.append("related_measurements:tail4")
        if _json_len(out) <= budget.max_user_chars:
            out["_context_trimmed"] = trimmed
            return out

    if isinstance(out.get("wiki_lookup"), dict):
        wl = dict(out["wiki_lookup"])
        if isinstance(wl.get("route_context"), dict):
            rc = dict(wl["route_context"])
            rc.pop("reusable_evidence", None)
            if isinstance(rc.get("experiments"), list):
                rc["experiments"] = rc["experiments"][-3:]
            wl["route_context"] = rc
            out["wiki_lookup"] = wl
            trimmed.append("wiki_lookup.route_context:minimal")
            if _json_len(out) <= budget.max_user_chars:
                out["_context_trimmed"] = trimmed
                return out

    if isinstance(out.get("evidence"), list):
        out["evidence"] = [
            {
                **ev,
                "payload": compact_evidence_payload(
                    ev.get("payload", {}),
                    ContextBudget(max_cases_in_evidence=4, max_error_chars=800),
                ),
            }
            if isinstance(ev, dict)
            else ev
            for ev in out["evidence"][-2:]
        ]
        trimmed.append("evidence:compact")
        if _json_len(out) <= budget.max_user_chars:
            out["_context_trimmed"] = trimmed
            return out

    if isinstance(out.get("available_diagnoses"), list) and out["available_diagnoses"]:
        out["available_diagnoses"] = [
            {
                "receipt_id": d.get("receipt_id"),
                "version_id": d.get("version_id"),
                "design_impact": _truncate_str(d.get("design_impact", ""), 240),
            }
            for d in out["available_diagnoses"][-2:]
            if isinstance(d, dict)
        ]
        trimmed.append("available_diagnoses:impact_only")
        if _json_len(out) <= budget.max_user_chars:
            out["_context_trimmed"] = trimmed
            return out

    # Last resort: strip verbose reference code inside task_definition if parent_files already supplied
    if (
        isinstance(out.get("task_definition"), dict)
        and "reference" in out["task_definition"]
        and out.get("parent_files") is not None
    ):
        td = dict(out["task_definition"])
        td["reference"] = "<omitted_for_context_budget; see parent_files>"
        out["task_definition"] = td
        trimmed.append("task_definition.reference:omitted")

    if trimmed:
        out["_context_trimmed"] = trimmed
    return out


@dataclass
class RunMemory:
    """Minimal bounded cross-route lesson store (verified wins + failure anti-patterns)."""

    budget: ContextBudget = field(default_factory=ContextBudget)
    verified_wins: list[dict[str, Any]] = field(default_factory=list)
    failure_patterns: list[dict[str, Any]] = field(default_factory=list)

    def record_win(
        self,
        *,
        version_id: str,
        direction_id: str,
        geomean_speedup: float,
        summary: str,
    ) -> None:
        if any(w.get("version_id") == version_id for w in self.verified_wins):
            return
        self.verified_wins.append(
            {
                "version_id": version_id,
                "direction_id": direction_id,
                "geomean_speedup": round(float(geomean_speedup), 4),
                "summary": _truncate_str(summary, 180),
            }
        )
        if len(self.verified_wins) > self.budget.max_verified_wins:
            self.verified_wins = self.verified_wins[-self.budget.max_verified_wins :]

    def record_failure(
        self,
        *,
        version_id: str | None,
        direction_id: str,
        status: str,
        error: str,
    ) -> None:
        snippet = _truncate_str(error.strip().splitlines()[-1] if error.strip() else status, 180)
        sig = (status, snippet.lower())
        if any((f.get("status"), str(f.get("lesson", "")).lower()) == sig for f in self.failure_patterns):
            return
        self.failure_patterns.append(
            {
                "version_id": version_id,
                "direction_id": direction_id,
                "status": status,
                "lesson": snippet,
            }
        )
        if len(self.failure_patterns) > self.budget.max_failure_patterns:
            self.failure_patterns = self.failure_patterns[-self.budget.max_failure_patterns :]

    def to_prompt_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.verified_wins:
            out["verified_wins"] = list(self.verified_wins)
        if self.failure_patterns:
            out["failure_patterns"] = list(self.failure_patterns)
        return out


def _sanitize_slug(value: str | None, fallback: str = "none") -> str:
    raw = str(value or "").strip()
    if not raw:
        return fallback
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")
    return slug[:40] if slug else fallback


def _extract_receipt_ids(raw_payload: dict[str, Any]) -> list[str]:
    seen: list[str] = []

    def _add(val: Any) -> None:
        if isinstance(val, str) and val and val not in seen:
            seen.append(val)

    for ev in raw_payload.get("evidence") or ():
        if isinstance(ev, dict):
            _add(ev.get("receipt_id"))
    if isinstance(raw_payload.get("evidence"), dict):
        for rid in raw_payload["evidence"].keys():
            _add(rid)
    if isinstance(raw_payload.get("measurement"), dict):
        _add(raw_payload["measurement"].get("receipt_id"))
    for diag in raw_payload.get("available_diagnoses") or ():
        if isinstance(diag, dict):
            _add(diag.get("receipt_id"))
    for diag in raw_payload.get("new_diagnoses") or ():
        if isinstance(diag, dict):
            _add(diag.get("receipt_id"))
    return seen


class ContextArchive:
    """Local pre-compaction raw context archive with structured JSONL index for exact recall/audit.

    Directory layout under `<run_dir>/context_archive/`:
      - `index.jsonl`: one JSON index record per archived payload
      - `blobs/<archive_id>.json`: full uncompacted payload snapshot

    Index ID rule:
      `ctx-{seq:05d}-{role}-{version_id}-{direction_id}`
    Query dimensions:
      `archive_id`, `role`, `direction_id`, `version_id`, `artifact_id`, `receipt_id`, `lookup_id`.
    """

    def __init__(
        self,
        archive_dir: str | Path,
        *,
        clock: Any | None = None,
        save_untrimmed: bool = False,
    ) -> None:
        self.root = Path(archive_dir)
        self.blobs_dir = self.root / "blobs"
        self.index_path = self.root / "index.jsonl"
        self.clock = clock
        self.save_untrimmed = save_untrimmed
        self._seq = self._scan_existing_seq()

    def _scan_existing_seq(self) -> int:
        if not self.index_path.exists():
            return 0
        count = 0
        with self.index_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def record_if_compacted(
        self,
        *,
        role: str,
        raw_payload: dict[str, Any],
        compacted_payload: dict[str, Any],
        direction_id: str | None = None,
        version_id: str | None = None,
        artifact_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Persist raw_payload before compaction if anything was pruned (or save_untrimmed=True)."""
        raw_json = json.dumps(raw_payload, ensure_ascii=False)
        comp_json = json.dumps(compacted_payload, ensure_ascii=False)
        raw_chars = len(raw_json)
        comp_chars = len(comp_json)
        trimmed_steps = list(compacted_payload.get("_context_trimmed") or [])
        was_compacted = (raw_chars > comp_chars) or (raw_json != comp_json) or bool(trimmed_steps)
        if not was_compacted and not self.save_untrimmed:
            return None

        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._seq += 1

        # Infer metadata from raw_payload when not explicitly supplied
        target = raw_payload.get("target") if isinstance(raw_payload.get("target"), dict) else {}
        meas = raw_payload.get("measurement") if isinstance(raw_payload.get("measurement"), dict) else {}
        head = raw_payload.get("head") if isinstance(raw_payload.get("head"), dict) else {}
        head_target = head.get("target") if isinstance(head.get("target"), dict) else {}
        wl = raw_payload.get("wiki_lookup") if isinstance(raw_payload.get("wiki_lookup"), dict) else {}

        d_id = direction_id or raw_payload.get("direction_id") or meas.get("direction_id") or head.get("direction_id")
        v_id = version_id or target.get("version_id") or meas.get("version_id") or head_target.get("version_id")
        a_id = artifact_id or target.get("artifact_id") or meas.get("artifact_id") or head_target.get("artifact_id")
        lookup_id = wl.get("lookup_id")
        receipt_ids = _extract_receipt_ids(raw_payload)

        archive_id = (
            f"ctx-{self._seq:05d}-{_sanitize_slug(role, 'llm')}"
            f"-{_sanitize_slug(v_id, 'run')}-{_sanitize_slug(d_id, 'global')}"
        )
        blob_rel = f"blobs/{archive_id}.json"
        blob_path = self.root / blob_rel
        raw_bytes = raw_json.encode("utf-8")
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        tmp_path = blob_path.with_suffix(".json.tmp")
        with tmp_path.open("wb") as f:
            f.write(raw_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, blob_path)

        entry = {
            "archive_id": archive_id,
            "seq": self._seq,
            "timestamp": self.clock.now_iso() if self.clock is not None else "",
            "role": role,
            "direction_id": d_id,
            "version_id": v_id,
            "artifact_id": a_id,
            "lookup_id": lookup_id,
            "receipt_ids": receipt_ids,
            "raw_chars": raw_chars,
            "compacted_chars": comp_chars,
            "saved_chars": max(0, raw_chars - comp_chars),
            "trimmed_steps": trimmed_steps,
            "sections": sorted(raw_payload.keys()),
            "sha256": sha256,
            "blob_path": f"{self.root.name}/{blob_rel}",
        }
        with self.index_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()

        return {
            "archive_id": archive_id,
            "raw_chars": raw_chars,
            "compacted_chars": comp_chars,
            "blob_path": entry["blob_path"],
        }

    def list_entries(
        self,
        *,
        role: str | None = None,
        direction_id: str | None = None,
        version_id: str | None = None,
        receipt_id: str | None = None,
        lookup_id: str | None = None,
        trimmed_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Query archived context records by role, direction, version, receipt, or lookup."""
        if not self.index_path.exists():
            return []
        matches: list[dict[str, Any]] = []
        with self.index_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                entry = json.loads(s)
                if role and entry.get("role") != role:
                    continue
                if direction_id and entry.get("direction_id") != direction_id:
                    continue
                if version_id and entry.get("version_id") != version_id:
                    continue
                if lookup_id and entry.get("lookup_id") != lookup_id:
                    continue
                if receipt_id and receipt_id not in (entry.get("receipt_ids") or ()):
                    continue
                if trimmed_only and not entry.get("trimmed_steps"):
                    continue
                matches.append(entry)
        return matches

    def get(
        self,
        archive_id: str,
        *,
        section: str | None = None,
        verify_integrity: bool = True,
    ) -> Any:
        """Load the full pre-compaction payload (or a single top-level section) by archive_id."""
        entries = [e for e in self.list_entries() if e.get("archive_id") == archive_id]
        if not entries:
            raise KeyError(f"Unknown archive_id '{archive_id}' in {self.index_path}")
        entry = entries[-1]
        blob_path = self.blobs_dir / f"{archive_id}.json"
        if not blob_path.exists():
            raise FileNotFoundError(f"Archived blob missing: {blob_path}")
        raw_bytes = blob_path.read_bytes()
        if verify_integrity and entry.get("sha256"):
            actual = hashlib.sha256(raw_bytes).hexdigest()
            if actual != entry["sha256"]:
                raise ValueError(
                    f"Archive integrity mismatch for {archive_id}: {actual} != {entry['sha256']}"
                )
        data = json.loads(raw_bytes.decode("utf-8"))
        if section is not None:
            if section not in data:
                raise KeyError(
                    f"Section '{section}' not found in {archive_id} (available: {sorted(data.keys())})"
                )
            return data[section]
        return data
