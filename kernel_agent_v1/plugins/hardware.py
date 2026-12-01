"""Pluggable Hardware Knowledge Base (HardwarePack) schema, loader, and rule matcher."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

from kernel_agent_v1.wiki import KnowledgeEntry


_SUPPORTED_OPS = frozenset({">", ">=", "<", "<=", "==", "!="})


def _compare(actual: float, op: str, threshold: float) -> bool:
    if op == ">":
        return actual > threshold
    if op == ">=":
        return actual >= threshold
    if op == "<":
        return actual < threshold
    if op == "<=":
        return actual <= threshold
    if op == "==":
        return actual == threshold
    if op == "!=":
        return actual != threshold
    return False


def _parse_list_value(raw: str) -> tuple[str, ...]:
    s = raw.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return ()
        return tuple(
            item.strip().strip("\"'")
            for item in inner.split(",")
            if item.strip().strip("\"'")
        )
    if not s:
        return ()
    return tuple(
        item.strip().strip("\"'")
        for item in s.split(",")
        if item.strip().strip("\"'")
    )


def parse_knowledge_markdown(
    path: Path,
    *,
    default_gpu_arch: str,
    default_toolchain: str,
    id_prefix: str = "hw",
) -> KnowledgeEntry:
    """Parse a Markdown knowledge file with optional YAML-like frontmatter (stdlib-only)."""
    raw_text = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw_text.strip()

    if raw_text.startswith("---"):
        parts = re.split(r"^---\s*$", raw_text, maxsplit=2, flags=re.MULTILINE)
        if len(parts) >= 3:
            header_block = parts[1]
            body = parts[2].strip()
            for line in header_block.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip().strip("\"'")

    stem = path.stem
    entry_id = meta.get("entry_id") or f"{id_prefix}-{stem}"
    gpu_arch = meta.get("gpu_arch") or default_gpu_arch
    toolchain = meta.get("toolchain") or default_toolchain
    topic = meta.get("topic") or stem.replace("-", "_")
    source = meta.get("source") or f"Knowledge pack ({path.name})"
    scope = meta.get("scope") or f"{gpu_arch} / {topic}"
    version = meta.get("version") or toolchain
    keywords = _parse_list_value(meta.get("keywords", ""))
    if not keywords:
        keywords = tuple(tok for tok in re.split(r"[^a-zA-Z0-9_.]+", stem.lower()) if tok)
    bottleneck_tags = _parse_list_value(meta.get("bottleneck_tags", ""))

    return KnowledgeEntry(
        entry_id=entry_id,
        gpu_arch=gpu_arch,
        toolchain=toolchain,
        topic=topic,
        source=source,
        scope=scope,
        version=version,
        guidance=body,
        keywords=keywords,
        bottleneck_tags=bottleneck_tags,
    )


def load_knowledge_directory(
    knowledge_dir: Path,
    *,
    default_gpu_arch: str,
    default_toolchain: str,
    id_prefix: str = "hw",
) -> tuple[KnowledgeEntry, ...]:
    """Load all .md and .json knowledge entries from a directory in deterministic order."""
    if not knowledge_dir.exists() or not knowledge_dir.is_dir():
        return ()
    entries: list[KnowledgeEntry] = []
    for fp in sorted(knowledge_dir.iterdir()):
        if fp.is_dir():
            continue
        suffix = fp.suffix.lower()
        if suffix == ".md":
            entries.append(
                parse_knowledge_markdown(
                    fp,
                    default_gpu_arch=default_gpu_arch,
                    default_toolchain=default_toolchain,
                    id_prefix=id_prefix,
                )
            )
        elif suffix == ".json":
            raw = json.loads(fp.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("entries", [raw])
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                entries.append(
                    KnowledgeEntry(
                        entry_id=str(item.get("entry_id") or f"{id_prefix}-{fp.stem}-{idx}"),
                        gpu_arch=str(item.get("gpu_arch") or default_gpu_arch),
                        toolchain=str(item.get("toolchain") or default_toolchain),
                        topic=str(item.get("topic") or fp.stem),
                        source=str(item.get("source") or f"Knowledge pack ({fp.name})"),
                        scope=str(item.get("scope") or default_gpu_arch),
                        version=str(item.get("version") or default_toolchain),
                        guidance=str(item.get("guidance") or "").strip(),
                        keywords=tuple(str(x) for x in item.get("keywords", ())),
                        bottleneck_tags=tuple(str(x) for x in item.get("bottleneck_tags", ())),
                    )
                )
    return tuple(entries)


@dataclass(frozen=True)
class DiagnosticRule:
    """Declarative mapping from numeric profiler/compiler metrics to structured bottlenecks."""

    rule_id: str
    bottleneck: str
    metric: str
    op: str
    value: float
    severity: str = "medium"
    explanation_template: str = ""
    suggested_actions: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiagnosticRule":
        when = data.get("when") or {}
        metric = str(when.get("metric") or data.get("metric") or "").strip()
        op = str(when.get("op") or data.get("op") or ">").strip()
        val = float(when.get("value") if "value" in when else data.get("value", 0.0))
        return cls(
            rule_id=str(data["rule_id"]),
            bottleneck=str(data["bottleneck"]),
            metric=metric,
            op=op,
            value=val,
            severity=str(data.get("severity", "medium")),
            explanation_template=str(data.get("explanation_template", "")),
            suggested_actions=tuple(str(x) for x in data.get("suggested_actions", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "bottleneck": self.bottleneck,
            "when": {"metric": self.metric, "op": self.op, "value": self.value},
            "severity": self.severity,
            "explanation_template": self.explanation_template,
            "suggested_actions": list(self.suggested_actions),
        }

    def evaluate(self, metrics: dict[str, Any]) -> dict[str, Any] | None:
        if self.metric not in metrics:
            return None
        raw = metrics[self.metric]
        if raw is None or isinstance(raw, bool):
            return None
        try:
            actual = float(raw)
        except (TypeError, ValueError):
            return None
        if not _compare(actual, self.op, self.value):
            return None
        if self.explanation_template:
            try:
                explanation = self.explanation_template.format(
                    metric=self.metric, value=actual, threshold=self.value
                )
            except (KeyError, ValueError, IndexError):
                explanation = f"{self.metric}={actual} triggered {self.op} {self.value}"
        else:
            explanation = f"{self.metric}={actual} triggered {self.op} {self.value}"
        return {
            "rule_id": self.rule_id,
            "bottleneck": self.bottleneck,
            "severity": self.severity,
            "metric": self.metric,
            "observed_value": actual,
            "threshold": self.value,
            "op": self.op,
            "explanation": explanation,
            "suggested_actions": list(self.suggested_actions),
        }


@dataclass(frozen=True)
class HardwarePack:
    """Self-contained pluggable hardware profile, knowledge base, and diagnostic rule set."""

    pack_id: str
    gpu_name: str
    sm_arch: str
    vendor: str = "nvidia"
    arch_family: str = ""
    compute_capability: str = ""
    default_toolchain: str = "cuda-12.6/triton-3.1"
    aliases: tuple[str, ...] = ()
    specs: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, list[str]] = field(default_factory=dict)
    profiler: dict[str, Any] = field(default_factory=dict)
    entries: tuple[KnowledgeEntry, ...] = ()
    diagnostic_rules: tuple[DiagnosticRule, ...] = ()
    schema_version: str = "1.0"
    source_dir: Path | None = None

    def all_aliases(self) -> tuple[str, ...]:
        seen: list[str] = []
        for candidate in (self.pack_id, self.gpu_name, self.sm_arch, *self.aliases):
            if candidate and candidate.lower() not in {s.lower() for s in seen}:
                seen.append(candidate)
        return tuple(seen)

    def prompt_summary(self) -> dict[str, Any]:
        """Compact, structured hardware specification safe for LLM prompts."""
        return {
            "pack_id": self.pack_id,
            "gpu_name": self.gpu_name,
            "vendor": self.vendor,
            "arch_family": self.arch_family,
            "compute_capability": self.compute_capability,
            "sm_arch": self.sm_arch,
            "toolchain": self.default_toolchain,
            "specs": dict(self.specs),
            "capabilities": {k: list(v) for k, v in self.capabilities.items()},
            "profiler": dict(self.profiler),
        }

    def match_diagnostic_rules(self, metrics: dict[str, Any]) -> list[dict[str, Any]]:
        """Evaluate declarative diagnostic rules against measured NCU or compiler metrics."""
        matched: list[dict[str, Any]] = []
        for rule in self.diagnostic_rules:
            hit = rule.evaluate(metrics)
            if hit is not None:
                matched.append(hit)
        return matched

    @property
    def l2_flush_bytes(self) -> int:
        """Recommended buffer size in bytes to flush this GPU's L2 cache cleanly."""
        l2_mb = self.specs.get("l2_cache_mb")
        try:
            mb = float(l2_mb) if l2_mb is not None else 0.0
        except (TypeError, ValueError):
            mb = 0.0
        if mb > 0:
            return max(32, int(math.ceil(mb * 1.35))) * 1024 * 1024
        return 64 * 1024 * 1024

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pack_id": self.pack_id,
            "gpu_name": self.gpu_name,
            "vendor": self.vendor,
            "arch_family": self.arch_family,
            "compute_capability": self.compute_capability,
            "sm_arch": self.sm_arch,
            "default_toolchain": self.default_toolchain,
            "aliases": list(self.aliases),
            "entry_count": len(self.entries),
            "diagnostic_rule_count": len(self.diagnostic_rules),
            "source_dir": str(self.source_dir) if self.source_dir else None,
        }


def validate_hardware_pack(pack_dir: str | Path) -> list[str]:
    """Validate a hardware pack directory against the HardwarePack schema."""
    root = Path(pack_dir)
    errors: list[str] = []
    if not root.exists() or not root.is_dir():
        return [f"hardware pack directory does not exist: {root}"]

    manifest_path = root / "hardware.json"
    if not manifest_path.exists():
        return [f"missing required hardware.json in {root}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid JSON in {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return ["hardware.json must contain a JSON object"]

    for req in ("pack_id", "gpu_name", "sm_arch"):
        if not isinstance(manifest.get(req), str) or not manifest[req].strip():
            errors.append(f"hardware.json missing non-empty string field '{req}'")

    knowledge_dir = root / "knowledge"
    if not knowledge_dir.exists() or not knowledge_dir.is_dir():
        errors.append(f"missing required knowledge/ directory in {root}")
    else:
        entries = load_knowledge_directory(
            knowledge_dir,
            default_gpu_arch=str(manifest.get("gpu_name") or "generic"),
            default_toolchain=str(manifest.get("default_toolchain") or "default"),
        )
        if not entries:
            errors.append(f"knowledge/ directory in {root} contains no .md or .json entries")

    rules_path = root / "diagnostic_rules.json"
    if rules_path.exists():
        try:
            raw_rules = json.loads(rules_path.read_text(encoding="utf-8"))
            rules_list = raw_rules.get("rules", []) if isinstance(raw_rules, dict) else raw_rules
            if not isinstance(rules_list, list):
                errors.append("diagnostic_rules.json must contain a list or {'rules': [...]}")
            else:
                for idx, item in enumerate(rules_list):
                    if not isinstance(item, dict):
                        errors.append(f"diagnostic_rules[{idx}] must be an object")
                        continue
                    when = item.get("when") or {}
                    metric = str(when.get("metric") or item.get("metric") or "").strip()
                    op = str(when.get("op") or item.get("op") or "")
                    if not metric:
                        errors.append(f"diagnostic_rules[{idx}] missing non-empty metric")
                    if op not in _SUPPORTED_OPS:
                        errors.append(f"diagnostic_rules[{idx}] unsupported op '{op}'")
                    raw_val = when.get("value") if "value" in when else item.get("value")
                    if raw_val is None or isinstance(raw_val, bool):
                        errors.append(f"diagnostic_rules[{idx}] missing numeric value")
                    else:
                        try:
                            float(raw_val)
                        except (TypeError, ValueError):
                            errors.append(f"diagnostic_rules[{idx}] non-numeric value '{raw_val}'")
                    if not item.get("rule_id") or not item.get("bottleneck"):
                        errors.append(f"diagnostic_rules[{idx}] missing rule_id or bottleneck")
                    tmpl = item.get("explanation_template")
                    if isinstance(tmpl, str) and tmpl:
                        try:
                            tmpl.format(metric=metric or "m", value=0.0, threshold=0.0)
                        except (KeyError, ValueError, IndexError) as fmt_exc:
                            errors.append(
                                f"diagnostic_rules[{idx}] invalid explanation_template: {fmt_exc}"
                            )
        except Exception as exc:
            errors.append(f"invalid diagnostic_rules.json: {exc}")

    return errors


def load_hardware_pack(pack_dir: str | Path) -> HardwarePack:
    """Load and validate a HardwarePack from a directory."""
    root = Path(pack_dir).resolve()
    errors = validate_hardware_pack(root)
    if errors:
        raise ValueError(f"Invalid hardware pack at {root}: {'; '.join(errors)}")

    manifest = json.loads((root / "hardware.json").read_text(encoding="utf-8"))
    gpu_name = str(manifest["gpu_name"]).strip()
    toolchain = str(manifest.get("default_toolchain") or "cuda-12.6/triton-3.1")
    entries = load_knowledge_directory(
        root / "knowledge",
        default_gpu_arch=gpu_name,
        default_toolchain=toolchain,
        id_prefix=f"hw-{manifest['pack_id']}",
    )

    rules: list[DiagnosticRule] = []
    rules_path = root / "diagnostic_rules.json"
    if rules_path.exists():
        raw_rules = json.loads(rules_path.read_text(encoding="utf-8"))
        rules_list = raw_rules.get("rules", []) if isinstance(raw_rules, dict) else raw_rules
        for item in rules_list:
            rules.append(DiagnosticRule.from_dict(item))

    caps_raw = manifest.get("capabilities") or {}
    capabilities = {
        str(k): [str(x) for x in v]
        for k, v in caps_raw.items()
        if isinstance(v, list)
    }

    return HardwarePack(
        schema_version=str(manifest.get("schema_version") or "1.0"),
        pack_id=str(manifest["pack_id"]).strip(),
        gpu_name=gpu_name,
        sm_arch=str(manifest["sm_arch"]).strip(),
        vendor=str(manifest.get("vendor") or "nvidia").strip(),
        arch_family=str(manifest.get("arch_family") or "").strip(),
        compute_capability=str(manifest.get("compute_capability") or "").strip(),
        default_toolchain=toolchain,
        aliases=tuple(str(x) for x in manifest.get("aliases", ())),
        specs=dict(manifest.get("specs") or {}),
        capabilities=capabilities,
        profiler=dict(manifest.get("profiler") or {}),
        entries=entries,
        diagnostic_rules=tuple(rules),
        source_dir=root,
    )
