"""Pluggable Task Requirements (TaskPack) schema, generic AST validator, and loader."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import importlib.util
import json
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any

from kernel_agent_v1.plugins.hardware import load_knowledge_directory
from kernel_agent_v1.wiki import KnowledgeEntry


DEFAULT_CANDIDATE_FAILURES = ("compile_failed", "candidate_failed", "numerical_failed")


@dataclass(frozen=True)
class RouteTemplate:
    direction_id: str
    hypothesis: str
    priority: float = 1.0


@dataclass(frozen=True)
class RegimeRuleSpec:
    regime_id: str
    description: str = ""
    conditions: tuple[tuple[str, str, float], ...] = ()


@dataclass(frozen=True)
class TaskInterfaceSpec:
    required_args: tuple[str, ...] = ()
    allowed_paths: tuple[str, ...] = ("kernel.py",)
    allowed_top_level_imports: tuple[str, ...] = (
        "triton",
        "torch",
        "math",
        "typing",
        "functools",
    )
    forbidden_calls: tuple[str, ...] = (
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
    )
    forbid_relative_imports: bool = False


@dataclass(frozen=True)
class TaskCorrectnessSpec:
    rtol: float = 1e-2
    atol: float = 1e-2
    notes: str = ""


@dataclass(frozen=True)
class TaskEvaluationSpec:
    num_blocks: int = 4
    default_timing_baseline: str = "reference"
    supported_timing_baselines: tuple[str, ...] = ("reference",)
    baseline_artifact_id: str = "baseline"
    runner_module: str | None = None
    candidate_failure_statuses: tuple[str, ...] = DEFAULT_CANDIDATE_FAILURES


@dataclass(frozen=True)
class TaskPromptRequirements:
    objective: str = ""
    researcher_rules: tuple[str, ...] = ()
    coder_rules: tuple[str, ...] = ()
    branch_discovery_prompt: str = (
        "All known optimization branches for this task have stopped. Propose one new, "
        "testable optimization mechanism distinct from every listed route. Return a JSON "
        "object with parent_direction_id, hypothesis, mechanism, falsification_test, and "
        "receipt_id. Use an existing parent and a supplied receipt from that route. "
        "Use the full benchmark and reference correctness to test the hypothesis."
    )


@dataclass(frozen=True)
class TaskCampaignSpec:
    root_route_id: str = "main"
    root_hypothesis: str = "Optimize kernel on target GPU"
    discovered_prefix: str = "discovered"
    initial_subroutes: tuple[RouteTemplate, ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    schema_version: str
    task_id: str
    display_name: str
    protocol_name: str
    definition_file: str
    workloads_file: str
    seed_dir: str
    entrypoint_file: str = "kernel.py"
    entrypoint_symbol: str = "run"
    aliases: tuple[str, ...] = ()
    artifact_prefix: str = "cand"
    seed_artifact_id: str = "art-seed-v0"
    interface: TaskInterfaceSpec = field(default_factory=TaskInterfaceSpec)
    correctness: TaskCorrectnessSpec = field(default_factory=TaskCorrectnessSpec)
    evaluation: TaskEvaluationSpec = field(default_factory=TaskEvaluationSpec)
    prompt_requirements: TaskPromptRequirements = field(default_factory=TaskPromptRequirements)
    campaign: TaskCampaignSpec = field(default_factory=TaskCampaignSpec)
    regimes: tuple[RegimeRuleSpec, ...] = ()


def validate_python_sources(
    files: dict[str, str],
    *,
    interface: TaskInterfaceSpec,
    entrypoint_file: str = "kernel.py",
    entrypoint_symbol: str = "run",
) -> list[str]:
    """Generic AST/ABI/safety validator driven purely by TaskInterfaceSpec."""
    violations: list[str] = []
    if not files:
        return ["candidate package contains no source files"]

    allowed_imports = frozenset(interface.allowed_top_level_imports)
    forbidden_calls = frozenset(interface.forbidden_calls)
    local_modules = {PurePosixPath(p).stem for p in files}
    entry_fn: ast.FunctionDef | None = None
    entry_class: ast.ClassDef | None = None
    has_entry_file = False

    for rel_path, content in sorted(files.items()):
        p = PurePosixPath(rel_path)
        if p.is_absolute() or ".." in p.parts or p.suffix != ".py" or ".git" in p.parts:
            violations.append(f"invalid candidate source path: {rel_path}")
            continue
        try:
            tree = ast.parse(content, filename=rel_path)
        except SyntaxError as exc:
            violations.append(f"syntax error in {rel_path}: {exc}")
            continue

        if rel_path.lstrip("./") == entrypoint_file.lstrip("./") or p.name == entrypoint_file:
            has_entry_file = True
            entry_fn = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == entrypoint_symbol
                ),
                None,
            )
            entry_class = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == entrypoint_symbol
                ),
                None,
            )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if allowed_imports and top not in (allowed_imports | local_modules):
                        violations.append(
                            f"disallowed import '{alias.name}' in {rel_path} "
                            f"(allowed: {sorted(allowed_imports)})"
                        )
            elif isinstance(node, ast.ImportFrom):
                if interface.forbid_relative_imports and (node.level or 0) > 0:
                    violations.append(f"relative import forbidden in {rel_path}")
                    continue
                mod = node.module or ""
                top = mod.split(".")[0]
                if allowed_imports and top not in (allowed_imports | local_modules):
                    violations.append(
                        f"disallowed import '{mod}' in {rel_path} "
                        f"(allowed: {sorted(allowed_imports)})"
                    )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in forbidden_calls
            ):
                violations.append(
                    f"forbidden host/code call '{node.func.id}' in {rel_path}"
                )

    if not has_entry_file:
        violations.append(f"missing required {entrypoint_file} file")
    elif entry_fn is None and entry_class is None:
        args_desc = ", ".join(interface.required_args)
        violations.append(
            f"{entrypoint_file} must define {entrypoint_symbol}({args_desc})"
        )
    else:
        target_fn = entry_fn
        is_method = False
        if entry_class is not None and target_fn is None:
            is_method = True
            target_fn = next(
                (
                    n
                    for n in entry_class.body
                    if isinstance(n, ast.FunctionDef) and n.name == "forward"
                ),
                None,
            )
            if target_fn is None:
                violations.append(
                    f"{entrypoint_file}::{entrypoint_symbol} must define forward(self, ...)"
                )
        if target_fn is not None:
            if interface.required_args:
                raw_args = [a.arg for a in target_fn.args.args]
                arg_names = raw_args[1:] if (is_method and raw_args and raw_args[0] == "self") else raw_args
                expected = list(interface.required_args)
                if arg_names != expected or target_fn.args.vararg or target_fn.args.kwarg:
                    sig_label = f"{entrypoint_symbol}.forward" if is_method else entrypoint_symbol
                    violations.append(
                        f"{entrypoint_file}::{sig_label} signature {arg_names} "
                        f"!= required ABI {expected}"
                    )
            body = [
                n
                for n in target_fn.body
                if not (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                )
            ]
            if not body or all(isinstance(n, (ast.Pass, ast.Raise)) for n in body):
                violations.append(
                    f"{entrypoint_file}::{entrypoint_symbol} body is empty or unfinished"
                )

    return violations


def _load_optional_plugin_module(plugin_path: Path, task_id: str) -> ModuleType | None:
    if not plugin_path.exists():
        return None
    mod_name = f"kernel_agent_v1_task_plugin_{task_id.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(mod_name, str(plugin_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _default_split_workblocks(
    rows: list[dict[str, Any]], num_blocks: int
) -> dict[str, tuple[str, ...]]:
    uuids = [str(r["uuid"]) for r in rows]
    if not uuids:
        raise ValueError("Task workloads list is empty")
    k = max(1, min(num_blocks, len(uuids)))
    groups: list[list[str]] = [[] for _ in range(k)]
    for idx, uid in enumerate(uuids):
        groups[idx % k].append(uid)
    return {f"W{i + 1}": tuple(g) for i, g in enumerate(groups)}


class TaskPack:
    """Self-contained pluggable kernel optimization task definition & runtime adapter."""

    def __init__(
        self,
        spec: TaskSpec,
        definition: dict[str, Any],
        source_dir: Path,
        knowledge_entries: tuple[KnowledgeEntry, ...] = (),
        plugin_module: ModuleType | None = None,
    ) -> None:
        self.spec = spec
        self.definition = definition
        self.source_dir = source_dir
        self.knowledge_entries = knowledge_entries
        self._plugin_module = plugin_module

    def all_aliases(self) -> tuple[str, ...]:
        seen: list[str] = []
        for cand in (self.spec.task_id, self.spec.display_name, *self.spec.aliases):
            if cand and cand.lower() not in {s.lower() for s in seen}:
                seen.append(cand)
        return tuple(seen)

    def seed_files(self) -> dict[str, str]:
        if self._plugin_module is not None and hasattr(self._plugin_module, "seed_files"):
            return dict(self._plugin_module.seed_files(self))
        seed_root = self.source_dir / self.spec.seed_dir
        files: dict[str, str] = {}
        if seed_root.exists() and seed_root.is_dir():
            for fp in sorted(seed_root.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    rel = fp.relative_to(seed_root).as_posix()
                    files[rel] = fp.read_text(encoding="utf-8")
        if not files and isinstance(self.definition.get("reference"), str):
            files[self.spec.entrypoint_file] = str(self.definition["reference"])
        return files

    def load_workloads(self) -> list[dict[str, Any]]:
        wl_path = self.source_dir / self.spec.workloads_file
        rows: list[dict[str, Any]] = []
        for line in wl_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            rows.append(obj.get("workload", obj))
        return rows

    def load_workblocks(self) -> dict[str, tuple[str, ...]]:
        rows = self.load_workloads()
        if self._plugin_module is not None and hasattr(self._plugin_module, "split_workblocks"):
            return dict(self._plugin_module.split_workblocks(rows, self))
        return _default_split_workblocks(rows, self.spec.evaluation.num_blocks)

    def validate_sources(self, files: dict[str, str]) -> list[str]:
        violations = validate_python_sources(
            files,
            interface=self.spec.interface,
            entrypoint_file=self.spec.entrypoint_file,
            entrypoint_symbol=self.spec.entrypoint_symbol,
        )
        if self._plugin_module is not None and hasattr(self._plugin_module, "validate_sources"):
            extra = self._plugin_module.validate_sources(files, self)
            if extra:
                violations.extend(str(v) for v in extra)
        return violations

    def eval_cmd_template(self, python_executable: str) -> list[str]:
        if self._plugin_module is not None and hasattr(self._plugin_module, "eval_cmd_template"):
            return list(self._plugin_module.eval_cmd_template(python_executable, self))
        if not self.spec.evaluation.runner_module:
            raise ValueError(
                f"TaskPack '{self.spec.task_id}' does not define evaluation.runner_module"
            )
        return [
            python_executable,
            "-m",
            self.spec.evaluation.runner_module,
            "--inputs",
            "inputs.json",
            "--output",
            "output.json",
        ]

    def ncu_cmd_template(self, python_executable: str) -> list[str]:
        if self._plugin_module is not None and hasattr(self._plugin_module, "ncu_cmd_template"):
            return list(self._plugin_module.ncu_cmd_template(python_executable, self))
        return self.eval_cmd_template(python_executable)

    def prompt_requirements_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.spec.task_id,
            "display_name": self.spec.display_name,
            "protocol_name": self.spec.protocol_name,
            "entrypoint_file": self.spec.entrypoint_file,
            "entrypoint_symbol": self.spec.entrypoint_symbol,
            "required_args": list(self.spec.interface.required_args),
            "allowed_paths": list(self.spec.interface.allowed_paths),
            "allowed_top_level_imports": list(self.spec.interface.allowed_top_level_imports),
            "forbidden_calls": list(self.spec.interface.forbidden_calls),
            "correctness": asdict(self.spec.correctness),
            "objective": self.spec.prompt_requirements.objective,
            "researcher_rules": list(self.spec.prompt_requirements.researcher_rules),
            "coder_rules": list(self.spec.prompt_requirements.coder_rules),
        }

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.spec.schema_version,
            "task_id": self.spec.task_id,
            "display_name": self.spec.display_name,
            "protocol_name": self.spec.protocol_name,
            "entrypoint": f"{self.spec.entrypoint_file}::{self.spec.entrypoint_symbol}",
            "num_blocks": self.spec.evaluation.num_blocks,
            "default_timing_baseline": self.spec.evaluation.default_timing_baseline,
            "initial_subroutes": len(self.spec.campaign.initial_subroutes),
            "knowledge_entries": len(self.knowledge_entries),
            "source_dir": str(self.source_dir),
        }


def validate_task_pack(pack_dir: str | Path) -> list[str]:
    """Validate a TaskPack directory against the TaskPack schema."""
    root = Path(pack_dir)
    errors: list[str] = []
    if not root.exists() or not root.is_dir():
        return [f"task pack directory does not exist: {root}"]

    manifest_path = root / "task.json"
    if not manifest_path.exists():
        return [f"missing required task.json in {root}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid JSON in {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return ["task.json must contain a JSON object"]

    for req in ("task_id", "protocol_name", "definition_file", "workloads_file"):
        if not isinstance(manifest.get(req), str) or not manifest[req].strip():
            errors.append(f"task.json missing non-empty string field '{req}'")

    if errors:
        return errors

    def_path = root / manifest["definition_file"]
    if not def_path.exists():
        errors.append(f"missing definition file: {def_path}")
    else:
        try:
            defn = json.loads(def_path.read_text(encoding="utf-8"))
            if not isinstance(defn, dict):
                errors.append("definition file must contain a JSON object")
        except Exception as exc:
            errors.append(f"invalid definition JSON: {exc}")

    wl_path = root / manifest["workloads_file"]
    if not wl_path.exists():
        errors.append(f"missing workloads file: {wl_path}")
    else:
        lines = [l for l in wl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            errors.append(f"workloads file is empty: {wl_path}")

    seed_dir = root / str(manifest.get("seed_dir") or "seed")
    if not seed_dir.exists() and not (def_path.exists() and "reference" in json.loads(def_path.read_text(encoding="utf-8"))):
        errors.append(f"missing seed directory '{seed_dir}' and no definition.reference fallback")

    return errors


def load_task_pack(pack_dir: str | Path) -> TaskPack:
    """Load and validate a TaskPack from a directory."""
    root = Path(pack_dir).resolve()
    errors = validate_task_pack(root)
    if errors:
        raise ValueError(f"Invalid task pack at {root}: {'; '.join(errors)}")

    manifest = json.loads((root / "task.json").read_text(encoding="utf-8"))
    definition = json.loads((root / manifest["definition_file"]).read_text(encoding="utf-8"))

    iface_raw = manifest.get("interface") or {}
    interface = TaskInterfaceSpec(
        required_args=tuple(str(x) for x in iface_raw.get("required_args", ())),
        allowed_paths=tuple(str(x) for x in iface_raw.get("allowed_paths", (manifest.get("entrypoint_file") or "kernel.py",))),
        allowed_top_level_imports=tuple(
            str(x)
            for x in iface_raw.get(
                "allowed_top_level_imports",
                ("triton", "torch", "math", "typing", "functools"),
            )
        ),
        forbidden_calls=tuple(
            str(x)
            for x in iface_raw.get(
                "forbidden_calls",
                ("eval", "exec", "compile", "__import__", "open", "input", "breakpoint"),
            )
        ),
        forbid_relative_imports=bool(iface_raw.get("forbid_relative_imports", False)),
    )

    corr_raw = manifest.get("correctness") or {}
    correctness = TaskCorrectnessSpec(
        rtol=float(corr_raw.get("rtol", 1e-2)),
        atol=float(corr_raw.get("atol", 1e-2)),
        notes=str(corr_raw.get("notes", "")),
    )

    eval_raw = manifest.get("evaluation") or {}
    evaluation = TaskEvaluationSpec(
        num_blocks=int(eval_raw.get("num_blocks", 4)),
        default_timing_baseline=str(eval_raw.get("default_timing_baseline", "reference")),
        supported_timing_baselines=tuple(
            str(x) for x in eval_raw.get("supported_timing_baselines", ("reference",))
        ),
        baseline_artifact_id=str(eval_raw.get("baseline_artifact_id", "baseline")),
        runner_module=eval_raw.get("runner_module"),
        candidate_failure_statuses=tuple(
            str(x) for x in eval_raw.get("candidate_failure_statuses", DEFAULT_CANDIDATE_FAILURES)
        ),
    )

    pr_raw = manifest.get("prompt_requirements") or {}
    prompt_requirements = TaskPromptRequirements(
        objective=str(pr_raw.get("objective") or definition.get("description") or ""),
        researcher_rules=tuple(str(x) for x in pr_raw.get("researcher_rules", ())),
        coder_rules=tuple(str(x) for x in pr_raw.get("coder_rules", ())),
        branch_discovery_prompt=str(
            pr_raw.get("branch_discovery_prompt")
            or TaskPromptRequirements.branch_discovery_prompt
        ),
    )

    camp_raw = manifest.get("campaign") or {}
    subroutes = tuple(
        RouteTemplate(
            direction_id=str(item["direction_id"]),
            hypothesis=str(item["hypothesis"]),
            priority=float(item.get("priority", 1.0)),
        )
        for item in camp_raw.get("initial_subroutes", ())
    )
    campaign = TaskCampaignSpec(
        root_route_id=str(camp_raw.get("root_route_id") or f"{manifest['task_id']}-main"),
        root_hypothesis=str(
            camp_raw.get("root_hypothesis")
            or prompt_requirements.objective
            or f"Optimize {manifest['task_id']}"
        ),
        discovered_prefix=str(camp_raw.get("discovered_prefix") or f"{manifest['task_id']}-discovered"),
        initial_subroutes=subroutes,
    )

    regimes = tuple(
        RegimeRuleSpec(
            regime_id=str(item["regime_id"]),
            description=str(item.get("description", "")),
            conditions=tuple(
                (str(c["field"]), str(c["op"]), float(c["value"]))
                for c in item.get("conditions", ())
                if isinstance(c, dict) and "field" in c and "op" in c and "value" in c
            ),
        )
        for item in manifest.get("regimes", ())
        if isinstance(item, dict) and item.get("regime_id")
    )

    spec = TaskSpec(
        schema_version=str(manifest.get("schema_version") or "1.0"),
        task_id=str(manifest["task_id"]).strip(),
        display_name=str(manifest.get("display_name") or manifest["task_id"]).strip(),
        protocol_name=str(manifest["protocol_name"]).strip(),
        definition_file=str(manifest["definition_file"]),
        workloads_file=str(manifest["workloads_file"]),
        seed_dir=str(manifest.get("seed_dir") or "seed"),
        entrypoint_file=str(manifest.get("entrypoint_file") or "kernel.py"),
        entrypoint_symbol=str(manifest.get("entrypoint_symbol") or "run"),
        aliases=tuple(str(x) for x in manifest.get("aliases", ())),
        artifact_prefix=str(manifest.get("artifact_prefix") or manifest["task_id"].split("-")[0]),
        seed_artifact_id=str(manifest.get("seed_artifact_id") or "art-seed-v0"),
        interface=interface,
        correctness=correctness,
        evaluation=evaluation,
        prompt_requirements=prompt_requirements,
        campaign=campaign,
        regimes=regimes,
    )

    knowledge_entries = load_knowledge_directory(
        root / "knowledge",
        default_gpu_arch="*",
        default_toolchain="portable",
        id_prefix=f"task-{spec.task_id}",
    )
    plugin_mod = _load_optional_plugin_module(root / "plugin.py", spec.task_id)
    return TaskPack(
        spec=spec,
        definition=definition,
        source_dir=root,
        knowledge_entries=knowledge_entries,
        plugin_module=plugin_mod,
    )
