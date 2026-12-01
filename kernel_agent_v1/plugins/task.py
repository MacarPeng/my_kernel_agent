"""Pluggable Task Requirements (TaskPack) schema, generic AST validator, declarative input synthesizer, and loader."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import sys
from types import ModuleType
from typing import Any

from kernel_agent_v1.plugins.hardware import load_knowledge_directory
from kernel_agent_v1.wiki import KnowledgeEntry


DEFAULT_CANDIDATE_FAILURES = ("compile_failed", "candidate_failed", "numerical_failed")
DEFAULT_RUNNER_MODULE = "kernel_agent_v1.gpu_runner"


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
    fp32_rtol: float | None = None
    fp32_atol: float | None = None
    check_dtype: bool = True
    forbid_inplace_args: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class TaskEvaluationSpec:
    num_blocks: int = 4
    default_timing_baseline: str = "reference"
    supported_timing_baselines: tuple[str, ...] = ("reference",)
    baseline_artifact_id: str = "baseline"
    runner_module: str = DEFAULT_RUNNER_MODULE
    candidate_failure_statuses: tuple[str, ...] = DEFAULT_CANDIDATE_FAILURES
    flush_l2_cache: bool = False
    warmup_iters: int = 1
    bench_iters: int = 3
    abba_warmup_iters: int = 1
    abba_iters: int = 3
    final_warmup_iters: int = 3
    final_iters: int = 10
    ncu_enabled: bool = True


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
                is_relative = (node.level or 0) > 0
                if interface.forbid_relative_imports and is_relative:
                    violations.append(f"relative import forbidden in {rel_path}")
                    continue
                mod = node.module or ""
                if is_relative and not mod:
                    # `from . import helper` when relative imports are permitted
                    for alias in node.names:
                        if allowed_imports and alias.name not in (allowed_imports | local_modules):
                            violations.append(
                                f"disallowed relative import '.{alias.name}' in {rel_path}"
                            )
                    continue
                top = mod.split(".")[0]
                if allowed_imports and top not in (allowed_imports | local_modules):
                    violations.append(
                        f"disallowed import '{mod}' in {rel_path} "
                        f"(allowed: {sorted(allowed_imports)})"
                    )
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                    violations.append(
                        f"forbidden host/code call '{node.func.id}' in {rel_path}"
                    )
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in forbidden_calls
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("builtins", "__builtins__")
                ):
                    violations.append(
                        f"forbidden host/code call '{node.func.value.id}.{node.func.attr}' in {rel_path}"
                    )
            if isinstance(node, ast.Name) and node.id == "__builtins__":
                violations.append(f"forbidden '__builtins__' access in {rel_path}")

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
                arg_names = (
                    raw_args[1:]
                    if (is_method and raw_args and raw_args[0] == "self")
                    else raw_args
                )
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
    digest = hashlib.sha1(str(plugin_path.resolve()).encode("utf-8")).hexdigest()[:8]
    safe_id = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in task_id)
    mod_name = f"kernel_agent_v1_task_plugin_{safe_id}_{digest}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(plugin_path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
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


def _resolve_torch_dtype(dtype_name: str, torch_mod: Any) -> Any:
    mapping = {
        "float32": "float32",
        "fp32": "float32",
        "float": "float32",
        "float16": "float16",
        "fp16": "float16",
        "half": "float16",
        "bfloat16": "bfloat16",
        "bf16": "bfloat16",
        "float64": "float64",
        "fp64": "float64",
        "int64": "int64",
        "long": "int64",
        "int32": "int32",
        "int": "int32",
        "int16": "int16",
        "int8": "int8",
        "uint8": "uint8",
        "bool": "bool",
    }
    attr = mapping.get(dtype_name.strip().lower(), dtype_name.strip())
    if not hasattr(torch_mod, attr):
        raise ValueError(f"Unsupported torch dtype '{dtype_name}' in declarative input spec")
    return getattr(torch_mod, attr)


def _resolve_dim(dim: Any, env: dict[str, int]) -> int:
    if isinstance(dim, int):
        return dim
    if isinstance(dim, str):
        key = dim.strip()
        if key in env:
            return int(env[key])
        if key.isdigit():
            return int(key)
    raise ValueError(f"Cannot resolve shape dimension {dim!r} with axes {sorted(env)}")


def synthesize_declarative_inputs(
    row: dict[str, Any],
    definition: dict[str, Any],
    interface: TaskInterfaceSpec,
    torch_mod: Any,
    device: str,
) -> dict[str, Any]:
    """Zero-code deterministic input synthesizer driven by definition.json + workloads.jsonl.

    Supports:
    1) Optional trusted Python `make_inputs(row, torch, device)` string in `definition.json`.
    2) Declarative tensor/scalar specs in `definition["inputs"]` and/or `row["inputs"]`:
       {
         "x": {"shape": ["length"], "dtype": "float32", "init": "randn", "scale": 0.1},
         "alpha": {"type": "scalar", "value": 0.5}  # or raw literal 0.5 in row["inputs"]
       }
    """
    if isinstance(definition.get("make_inputs"), str) and definition["make_inputs"].strip():
        ns: dict[str, Any] = {}
        exec(definition["make_inputs"], ns)
        fn = ns.get("make_inputs")
        if callable(fn):
            return fn(row, torch_mod, device)

    # Collect dimension bindings from definition.axes -> row.axes -> row.input_kwargs
    dim_env: dict[str, int] = {}
    for name, val in (definition.get("axes") or {}).items():
        if isinstance(val, dict) and "value" in val and isinstance(val["value"], (int, float)):
            dim_env[str(name)] = int(val["value"])
        elif isinstance(val, (int, float)):
            dim_env[str(name)] = int(val)
    for src in (row.get("axes") or {}, row.get("input_kwargs") or {}):
        if isinstance(src, dict):
            for name, val in src.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    dim_env[str(name)] = int(val)

    def_inputs = definition.get("inputs") or {}
    row_inputs = row.get("inputs") or {}
    row_kwargs = row.get("input_kwargs") or {}

    arg_names = list(interface.required_args)
    if not arg_names:
        arg_names = list(dict.fromkeys([*def_inputs.keys(), *row_inputs.keys()]))
    if not arg_names:
        raise ValueError(
            "TaskPack has no plugin.py::make_inputs and no declarative inputs/required_args spec"
        )

    uid_str = str(row.get("uuid") or row.get("shape_id") or "0")
    seed = int(hashlib.sha256(uid_str.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    gen = torch_mod.Generator(device="cpu")
    gen.manual_seed(seed)

    out: dict[str, Any] = {}
    for arg in arg_names:
        base_spec = def_inputs.get(arg)
        row_override = row_inputs[arg] if arg in row_inputs else (
            row_kwargs[arg] if arg in row_kwargs else "__MISSING__"
        )
        if row_override is None:
            out[arg] = None
            continue
        if isinstance(base_spec, dict) and isinstance(row_override, dict):
            spec: Any = {**base_spec, **row_override}
        elif row_override != "__MISSING__":
            spec = row_override
        elif base_spec is not None:
            spec = base_spec
        else:
            raise ValueError(f"Missing declarative input spec for argument '{arg}' on workload '{uid_str}'")

        if not isinstance(spec, dict):
            out[arg] = spec
            continue

        if spec.get("type") == "scalar" or ("shape" not in spec and "value" in spec):
            out[arg] = spec.get("value")
            continue

        shape = tuple(_resolve_dim(d, dim_env) for d in spec["shape"])
        dtype_name = str(spec.get("dtype", "float32"))
        dtype = _resolve_torch_dtype(dtype_name, torch_mod)
        init = str(spec.get("init", "randn")).strip().lower()
        scale = float(spec.get("scale", 1.0))
        offset = float(spec.get("offset", 0.0))

        if init == "randn":
            t = torch_mod.randn(shape, generator=gen, dtype=torch_mod.float32) * scale + offset
            t = t.to(device=device, dtype=dtype)
        elif init == "rand":
            t = torch_mod.rand(shape, generator=gen, dtype=torch_mod.float32) * scale + offset
            t = t.to(device=device, dtype=dtype)
        elif init == "uniform":
            lo = float(spec.get("low", -1.0))
            hi = float(spec.get("high", 1.0))
            t = (torch_mod.rand(shape, generator=gen, dtype=torch_mod.float32) * (hi - lo) + lo)
            t = t.to(device=device, dtype=dtype)
        elif init == "zeros":
            t = torch_mod.zeros(shape, dtype=dtype, device=device)
        elif init == "ones":
            t = torch_mod.ones(shape, dtype=dtype, device=device) * scale + offset
        elif init == "const":
            t = torch_mod.full(shape, spec.get("value", 0), dtype=dtype, device=device)
        elif init == "arange":
            total = 1
            for d in shape:
                total *= d
            t = torch_mod.arange(total, dtype=dtype, device=device).reshape(shape)
            if "mod" in spec:
                t = t % _resolve_dim(spec["mod"], dim_env)
        elif init == "randint":
            lo = int(spec.get("low", 0))
            hi = _resolve_dim(spec.get("high", 10), dim_env)
            t = torch_mod.randint(lo, max(lo + 1, hi), shape, generator=gen, dtype=dtype).to(device=device)
        else:
            raise ValueError(f"Unsupported declarative tensor init '{init}' for argument '{arg}'")
        out[arg] = t
    return out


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

    def make_inputs(self, row: dict[str, Any], torch_mod: Any, device: str) -> Any:
        """Synthesize deterministic inputs via optional plugin hook or declarative spec."""
        if self._plugin_module is not None and hasattr(self._plugin_module, "make_inputs"):
            return self._plugin_module.make_inputs(row, torch_mod, device, self)
        return synthesize_declarative_inputs(
            row, self.definition, self.spec.interface, torch_mod, device
        )

    def build_timing_baseline(
        self, mode: str, ref_callable: Any, torch_mod: Any, cuda_available: bool
    ) -> tuple[Any, str]:
        """Resolve timing baseline callable (defaults to 'reference'; plugins may add e.g. 'fla')."""
        if self._plugin_module is not None and hasattr(
            self._plugin_module, "build_timing_baseline"
        ):
            return self._plugin_module.build_timing_baseline(
                mode, ref_callable, torch_mod, cuda_available, self
            )
        if mode == "reference" or not cuda_available:
            return ref_callable, "reference"
        raise ValueError(
            f"Unsupported timing baseline '{mode}' for task '{self.spec.task_id}' "
            f"(no build_timing_baseline hook in plugin.py)"
        )

    def check_correctness(
        self, cand_out: Any, ref_out: Any, torch_mod: Any
    ) -> tuple[bool, str] | None:
        """Optional custom correctness override; returns None to use generic runner checker."""
        if self._plugin_module is not None and hasattr(self._plugin_module, "check_correctness"):
            res = self._plugin_module.check_correctness(cand_out, ref_out, torch_mod, self)
            if isinstance(res, tuple):
                return bool(res[0]), str(res[1])
            return bool(res), "ok" if res else "custom correctness check failed"
        return None

    def extra_correctness_check(
        self, cand_callable: Any, ref_callable: Any, torch_mod: Any, device: str
    ) -> tuple[bool, str]:
        """Optional pre-timing sanity/regression test (e.g. GDN 1-token decay regression)."""
        if self._plugin_module is not None and hasattr(
            self._plugin_module, "extra_correctness_check"
        ):
            res = self._plugin_module.extra_correctness_check(
                cand_callable, ref_callable, torch_mod, device, self
            )
            if isinstance(res, tuple):
                return bool(res[0]), str(res[1])
            return bool(res), "ok" if res else "extra correctness check failed"
        return True, "ok"

    def eval_cmd_template(self, python_executable: str) -> list[str]:
        if self._plugin_module is not None and hasattr(self._plugin_module, "eval_cmd_template"):
            return list(self._plugin_module.eval_cmd_template(python_executable, self))
        runner_mod = self.spec.evaluation.runner_module or DEFAULT_RUNNER_MODULE
        return [
            python_executable,
            "-m",
            runner_mod,
            "--inputs",
            "inputs.json",
            "--output",
            "output.json",
        ]

    def ncu_cmd_template(self, python_executable: str) -> list[str]:
        if self._plugin_module is not None and hasattr(self._plugin_module, "ncu_cmd_template"):
            return list(self._plugin_module.ncu_cmd_template(python_executable, self))
        return self.eval_cmd_template(python_executable)

    def ncu_parse_cmd_template(self, python_executable: str) -> list[str]:
        if self._plugin_module is not None and hasattr(
            self._plugin_module, "ncu_parse_cmd_template"
        ):
            return list(self._plugin_module.ncu_parse_cmd_template(python_executable, self))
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
            "runner_module": self.spec.evaluation.runner_module,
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

    defn: dict[str, Any] | None = None
    def_path = root / manifest["definition_file"]
    if not def_path.exists():
        errors.append(f"missing definition file: {def_path}")
    else:
        try:
            loaded = json.loads(def_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                errors.append("definition file must contain a JSON object")
            else:
                defn = loaded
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
    has_ref = isinstance(defn, dict) and isinstance(defn.get("reference"), str)
    if not seed_dir.exists() and not has_ref:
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
        allowed_paths=tuple(
            str(x)
            for x in iface_raw.get("allowed_paths", (manifest.get("entrypoint_file") or "kernel.py",))
        ),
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
        fp32_rtol=(
            float(corr_raw["fp32_rtol"]) if corr_raw.get("fp32_rtol") is not None else None
        ),
        fp32_atol=(
            float(corr_raw["fp32_atol"]) if corr_raw.get("fp32_atol") is not None else None
        ),
        check_dtype=bool(corr_raw.get("check_dtype", True)),
        forbid_inplace_args=tuple(str(x) for x in corr_raw.get("forbid_inplace_args", ())),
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
        runner_module=str(eval_raw.get("runner_module") or DEFAULT_RUNNER_MODULE),
        candidate_failure_statuses=tuple(
            str(x) for x in eval_raw.get("candidate_failure_statuses", DEFAULT_CANDIDATE_FAILURES)
        ),
        flush_l2_cache=bool(eval_raw.get("flush_l2_cache", False)),
        warmup_iters=int(eval_raw.get("warmup_iters", 1)),
        bench_iters=int(eval_raw.get("bench_iters", 3)),
        abba_warmup_iters=int(eval_raw.get("abba_warmup_iters", 1)),
        abba_iters=int(eval_raw.get("abba_iters", 3)),
        final_warmup_iters=int(eval_raw.get("final_warmup_iters", 3)),
        final_iters=int(eval_raw.get("final_iters", 10)),
        ncu_enabled=bool(eval_raw.get("ncu_enabled", True)),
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
