"""Pluggable HardwarePack and TaskPack interfaces and registries."""

from kernel_agent_v1.plugins.hardware import (
    DiagnosticRule,
    HardwarePack,
    load_hardware_pack,
    load_knowledge_directory,
    parse_knowledge_markdown,
    validate_hardware_pack,
)
from kernel_agent_v1.plugins.registry import (
    builtin_packs_root,
    list_hardware_packs,
    list_task_packs,
    resolve_hardware_pack,
    resolve_task_pack,
)
from kernel_agent_v1.plugins.task import (
    DEFAULT_RUNNER_MODULE,
    RouteTemplate,
    TaskCampaignSpec,
    TaskCorrectnessSpec,
    TaskEvaluationSpec,
    TaskInterfaceSpec,
    TaskPack,
    TaskPromptRequirements,
    TaskSpec,
    load_task_pack,
    synthesize_declarative_inputs,
    validate_python_sources,
    validate_task_pack,
)

__all__ = [
    "DEFAULT_RUNNER_MODULE",
    "DiagnosticRule",
    "HardwarePack",
    "RouteTemplate",
    "TaskCampaignSpec",
    "TaskCorrectnessSpec",
    "TaskEvaluationSpec",
    "TaskInterfaceSpec",
    "TaskPack",
    "TaskPromptRequirements",
    "TaskSpec",
    "builtin_packs_root",
    "list_hardware_packs",
    "list_task_packs",
    "load_hardware_pack",
    "load_knowledge_directory",
    "load_task_pack",
    "parse_knowledge_markdown",
    "resolve_hardware_pack",
    "resolve_task_pack",
    "synthesize_declarative_inputs",
    "validate_hardware_pack",
    "validate_python_sources",
    "validate_task_pack",
]
