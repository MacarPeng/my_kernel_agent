"""KernelLab V1 single-GPU asynchronous kernel optimization system."""

from kernel_agent_v1.async_runtime import AsyncKernelLabRunner, AsyncRunnerHooks
from kernel_agent_v1.backends import (
    LocalSubprocessBackend,
    RealSingleGpuBackend,
    SimulatedExecutionBackend,
    parse_ncu_csv,
)
from kernel_agent_v1.campaign import CandidateRequest, RouteCampaign
from kernel_agent_v1.clock import Clock, RealClock, SimClock
from kernel_agent_v1.context_manager import ContextArchive, ContextBudget, RunMemory
from kernel_agent_v1.llm import (
    DeepSeekClient,
    DeepSeekCoderAdapter,
    DeepSeekConfig,
    DeepSeekResearcherAdapter,
    LLMClient,
    LLMNotConfiguredError,
    ScriptedDeepSeekClient,
)
from kernel_agent_v1.plugins import (
    DiagnosticRule,
    HardwarePack,
    RouteTemplate,
    TaskPack,
    list_hardware_packs,
    list_task_packs,
    load_hardware_pack,
    load_task_pack,
    resolve_hardware_pack,
    resolve_task_pack,
    validate_hardware_pack,
    validate_task_pack,
)
from kernel_agent_v1.protocol import (
    BudgetConfig,
    Command,
    Event,
    PackageManifest,
    RuntimeConfig,
    TaskSpec,
)
from kernel_agent_v1.scheduler import DynamicScheduler, SchedulingDecision

__all__ = [
    "AsyncKernelLabRunner",
    "AsyncRunnerHooks",
    "BudgetConfig",
    "CandidateRequest",
    "Clock",
    "Command",
    "ContextArchive",
    "ContextBudget",
    "DeepSeekClient",
    "DeepSeekCoderAdapter",
    "DeepSeekConfig",
    "DeepSeekResearcherAdapter",
    "DiagnosticRule",
    "DynamicScheduler",
    "Event",
    "HardwarePack",
    "LLMClient",
    "LLMNotConfiguredError",
    "LocalSubprocessBackend",
    "PackageManifest",
    "RealClock",
    "RealSingleGpuBackend",
    "RouteCampaign",
    "RouteTemplate",
    "RunMemory",
    "RuntimeConfig",
    "SchedulingDecision",
    "ScriptedDeepSeekClient",
    "SimClock",
    "SimulatedExecutionBackend",
    "TaskPack",
    "TaskSpec",
    "list_hardware_packs",
    "list_task_packs",
    "load_hardware_pack",
    "load_task_pack",
    "parse_ncu_csv",
    "resolve_hardware_pack",
    "resolve_task_pack",
    "validate_hardware_pack",
    "validate_task_pack",
]
