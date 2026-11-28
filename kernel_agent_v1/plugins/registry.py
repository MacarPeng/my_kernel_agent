"""Discovery and resolution registries for built-in and user-supplied HardwarePack & TaskPack."""

from __future__ import annotations

from pathlib import Path

from kernel_agent_v1.plugins.hardware import HardwarePack, load_hardware_pack
from kernel_agent_v1.plugins.task import TaskPack, load_task_pack


def builtin_packs_root() -> Path:
    return Path(__file__).resolve().parent.parent / "packs"


def list_hardware_packs(packs_root: Path | None = None) -> list[HardwarePack]:
    base = (packs_root or builtin_packs_root()) / "hardware"
    if not base.exists():
        return []
    packs: list[HardwarePack] = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and (entry / "hardware.json").exists():
            packs.append(load_hardware_pack(entry))
    return packs


def list_task_packs(packs_root: Path | None = None) -> list[TaskPack]:
    base = (packs_root or builtin_packs_root()) / "tasks"
    if not base.exists():
        return []
    packs: list[TaskPack] = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir() and (entry / "task.json").exists():
            packs.append(load_task_pack(entry))
    return packs


def resolve_hardware_pack(
    spec_or_path: str | Path,
    *,
    packs_root: Path | None = None,
    fallback_generic: bool = False,
) -> HardwarePack:
    """Resolve a HardwarePack from a local directory path, pack_id, gpu_name, or alias."""
    candidate = Path(spec_or_path)
    if candidate.exists() and candidate.is_dir():
        return load_hardware_pack(candidate)

    needle = str(spec_or_path).strip().lower()
    packs = list_hardware_packs(packs_root)
    for pack in packs:
        if any(alias.lower() == needle for alias in pack.all_aliases()):
            return pack
    # Secondary substring match (e.g. "NVIDIA-L4:0" -> "NVIDIA-L4")
    norm = needle.split(":")[0].strip()
    for pack in packs:
        if any(alias.lower() == norm for alias in pack.all_aliases()):
            return pack

    if fallback_generic:
        return HardwarePack(
            pack_id=f"custom-{norm or 'gpu'}",
            gpu_name=str(spec_or_path),
            sm_arch="unknown",
        )

    available = [p.pack_id for p in packs]
    raise KeyError(
        f"Unknown hardware pack '{spec_or_path}'. Provide a directory path or one of: {available}"
    )


def resolve_task_pack(
    spec_or_path: str | Path,
    *,
    packs_root: Path | None = None,
) -> TaskPack:
    """Resolve a TaskPack from a local directory path, task_id, or alias."""
    candidate = Path(spec_or_path)
    if candidate.exists() and candidate.is_dir():
        return load_task_pack(candidate)

    needle = str(spec_or_path).strip().lower()
    packs = list_task_packs(packs_root)
    for pack in packs:
        if any(alias.lower() == needle for alias in pack.all_aliases()):
            return pack

    available = [p.spec.task_id for p in packs]
    raise KeyError(
        f"Unknown task pack '{spec_or_path}'. Provide a directory path or one of: {available}"
    )
