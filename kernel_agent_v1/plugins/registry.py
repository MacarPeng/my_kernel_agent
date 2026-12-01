"""Discovery and resolution registries for built-in and user-supplied HardwarePack & TaskPack."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from kernel_agent_v1.plugins.hardware import HardwarePack, load_hardware_pack
from kernel_agent_v1.plugins.task import TaskPack, load_task_pack


def builtin_packs_root() -> Path:
    return Path(__file__).resolve().parent.parent / "packs"


def _search_roots(
    packs_root: Path | None = None,
    extra_roots: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Return ordered pack search roots: explicit extras -> KERNELLAB_PACKS_PATH -> primary root."""
    roots: list[Path] = []
    if extra_roots:
        for item in extra_roots:
            p = Path(item).expanduser().resolve()
            if p not in roots:
                roots.append(p)
    env_val = os.environ.get("KERNELLAB_PACKS_PATH", "").strip()
    if env_val:
        for seg in env_val.split(os.pathsep):
            seg = seg.strip()
            if seg:
                p = Path(seg).expanduser().resolve()
                if p not in roots:
                    roots.append(p)
    primary = (packs_root or builtin_packs_root()).resolve()
    if primary not in roots:
        roots.append(primary)
    return roots


def list_hardware_packs(
    packs_root: Path | None = None,
    *,
    extra_roots: Sequence[str | Path] | None = None,
) -> list[HardwarePack]:
    packs: list[HardwarePack] = []
    seen_ids: set[str] = set()
    for root in _search_roots(packs_root, extra_roots):
        base = root / "hardware"
        if not base.exists() or not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and (entry / "hardware.json").exists():
                pack = load_hardware_pack(entry)
                if pack.pack_id not in seen_ids:
                    seen_ids.add(pack.pack_id)
                    packs.append(pack)
    return packs


def list_task_packs(
    packs_root: Path | None = None,
    *,
    extra_roots: Sequence[str | Path] | None = None,
) -> list[TaskPack]:
    packs: list[TaskPack] = []
    seen_ids: set[str] = set()
    for root in _search_roots(packs_root, extra_roots):
        base = root / "tasks"
        if not base.exists() or not base.is_dir():
            continue
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and (entry / "task.json").exists():
                pack = load_task_pack(entry)
                if pack.spec.task_id not in seen_ids:
                    seen_ids.add(pack.spec.task_id)
                    packs.append(pack)
    return packs


def resolve_hardware_pack(
    spec_or_path: str | Path,
    *,
    packs_root: Path | None = None,
    extra_roots: Sequence[str | Path] | None = None,
    fallback_generic: bool = False,
) -> HardwarePack:
    """Resolve a HardwarePack from a local directory path, pack_id, gpu_name, or alias."""
    candidate = Path(spec_or_path)
    if candidate.exists() and candidate.is_dir():
        return load_hardware_pack(candidate)

    needle = str(spec_or_path).strip().lower()
    packs = list_hardware_packs(packs_root, extra_roots=extra_roots)
    for pack in packs:
        if any(alias.lower() == needle for alias in pack.all_aliases()):
            return pack
    # Secondary match stripping device index suffix (e.g. "NVIDIA-L4:0" -> "NVIDIA-L4")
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
    extra_roots: Sequence[str | Path] | None = None,
) -> TaskPack:
    """Resolve a TaskPack from a local directory path, task_id, or alias."""
    candidate = Path(spec_or_path)
    if candidate.exists() and candidate.is_dir():
        return load_task_pack(candidate)

    needle = str(spec_or_path).strip().lower()
    packs = list_task_packs(packs_root, extra_roots=extra_roots)
    for pack in packs:
        if any(alias.lower() == needle for alias in pack.all_aliases()):
            return pack

    available = [p.spec.task_id for p in packs]
    raise KeyError(
        f"Unknown task pack '{spec_or_path}'. Provide a directory path or one of: {available}"
    )
