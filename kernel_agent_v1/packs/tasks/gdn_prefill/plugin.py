"""Optional task-specific hooks for the built-in GDN Prefill TaskPack."""

from __future__ import annotations

from typing import Any

from kernel_agent_v1.gdn_task import stratified_split_workblocks


def split_workblocks(rows: list[dict[str, Any]], _task_pack: Any) -> dict[str, tuple[str, ...]]:
    """Use the official deterministic stratified 4x25 GDN workblock partition."""
    return stratified_split_workblocks(rows)
