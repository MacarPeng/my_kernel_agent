#!/usr/bin/env python3
"""Minimal Colab compatibility patch for Alibaba Atrex-Kernel-Agent (AKA).

Only modifies `_ssh_bwrap_command()` in `src/aka/execution/gateway/sandbox.py`
to honor `ATREX_COLAB_NO_BWRAP=1` when Colab containers restrict Linux user/PID
namespaces required by Bubblewrap (`bwrap`).

Preserves ALL AKA agent logic, GPU Wiki, profiling, evaluation, ABBA, and
single-GPU `flock` serialization untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile
import sys


MARKER = "ATREX_COLAB_NO_BWRAP"

TARGET_ANCHOR = """    binds = [_ssh_runtime_bind(value) for value in runtime_binds]
    launcher = os.environ.get('ATREX_SANDBOX_SSH_BWRAP')"""

PATCH_SNIPPET = """    if os.environ.get('ATREX_COLAB_NO_BWRAP') == '1':
        if remote_dir is not None and not re.fullmatch(r"/tmp/atrex-sandbox\\.[A-Za-z0-9._-]+", remote_dir):
            raise ValueError("unsafe SSH workspace path")
        key = hashlib.sha256(gpu_uuid['uuid'].encode()).hexdigest()[:24]
        env_args = [
            "env",
            *(f'{k}={v}' for k, v in gpu_uuid['environment'].items()),
            *command,
        ]
        cd_part = f"ln -sfn {shlex.quote(remote_dir)} /atrex && cd {shlex.quote(remote_dir)} && " if remote_dir else ""
        acquired = f'echo {SSH_GPU_LOCK_ACQUIRED_MARKER} >&2\\n{cd_part}exec "$@"'
        return shlex.join([
            'flock', '--exclusive', '--wait', str(lock_timeout),
            '--conflict-exit-code', str(ENVIRONMENT_TEMPFAIL),
            f'/tmp/aka-ssh-gpu-{key}.lock',
            'bash', '-c', acquired, 'aka-ssh', *env_args,
        ])
    binds = [_ssh_runtime_bind(value) for value in runtime_binds]
    launcher = os.environ.get('ATREX_SANDBOX_SSH_BWRAP')"""


def patch_sandbox(aka_root: Path) -> int:
    sandbox = aka_root / "src" / "aka" / "execution" / "gateway" / "sandbox.py"
    if not sandbox.is_file():
        print(f"[error] sandbox.py not found at {sandbox}", file=sys.stderr)
        return 2

    text = sandbox.read_text(encoding="utf-8")
    if MARKER in text:
        print(f"[ok] Already patched: {sandbox}")
        return 0
    if TARGET_ANCHOR not in text:
        print(
            f"[error] Expected anchor not found in {sandbox}. "
            "AKA revision may have changed `_ssh_bwrap_command`.",
            file=sys.stderr,
        )
        return 2

    backup = sandbox.with_suffix(".py.orig")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")

    updated = text.replace(TARGET_ANCHOR, PATCH_SNIPPET, 1)
    sandbox.write_text(updated, encoding="utf-8")
    py_compile.compile(str(sandbox), doraise=True)
    print(f"[patched] {sandbox} (backup saved to {backup.name})")
    print("Remember to rebuild/reinstall AKA wheels before launching `aka optimize`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch AKA sandbox.py for Colab without bwrap")
    parser.add_argument("aka_repo", type=Path, help="Path to cloned alibaba/atrex-kernel-agent repo")
    args = parser.parse_args(argv)
    return patch_sandbox(args.aka_repo.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
