# Colab L4 同机对比实验操作手册：KernelLab vs Alibaba AKA

> **共同赛道**：`atrex-bench` 官方生产算子 `chunk_gated_delta_rule_state`（25 个真实 vLLM/SGLang shape，`class Model(nn.Module)` 统一 ABI）  
> **控制变量**：同一张 Colab NVIDIA L4 · 同一底座模型 `deepseek-flash` · 同一 DSL 约束 `Triton` · 串行独占 GPU · 相同墙钟/预算上限 · 同一份冷 L2 独立 ABBA 终测脚本

---

## Cell 0：检查 GPU、NCU 与 Bubblewrap 权限（5 秒）

```bash
!nvidia-smi
!which ncu && ncu --version || echo "NCU_MISSING"
!apt-get -qq update && apt-get -qq install -y bubblewrap openssh-server > /dev/null
!bwrap --ro-bind / / --dev /dev --proc /proc --unshare-pid --unshare-net true \
  && echo "BWRAP_OK" || echo "BWRAP_BLOCKED (需要启用 ATREX_COLAB_NO_BWRAP=1)"
```

---

## Cell 1：安装三方仓库、本机免密 SSH 与环境变量

> 注意：全部运行目录放 Colab 本地 `/content/runs`，跑完再打包拷贝到 Google Drive，避免 Drive FUSE 掉线或锁文件异常。

```bash
import os
os.environ["DEEPSEEK_API_KEY"] = "sk-你的DeepSeekKey"
```

```bash
%%bash
set -euo pipefail
mkdir -p /content/src /content/runs

# 1. 拉取 my_kernel_agent、atrex-bench、atrex-kernel-agent
cd /content/src
[ -d my_kernel_agent ] || git clone https://github.com/MacarPeng/my_kernel_agent.git
[ -d atrex-bench ] || git clone https://github.com/alibaba/atrex-bench.git
[ -d atrex-kernel-agent ] || git clone https://github.com/alibaba/atrex-kernel-agent.git

pip install -q -e /content/src/my_kernel_agent
pip install -q -e /content/src/atrex-bench

# 2. 若 Cell 0 显示 BWRAP_BLOCKED，对 AKA 打 15 行去 bwrap 补丁（不动任何优化/评测算法）
python3 /content/src/my_kernel_agent/scripts/colab_aka_compare/patch_aka_colab.py /content/src/atrex-kernel-agent

# 3. 构建并安装 AKA wheels（--no-deps 避免 --no-index 找不到 PyPI 依赖 packaging）
cd /content/src/atrex-kernel-agent
pip install -q build packaging
python3 tools/build_distributions.py --output /tmp/aka-wheels atrex-aka-framework atrex-aka-light
pip install -q --force-reinstall --no-deps /tmp/aka-wheels/*.whl
aka optimize --help >/dev/null && echo "AKA_INSTALL_OK"

# 4. 配置 Colab 本机免密 ssh localhost（必须先启动 sshd，再执行 ssh-keyscan）
mkdir -p /var/run/sshd /root/.ssh
chmod 700 /root/.ssh
[ -f /root/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f /root/.ssh/id_ed25519
grep -qxF "$(cat /root/.ssh/id_ed25519.pub)" /root/.ssh/authorized_keys 2>/dev/null || cat /root/.ssh/id_ed25519.pub >> /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
sed -i 's/^#PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config
service ssh start
sleep 1
ssh-keyscan -H localhost >> /root/.ssh/known_hosts 2>/dev/null
ssh -o BatchMode=yes localhost "echo SSH_LOOPBACK_OK"

# 5. 为 AKA 安装 Claude Code CLI（用于对齐同一个 deepseek-flash 底座模型）
which claude >/dev/null || npm install -g @anthropic-ai/claude-code
```

---

## Cell 2：运行对照组 — Alibaba AKA（串行独占 GPU）

> 若 `claude` 提示不能以 `root` 跑跳过权限模式，可先建一个普通用户 `useradd -m akauser` 切过去运行，或改用 `--agent-cli dsh`（配 `ATREX_DSH_SESSION_SETTINGS='{"provider":"deepseek-official","model":"deepseek-flash"}'`）。

```bash
%%bash
set -euo pipefail
export ATREX_COLAB_NO_BWRAP=1
export ATREX_SANDBOX_SSH=localhost
export ATREX_SANDBOX_SSH_GPU=0
export ATREX_BENCH_RUNTIME_ROOT=/content/src/atrex-bench

# 将 Claude Code 路由到与 KernelLab 完全相同的 DeepSeek API & deepseek-flash 模型
export ANTHROPIC_BASE_URL="https://api.deepseek.com/anthropic"
export ANTHROPIC_API_KEY="$DEEPSEEK_API_KEY"
export ANTHROPIC_MODEL="deepseek-flash"

timeout 3600 aka optimize \
  --repo-root /content/src/atrex-kernel-agent \
  --problem /content/src/atrex-bench/data/chunk_gated_delta_rule_state \
  --platform L4 --hardware NVIDIA-L4 \
  --optimization-mode ultra --framework Triton \
  --agent-cli claude --agent-model deepseek-flash \
  --workspace-base /content/runs/aka-gdn-state \
  --max-iters 20 \
  2>&1 | tee /content/runs/aka_console.log
```

---

## Cell 3：运行实验组 — KernelLab (`my_kernel_agent`)（串行独占 GPU，相同预算）

```bash
%%bash
set -euo pipefail
python3 -m kernel_agent_v1.cli run \
  --backend real-gpu \
  --task atrex-gdn-state \
  --hardware nvidia-l4-sm89 \
  --gpu NVIDIA-L4 \
  --run-id kernellab-atrex-gdn-l4 \
  --run-dir /content/runs/kernellab-atrex-gdn-l4 \
  --scheduler chunked_dynamic \
  --wall-budget-s 3600 \
  --gpu-budget-s 3000 \
  --max-versions 60 \
  --deepseek-live \
  --dual-researcher \
  --deepseek-model deepseek-flash \
  --audit-llm \
  2>&1 | tee /content/runs/kernellab_console.log
```

---

## Cell 4：统一冷 L2 独立 ABBA 终测 + 打包备份到 Drive

```bash
%%bash
set -euo pipefail
# 分别填入 AKA 导出最优源码路径与 KernelLab run_result.json 中的 best_artifact 对应 kernel.py
AKA_BEST="/content/runs/aka-gdn-state/<导出或最佳commit的kernel.py>"
KL_BEST="/content/runs/kernellab-atrex-gdn-l4/packages/<best_pkg>/kernel.py"

python3 /content/src/my_kernel_agent/scripts/colab_aka_compare/paired_final_eval.py \
  --candidate-a "$AKA_BEST" --label-a AKA \
  --candidate-b "$KL_BEST"  --label-b KernelLab \
  --out /content/runs/paired_comparison.json

# 打包备份到 Google Drive
zip -rq /content/drive/MyDrive/compare_aka_vs_kernellab_$(date +%Y%m%d-%H%M%S).zip /content/runs
```
