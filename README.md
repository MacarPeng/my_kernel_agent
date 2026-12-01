# KernelLab V1 (`my_kernel_agent`)

面向单卡环境的**可插拔异步 GPU 算子优化系统**。支持通过目录式 `HardwarePack` + `TaskPack` 零代码接入新硬件与新算子任务，并内置异步分块调度、NCU 诊断、Regime Pareto 组合搜索与上下文裁剪归档。

---

## 1. 安装与环境

仅依赖 Python `>=3.9` 标准库（真卡评测时需安装对应 CUDA 环境的 `torch` / `triton`）：

```bash
git clone https://github.com/MacarPeng/my_kernel_agent.git
cd my_kernel_agent
pip install -e . --no-deps
```

安装后可直接用 `kernel-agent-v1` 或 `python3 -m kernel_agent_v1.cli` 运行。

---

## 2. 快速上手

### 2.1 查看与校验内置插件包

```bash
# 列出内置（或自定义 --packs-dir）硬件包与任务包
python3 -m kernel_agent_v1.cli list-packs

# 校验自定义硬件包 / 任务包目录格式
python3 -m kernel_agent_v1.cli validate-pack hardware /path/to/my_hw_pack
python3 -m kernel_agent_v1.cli validate-pack task /path/to/my_task_pack
```

当前内置包：
- **HardwarePack**：`nvidia-l4-sm89`、`nvidia-rtx6000-ada-sm89`（L40S）、`nvidia-a100-sm80`、`nvidia-h100-sm90`
- **TaskPack**：`gdn-prefill`（GDN Prefill 100 workloads）、`atrex-gdn-state`（Atrex-Bench 25 shapes）

### 2.2 无卡模拟与闭环自测

```bash
# 运行完整单元测试
python3 -m unittest discover -s tests -v

# 无卡全链路闭环验证（纯模拟 / 真实子进程）
python3 -m kernel_agent_v1.cli closed-loop --backend sim
python3 -m kernel_agent_v1.cli closed-loop --backend subprocess

# 三路调度基线对比（whole_round vs chunked_fcfs vs chunked_dynamic）
python3 -m kernel_agent_v1.cli compare

# 无卡模拟干跑指定任务与硬件
python3 -m kernel_agent_v1.cli run --backend sim --task atrex-gdn-state --hardware nvidia-l4-sm89
```

### 2.3 真卡运行与自主优化

```bash
# 1) 真卡冒烟（仅跑种子 kernel 验证 CUDA Event 计时与正确性）
python3 -m kernel_agent_v1.cli run \
  --backend real-gpu \
  --task atrex-gdn-state \
  --hardware nvidia-l4-sm89 \
  --run-dir ./runs/smoke1 \
  --smoke-cases 4

# 2) 真卡 + DeepSeek 多路线长实验（启用双研究员 NCU 诊断 + Leader 战略协调）
export DEEPSEEK_API_KEY="sk-..."
python3 -m kernel_agent_v1.cli run \
  --backend real-gpu \
  --task atrex-gdn-state \
  --hardware nvidia-l4-sm89 \
  --run-dir ./runs/l4_campaign \
  --deepseek-live \
  --deepseek-model deepseek-flash \
  --dual-researcher \
  --leader-researcher \
  --max-versions 50
```

> 若运行 `gdn-prefill` 且使用默认 `fla` 测速基线，请先安装冻结版 FLA：`pip install --no-deps git+https://github.com/fla-org/flash-linear-attention.git@9c8e42e762fce087c27b673af4922795d9edb85e`；或传 `--timing-baseline reference` 改用纯参考实现基线。

### 2.4 常用可选参数

- **切换自定义 OpenAI-compatible 接口**：`--llm-base-url https://... --llm-api-key-env MY_API_KEY --deepseek-model <model>`
- **自定义预算与超时**：`--wall-budget-s`、`--gpu-budget-s`、`--abba-retest-timeout-s`、`--final-eval-timeout-s`
- **外部插件目录**：`--packs-dir /path/to/my_packs`（或设置环境变量 `KERNELLAB_PACKS_PATH`，多个目录用 `:` 分隔）
- **审计模型调用**：`--audit-llm`（指定 `--max-versions` 时自动开启，不落盘鉴权头）

### 2.5 核对裁剪前的原始上下文

长实验启用上下文预算裁剪时，所有被裁剪的原始 Prompt 数据会自动按索引归档在 `<run_dir>/context_archive/`。可随时通过 CLI 检索和还原：

```bash
# 按角色 / 版本 / 回执 ID / 是否触发硬裁剪检索索引
python3 -m kernel_agent_v1.cli inspect-context ./runs/l4_campaign --role design --version V5
python3 -m kernel_agent_v1.cli inspect-context ./runs/l4_campaign --receipt receipt-0012 --trimmed-only

# 按 archive_id 还原裁剪前的完整数据（带 SHA-256 校验），或仅查看指定字段
python3 -m kernel_agent_v1.cli inspect-context ./runs/l4_campaign \
  --archive-id ctx-00001-design-V1-atrex-fused-chunk-recurrence \
  --section available_diagnoses
```

---

## 3. 零代码接入新硬件与新任务

系统内置统一通用执行器 `kernel_agent_v1.gpu_runner`，**换一张卡或换一个算子任务时无需改动任何框架代码，也无需重写 GPU Runner**。

### 3.1 新增一个 `HardwarePack`

创建目录 `my_hw/`：
```text
my_hw/
├── hardware.json           # GPU 型号、SM 架构、显存/带宽/L2/SMEM 规格与能力边界
├── diagnostic_rules.json   # 可选：NCU/编译器指标 -> 瓶颈与优化建议的声明式规则
└── knowledge/
    └── 01_boundary.md      # 硬件调优知识（支持 YAML frontmatter + Markdown 正文）
```

系统会自动根据 `hardware.json` 中的 `specs.l2_cache_mb` 计算冷 L2 刷新缓冲大小，并严格隔离跨架构知识条目。

### 3.2 新增一个零代码 `TaskPack`

创建目录 `my_task/`（无需写 `plugin.py`）：
```text
my_task/
├── task.json               # 入口文件/符号（函数 run 或 nn.Module 类 Model）、ABI、容差、分块数、初始路线等
├── definition.json         # 任务描述 + reference 参考实现 + 声明式 inputs 张量/标量规格
├── workloads.jsonl         # 待测 shape 列表（每行含 uuid 与 axes / input_kwargs）
├── seed/kernel.py          # 可选：种子实现（缺省时自动使用 definition.reference）
└── knowledge/*.md          # 可选：算子领域知识
```

仅当任务需要特殊输入构造（如变长 `cu_seqlens`）、外部测速基线（如 FLA）或定制分层分块时，才按需添加轻量 `plugin.py` 钩子（`make_inputs` / `split_workblocks` / `build_timing_baseline` / `check_correctness` / `extra_correctness_check`）。

直接传入目录路径即可开跑：

```bash
python3 -m kernel_agent_v1.cli run \
  --backend real-gpu \
  --hardware ./my_hw \
  --task ./my_task \
  --run-dir ./runs/my_task_run \
  --deepseek-live --max-versions 30
```

---

## 4. 运行产物说明

每次运行会在 `--run-dir` 下输出完整可追溯产物：

| 文件 / 目录 | 说明 |
|---|---|
| `run_config.json` / `run_result.json` | 启动配置、选用的 Pack 元信息与最终指标汇总 |
| `run_routes.json` | 优化路线树状态、停滞/修复计数、动态发现支路与 Leader 记分卡 |
| `events.jsonl` / `controller_state.json` | Controller 仅含消息头的事件日志与原子状态快照 |
| `scheduler_decisions.jsonl` / `lifecycle.jsonl` | 调度打分解释日志与版本/GPU/终评生命周期记录 |
| `evidence/` | 分块评测、ABBA、终评、NCU 报告、诊断结论与模型调用审计 |
| `packages/` | SHA-256 封存的只读不可变候选代码包 |
| `context_archive/` | `index.jsonl` 索引与 `blobs/*.json` 裁剪前原始上下文快照 |
| `pipeline_timeline.html` | 各角色与 GPU 并发重叠时间线可视化 |

---

## 5. 简要设计

- **单卡异步流水线与角色解耦**：`Controller` 作为唯一状态/租约/版本号写入方，仅消费轻量事件头；`Operator` 严格执行单卡独占租约、进程组隔离与 `nvidia-smi` 清理确认，并将 W1..W4 分块结果实时直投研究员，使模型研究/编码、CPU NCU 解析与 GPU 评测并发重叠。
- **可信评测协议**：所有候选经 `Coder` AST/ABI 约束检查并 SHA-256 只读封存后，依次经过分块几何平均评测、条件配对 ABBA 复测，以及搜索结束后的 3 块独立终评（F1..F3），由 `Judge` 统一裁决晋升。
- **三层研究员协作**：
  - **Design Researcher**：基于实测证据与 Wiki 硬件边界提出具体 kernel 改动或失败修复；
  - **Diagnosis Researcher**（`--dual-researcher`）：异步分析分块与 NCU 指标、匹配 `diagnostic_rules.json`，按需申请有界 GPU 诊断；
  - **Leader Researcher**（`--leader-researcher`）：按慢节奏维护分 Regime Pareto 专家档案，协调跨父融合（`cross_parent_synthesis`）、局部聚焦（`focus_regime`）与非贪心多步轨迹（`A -> A+B -> A+B+C`）。
- **兜底上下文管理**：`context_manager.py` 对 `route_context`、诊断结论、报错日志与分支发现列表做预算裁剪并维护跨路线 `RunMemory`；裁剪前原文自动写入 `context_archive/` 并建立索引供随时核对。
