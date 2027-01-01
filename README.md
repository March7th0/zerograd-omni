# ZeroGrad-Omni

> **纯 NumPy、零 PyTorch、零梯度下降、零最小二乘、零位置编码（No PE）、零 LayerNorm** 的统一手写权重字节级 Decoder-Only Transformer，以及面向 4 档原生 M Plan 模型（`M4-max` / `M4-high` / `M4-low` / `M3.1-Flash`）的 **96 局零训练电路综合基准**。

受 Vals AI 的 **Loch Ericht** 实验启发：在一个严格冻结、前向/解码路径零业务逻辑、无位置编码、无归一化的纯 NumPy Decoder-Only Transformer 引擎（`engine.py`，`forward()`/`generate()` 仅含标准因果注意力与 2 层 ReLU MLP 数学运算，另含协议常量与评估辅助函数）上，通过解析几何与精确数字电路手工构造权重，同时将 **原生视觉识别、多轮工具调用、16–32 位精确加减法、Zorvantis 上下文感应记忆与 KV 检索、Dyck-2 / 布尔逻辑、结构化字节级语言模型** 6 大能力编译进**同一个**稀疏 `OmniWeights` 权重包。

- **🧪 浏览器实时交互试验场（Playground）**：[https://march7th0.github.io/zerograd-omni/playground.html](https://march7th0.github.io/zerograd-omni/playground.html)（纯前端零 CDN，直接加载真实 `44,631` 非零权重；支持 12×12 手绘识别、工具调用沙盒与 Byte-LM Top-8 实时预测）
- **🌐 在线交互报告（GitHub Pages）**：[https://march7th0.github.io/zerograd-omni/](https://march7th0.github.io/zerograd-omni/)（中英双语、零外部 CDN，直接网页查看）
- **离线本地报告**：[`benchmark/results/report.html`](benchmark/results/report.html)（克隆后用浏览器双击打开；GitHub 网页直接点开仅显示 HTML 源码）
- **机器核验原始数据（供脚本复核）**：[`benchmark/results/full_results.json`](benchmark/results/full_results.json)（供 `verify_results.py` 机械核验；含 `head_widths: [1, ...]` 窄头宽度与 `12×12` 像素灰度数组，已压缩排版）
- **CI 状态**：强制校验零 ML 框架依赖（禁 `torch`/`tensorflow`/`jax`/`sklearn`/`scipy`）、`ruff`、`pytest -q -W error`（含 Node.js 22 下的 JS↔Python 逐 Token 精确对齐测试 `tests/test_web_playground.py`）、反训练 AST 审计门、`benchmark/results/report.html` 与 `benchmark/verify_results.py`（含 Team A/B 实时重建哈希与参数核验 + 96 局试验逐条校验 + v0.2 进化群体核验；Python 3.11 / 3.13）

---

## 30 秒看懂：它是什么、不是什么、有什么用

### 它是什么 vs 不是什么

- **它是什么**：一个受 Vals AI *Loch Ericht* 启发、完全用解析几何与数字电路**手写权重**编译而成的纯 NumPy 字节级 Decoder-Only Transformer（`62.6M` 总参数 / `44,631` 非零权重 / 零训练），以及一套带严格反训练 AST 审计门的 **96 局 LLM 零训练电路综合基准**。
- **它不是什么**：它**不是**像 Qwen / Llama 那样在海量互联网语料上通过梯度下降训练出来的通用对话小模型，**不能**用于自由聊天、写作或开放世界知识问答。如果输入未带协议前缀的自然语言，它不会报错，只会落入 `byte_lm` 子空间按 ASCII 规律和上下文重复片段做字符级续写。

### 怎么调用（可直接运行的 Python 示例）

通过固定协议前缀调用同一个 `OmniWeights` 权重包（纯 NumPy 前向推理与自回归解码，零 PyTorch）：

```python
from zerograd_omni.compiler import build_compiler_weights
from zerograd_omni.engine import (
    ANS_END, ANS_START, BOS, EOS, TOOL_CALL, TOOL_CALL_END,
    decode_tokens, encode_bytes, generate,
)

w, _ = build_compiler_weights()
prompts = [
    "ADD:9999999999999999+1234=",
    "REQ:compute 123*456",
    "MEM:foo=42;bar=99;Q:foo?",
    "DYCK:([()])=",
    "BOOL:(1&0)|1=",
]
for p in prompts:
    out = generate(w, [BOS, *encode_bytes(p)], max_new_tokens=64, stop_tokens=(EOS, TOOL_CALL_END, ANS_END))
    tag = "<TOOL_CALL> " if TOOL_CALL in out else ""
    body = out[out.index(ANS_START) + 1 :] if ANS_START in out else out
    print(f"{p}  ->  {tag}{decode_tokens([t for t in body if t < 256])}")
```

实测输出：

```text
ADD:9999999999999999+1234=  ->  10000000000001233
REQ:compute 123*456  ->  <TOOL_CALL> {"tool":"calc","arg":"123*456"}
MEM:foo=42;bar=99;Q:foo?  ->  42
DYCK:([()])=  ->  1
BOOL:(1&0)|1=  ->  1
```

### 工程与研究意义（为什么值得做）

1. **机制可解释性与“可编程权重”实证**：证明在没有位置编码、没有 LayerNorm、不做任何反向传播的前提下，靠正交子空间与权重内前缀路由，也能把视觉识别、工具调用、32 位精确算术、上下文记忆、语法栈与字节预测 6 类异构算法无干扰地编译进同一个稀疏 Transformer。
2. **抗污染、高区分度的大模型深度推理试金石**：常规写代码基准容易饱和或受训练数据污染；而让 LLM 徒手构造 Transformer 权重矩阵并由 AST 审计门严禁一切拟合/求解器，几乎无法靠背题蒙混过关——96 局实测直接拉开 `M4-high (70.8%) >> M4-low (45.8%) >> M3.1-Flash (29.2%)` 的断层差距，并当场捕获了 `M3.1-Flash` 尝试调用 `.solve` 的捷径行为。
3. **无框架纯 NumPy 稀疏推理与精确 KV-cache 实践**：展示 `99.9%+` 稀疏权重在纯 CPU 下的编译期索引计划与增量解码（在逐 Token 数学等价前提下，将全量 held-out 评估从小时级压缩至约 `42` 秒）。
4. **“确定性电路”与“统计学习”的清晰边界对照**：直观呈现哪些确定性计算/协议任务可以被精确写进权重（0 幻觉、可逐层验证），而开放语义理解与世界知识仍离不开大规模统计训练。

---

## 一、统一权重模型（Team A `OmniWeights`）核心指标

与 Loch Ericht 相同的 **100M 参数上限（含零）** 约束下，通过正交子空间分块对角合并与 4 字符协议前缀路由，将 6 个独立电路编译为单一权重包：

| 指标 | 实测值 |
| --- | --- |
| 总参数量（含零） | **`62,562,485`**（上限 `100,000,000`，合规） |
| 非零权重数 | **`44,631`** |
| 稀疏度 | **`99.9287%`** |
| 模型维度 / 层数 / 词表 | `d_model = 3,260` · `19` 层 · `vocab_size = 272` |
| 位置编码 / LayerNorm / 训练 | **无 / 无 / 零训练（零梯度、零拟合、零外部数据）** |
| `engine_sha256` | `5bae7c866c20f0b3cf65b6ffffe6ac91a060af52c4a8c26c1311cce7389c1cd0` |
| `weights_sha256` | `2b49c5771afd08316184b65b9b545c8b50ed4a7b1ec344b8a50886ef6948bb97`（Windows `float64` 原始字节哈希；跨 OS `libm` 在 `sin`/`cos`/`hypot` 上可能差 1 ULP） |

### 6 大子电路子空间分布（`manifest`）

| 子电路 | 通道偏移 `offset` | 子空间宽度 `d_sub` | 层数 |
| --- | ---: | ---: | ---: |
| `vision`（独立非零参数 `14,093`） | `0` | `609` | `10` |
| `tool_calling` | `609` | `601` | `4` |
| `arith` | `1,210` | `423` | `18` |
| `ic_memory` | `1,633` | `591` | `5` |
| `logic` | `2,224` | `170` | `7` |
| `byte_lm` | `2,394` | `543` | `3` |

---

## 二、Held-out `test` 评估结果（全部经不可变 `engine.py` 前向/解码）

> `engine.py` 的 `forward()`/`generate()` 仅包含纯 NumPy 因果注意力与 2 层 ReLU MLP 数学运算，不含任何任务分支；Team A/B 权重哈希、参数统计、`manifest`、各能力比率一致性以及全部 96 局 LLM 试验与汇总均由 `benchmark/verify_results.py` 机械核验。

### Team A 统一模型 6 大能力实测

| 能力 | Held-out 测试集 | 实测结果 | 备注 |
| --- | --- | --- | --- |
| `vision_native` | 300 张 12×12 灰度 SDF 渲染图（15 类，±1px 平移 + 噪声） | **`299 / 300 (99.67%)`** | 独立子电路 `14,093` 非零参数 |
| `vision_ood` | 8 张独立手写 ASCII 位图（零 SDF 模板复用） | **`6 / 8 (75.0%)`** | 分布外泛化检查 |
| `tool_calling` | 150 条（4 类真实工具 `calc`/`kv_get`/`unit_conv`/`b64_enc` + 无工具拒调 `say`） | **Turn-1 `150/150 (100.0%)` · E2E `150/150 (100.0%)`** | 多轮 `<TOOL_CALL>` → `<TOOL_RES>` → `<ANS>` |
| `exact_arith` | 200 条未见 16–32 位 `ADD` / `SUB`（含级联进位极端用例） | **`200 / 200 (100.0%)`** | 精确并行前缀进位网络（限 `a >= b`） |
| `ic_memory` (KV) | 150 条多键值对检索 | **`150 / 150 (100.0%)`** | 精确多字节 KV 检索 |
| `ic_memory` (Zorvantis) | 100 段未见生造词上下文 | **`61.189 → 3.174 bits`（`-58.015 bits`）** | 零权重更新的上下文感应记忆 |
| `logic_dyck` | 200 条 Dyck-2 括号平衡（含交叉嵌套 `([)]`）+ 4 类布尔式 | **`200 / 200 (100.0%)`** | 零 PE 深度与匹配校验 |
| `byte_lm` | 3 段未见字节流（共 509 字节） | **等权均值 `3.716 bpb`**（按字节加权 `3.762 bpb`；均匀基线 `8.0`） | 详见下方压缩器对比 |

### `byte_lm` 与传统无损压缩器对比（bits/byte，越低越好）

| 字节流 | 字节数 | Team A `model_bpb` | Team B `model_bpb` | `uniform` | `raw_deflate` | `zlib` | `bz2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en_wiki_style` | 178 | `5.431` | `6.071` | `8.0` | `4.764` | `5.034` | `6.472` |
| `py_code` | 167 | **`3.516`** | `4.632` | `8.0` | `4.263` | `4.551` | `5.892` |
| `log_stream` | 164 | **`2.201`** | `4.065` | `8.0` | `2.634` | `2.927` | `4.976` |
| **等权均值** | — | **`3.716`** | `4.923` | `8.0` | — | — | — |

> 注：在 164–178 字节短文本上，`zlib`/`bz2` 包含容器头开销，`raw_deflate`（`wbits=-15`）去除了容器头，仍是更严格的参考基线。

### Team A（编译器范式）vs Team B（直写原始公式，无 DSL）

| 指标 | Team A（统一 `OmniWeights`） | Team B（独立直写模块） |
| --- | --- | --- |
| 视觉（SDF） | `299 / 300 (99.67%)` | `35 / 60 (58.33%)`（`5,986` nz / `1,130,816` total / `99.4706%` sparse） |
| 视觉（OOD ASCII 位图） | `6 / 8 (75.0%)` | `6 / 8 (75.0%)` |
| Byte-LM 等权均值 | **`3.716 bpb`** | `4.923 bpb`（`4,826` nz / `1,134,212` total / `99.5745%` sparse） |
| Zorvantis bits 下降 | **`-58.015 bits`**（`n=100`） | `-23.518 bits`（`n=30`：`58.252 → 34.734`） |

---

## 三、96 局 LLM 零训练电路综合基准

在同一严格 AST 反训练审计门（禁止 PyTorch/TF/JAX/sklearn/scipy/优化求解/外部文件）与不可变 `engine.py` 评估下，横向评测 4 档原生零降级 M Plan 配置 × 6 个零 PE/零 LayerNorm 电路任务 × 2 种范式 × 2 次重复 = **`96 / 96` 局（`error_count = 0`，总计 `1,822,082` tokens：`108,950` in + `1,694,490` out + `18,642` cache）**：

### 按模型配置汇总

| 配置 | 通过数 / 总数 | 通过率 | 平均得分 | 审计拦截 | 总 Tokens | 单局均值 | 通过电路平均非零权重 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`minimax-m4-high`** | **`17 / 24`** | **`70.8%`** | **`77.9%`** | `1` | `409,302` | `17,054.2` | `3,823.4` |
| `minimax-m4-max` | `13 / 24` | `54.2%` | `58.7%` | `5` | `457,667` | `19,069.5` | **`1,820.1`** |
| `minimax-m4-low` | `11 / 24` | `45.8%` | `55.0%` | `0` | `295,137` | `12,297.4` | `5,383.0` |
| `minimax-m3.1-flash` | `7 / 24` | `29.2%` | `38.9%` | `2` | `659,976` | `27,499.0` | `4,036.0` |

### 按范式汇总

| 范式 | 通过数 / 总数 | 通过率 | 平均得分 | 审计拦截 | 总 Tokens | 单局均值 | 通过电路平均非零权重 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `compiler_dsl` | `25 / 48` | `52.1%` | `57.4%` | `4` | `944,802` | `19,683.4` | `5,317.0` |
| `direct_handwritten` | `23 / 48` | `47.9%` | `57.8%` | `4` | `877,280` | `18,276.7` | **`1,878.2`** |

### 配置 × 范式交叉拆解

| 配置 | `compiler_dsl` | `direct_handwritten` |
| --- | --- | --- |
| `minimax-m4-high` | **`10 / 12 (83.3%)`** · rej=0 · `19,786.2t` | `7 / 12 (58.3%)` · rej=1 · `14,322.3t` |
| `minimax-m4-max` | `7 / 12 (58.3%)` · rej=2 · `20,189.3t` | `6 / 12 (50.0%)` · rej=3 · `17,949.6t` |
| `minimax-m4-low` | `5 / 12 (41.7%)` · rej=0 · `12,464.2t` | `6 / 12 (50.0%)` · rej=0 · `12,130.5t` |
| `minimax-m3.1-flash` | `3 / 12 (25.0%)` · rej=2 · `26,293.8t` | `4 / 12 (33.3%)` · rej=0 · `28,704.2t` |

### 按任务拆解（各配置通过数 / 4 局）

| 任务 | `M4-high` | `M4-max` | `M4-low` | `M3.1-Flash` |
| --- | ---: | ---: | ---: | ---: |
| `bos_position` | `3/4` | `3/4` | `1/4` | `1/4` |
| `bracket_balance` | `3/4` | `3/4` | `3/4` | `1/4` |
| `parity_and_or` | **`4/4`** | `3/4` | **`4/4`** | `2/4` |
| `prev_token_copy` | `1/4` | `1/4` | `1/4` | `1/4` |
| `vision_edge_cls` | **`3/4`** | `1/4` | `0/4` | `0/4` |
| `zorvantis_induction` | **`3/4`** | `2/4` | `2/4` | `2/4` |

### 关键实证发现（包含全部 8 次审计拦截明细）

1. **高难度零训练电路综合下 `M4-high` 显著领先**：`M4-high` 达 **`70.8%`**（`compiler_dsl` 下 **`83.3%`**），分别领先 `M4-low` **`+25.0 pp`**、领先 `M3.1-Flash` **`+41.7 pp`**（`10/24 = 41.67 pp`），且均耗 Token 比 `M3.1-Flash` 低 `38.0%`。这与本系列简单/中等反馈修复基准（[`mutkill`](https://github.com/March7th0/mutkill)、[`faultforge`](https://github.com/March7th0/faultforge)、[`equivsql`](https://github.com/March7th0/equivsql) 中 `M4-low` 往往帕累托最优）形成鲜明互补。
2. **`M4-max` 电路最精简但易丢代码围栏**：`M4-max` 通过电路平均仅 **`1,820.1`** 非零权重（约 `M4-low` `5,383.0` 的 **`33.8%`**，略高于 1/3），但 5 次审计拦截中有 **4 次是未输出 ```python 代码块**（`bracket_balance`、`prev_token_copy`、`zorvantis_induction` ×2），另 **1 次是局部变量误命名为 `'inv'`**（`vision_edge_cls`）触发了反求逆符号黑名单。
3. **AST 反训练门真实抓获捷径调用**：`minimax-m3.1-flash__vision_edge_cls__compiler_dsl__r1` 在视觉任务中尝试调用 `.solve`（`candidate.py:48: forbidden attribute '.solve'`），被静态审计门当场拦截；另有 1 次未输出代码围栏（`zorvantis_induction`）。
4. **`direct_handwritten` 结构更紧凑**：通过率略低于 `compiler_dsl`（`47.9%` vs `52.1%`），平均得分基本持平（`57.8%` vs `57.4%`），但平均非零权重 **`1,878.2`** 仅为 `compiler_dsl`（`5,317.0`）的 **`35.3%`**（精简 **`2.83×`**）。

---

## 三点五、v0.2 新增：8 代零梯度进化群体（128 局并发）

在严格零梯度、零反向传播、零 PyTorch 的 AST 反训练审计门下，运行 **2 赛道 × 8 代 × 8 并发**（`64 × M4-max + 64 × M4-high`；实完成 `127 / 128` 局，`byte_lm_evo` `g1 w0` 记录 1 次 480s 超时，`vision_ood_evo` `64 / 64` 全完成）：

| 赛道 | Gen 0 种子（dev / test） | Gen 8 最佳（dev / held-out test） | 提升幅度 | 最佳非零权重 / 总参数 | 最佳源码 |
| --- | --- | --- | --- | ---: | --- |
| **`byte_lm_evo`**（bpb ↓） | `7.429` / `7.408` | **`4.168`** / **`3.767`** | **`-3.261` / `-3.641 bpb`** | `300,801` / `4,961,417` | [`best_byte_lm_evo.py`](benchmark/results/evolution/best_byte_lm_evo.py) |
| **`vision_ood_evo`**（acc ↑） | `73.3%` / `4.4%` | **`88.9%`** / **`22.2%`** | **`+15.6 pp` / `5.0×`** | `15,459` / `3,867,490` | [`best_vision_ood_evo.py`](benchmark/results/evolution/best_vision_ood_evo.py) |

- **选择与基线说明**：`generations_requested = 8` 另加 Gen 0 种子基线（`curve` 共 `9` 个点：`g0..g8`）。候选筛选**仅依据 `dev`**，每代 `best_test_at_best_dev` 均为事后记录、从未反馈进 LLM prompt。`byte_lm_evo` 的 `EN`/`PY`/`LOG` 为纯手工经典词频先验（无外部语料读取）；`vision_ood_evo`（`n = 45` dev / `45` 严格互斥 OOD test）的 `PROTO` 继承自 Gen 0 的 dev 原型均值。
- **候选账本**：`byte_lm_evo` 完成 `63/64` 次 LLM 调用（`g1 w0` 超时 1 次已脱敏记录），有效候选 `53`（审计拦截 `2`）；`vision_ood_evo` 完成 `64/64` 次调用，有效候选 `49`（审计拦截 `3`）。两种最佳源码均通过 `audit_weight_builder_files` 静态审计。
- **`vision_ood_evo` 诚实披露**：虽然 held-out OOD 准确率从 `4.4%` 提升 5 倍至 `22.2%`，但红队拆台审计证实预测多样性反而从 `7/15` 类收缩至 **`5/15` 类**（`circle` 占 `57.8%`，`10/15` 类在 OOD 上从未被预测；`10` 个命中里 `circle`/`cross` 占 `6` 个），且 `best_vision_ood_evo.py` 内嵌 Gen-0 dev `PROTO` 常量。此外 `best_byte_lm_evo.py`（`300,801` nz）虽大幅优于种子（`7.408 → 3.767 bpb`），仍略弱于 Team A 统一 `OmniWeights`（`3.716 bpb`），且在非 ASCII UTF-8 流上退化至 `8.85–11.74 bpb`。
- **静态审计门加固（Red-Team 修复）**：红队曾构造绕过旧 `audit.py` 的 `_apply_unembed` 劫持、`Path.open` 与 `tensorsolve`/`tensorinv` PoC（已验证正式发布的 96 局与 2 份 `best_*.py` **均未使用**任何绕过）；已同步收紧 `audit.py` 与 `omni_engine.js` `MAX_SEQ_LEN` 越界检查。
- **原始数据**：[`benchmark/results/evolution_results.json`](benchmark/results/evolution_results.json)（已纳入 `verify_results.py --evolution` 与 CI 自动校验）。

---

## 四、已知局限与披露（Transparency & Caveats）

为保证结论诚实可复现，特明确披露以下 7 项边界：

1. **视觉模板对齐**：`vision_native`（`299/300`）使用的是与电路解析模板同族的 SDF 渲染图（含 ±1px 平移与噪声）；独立手写 ASCII 位图 `vision_ood` 为 `6/8 (75.0%)`，不声称具备任意真实自然图像识别能力。
2. **字节级压缩基线与长度上限**：短流上 `zlib`/`bz2` 含容器头开销，应同时参考 `raw_deflate_bpb`；`circuits/byte_lm.py:45` 的位置倒数拟合电路覆盖窗口为 `max_t = 256`（`engine.py` 本身允许最大序列长度 `MAX_SEQ_LEN = 512`）。
3. **算术定义域**：`exact_arith` 的 `SUB` 评测限定 `a >= b`（非负整数差），未覆盖有符号负数结果。
4. **4 字符协议前缀路由**：统一模型通过输入开头 4 字符协议前缀（如 `ADD:`/`SUB:`/`REQ:`/`MEM:`/`BOOL`/`DYCK`/图像标记）在权重内多路复用 6 个子电路，其中 `BOOL` 与 `DYCK` 依赖该前缀触发对应逻辑子空间。
5. **固定工具调用格式**：`tool_calling` 针对固定 `REQ:<verb> <arg>` 指令格式构造，尚未覆盖自由自然语言开放式工具规划。
6. **Dyck `"cross"` 负样本分布较窄**：`_dyck_gen` 中的交叉嵌套负样本分支主要生成 `([)]` 与 `[(])`，虽另有 `drop` 与 `swap` 负样本类型，但更复杂的深层交叉嵌套未全面覆盖。
7. **沙盒信任边界**：LLM 候选代码评估使用受限 `SAFE_BUILTINS`、AST 白名单导入与子进程临时 verdict JSON 校验，属于研究级隔离，不等同于内核级容器安全沙盒。

---

## 五、快速复现

```bash
# 1. 创建仅包含 numpy / pytest / ruff 的纯净环境（严禁安装 PyTorch）
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 2. 确认无 PyTorch 并运行代码检查 + 单元测试 + 反训练审计门
python -c "import importlib.util; assert importlib.util.find_spec('torch') is None"
ruff check src tests benchmark
pytest -q -W error

# 3. 核验已发布的完整评估数据
python benchmark/verify_results.py --results benchmark/results/full_results.json

# 4. 仅重跑统一模型 held-out 评估（复用已缓存的 96 局 LLM 结果）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmark/run_benchmark.py --repeats 2 --llm-concurrency 2
```

### 工程说明：`engine.py` 数学等价加速

为在纯 NumPy CPU 上高速运行 1,100+ 条 held-out 评估，`engine.py` 实现了两项严格数学等价的优化：
1. **编译期稀疏执行计划（`_compile_plan`）**：按 `OmniWeights` 对象只读冻结有限权重并预计算各头与 MLP 的非零行列索引交集（并将全零 `W1` 列且 `b1 > 0` 的常量神经元精确折叠至 `b2_eff`）。
2. **精确增量 KV-cache 解码（`generate`）**：Prefill 一次填充各活跃头 K/V 缓冲，后续每步仅执行单 Token 因果前向。

[`tests/test_engine.py`](tests/test_engine.py) 已同时验证其与朴素密集参考实现（`atol = 1e-11`）及真实 `build_compiler_weights()` 权重在视觉、算术、工具调用与 KV 检索提示词上的**逐 Token 严格一致**。

---

## 六、致谢与署名

- 项目发起与负责人：**`March7th0`**
- 架构设计、电路实现、性能优化与独立审核：**`Antigravity（Gemini Neon）`**
- 零降级多模型基准执行与交叉审计：**`MiniMax Code`**
