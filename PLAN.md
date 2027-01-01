# Ume v1 — 开发计划书

> 版本 0.1（动工前定稿） · 日期 2026-12-31 · 目录 `H:\my\Minimax\Ume\Ume v1`
>
> 本文档为中文以便你审阅；**进入模型管线的所有产物（源码、标识符、注释、CLI 输出、分词器、数据处理、模型权重元数据）一律英文**。

---

## 0. 一句话定义

Ume v1 = 一个 **纯神经网络、纯英文、以英文维基百科为唯一语料** 的 0.5B 参数解码器语言模型，
**不含记忆网络、不含图形界面**，只通过 **cmd / PowerShell / shell** 提问与启动。

---

## 1. 需求条目 → 落地方式对照

| # | 你的要求 | 本项目落地方式 | 验收方式 |
|---|---|---|---|
| 1 | 全英文 | 语料 = English Wikipedia (`wikimedia/wikipedia`, `20231101.en`)；训练数据过滤掉非 ASCII 占比过高的条目；源码/CLI/日志全英文 | `ume info` 打印 vocab 与语料语言统计；抽查 token 样本 |
| 1 | 全部神经网络用来理解人类语言 | 唯一的"理解"实现是 Transformer 前向；**没有**关键词匹配、规则模板、检索、符号逻辑、if-else 意图识别。提示词按纯文本送入（仅一个 BOS），语义全部由权重承担 | 源码审查：无 intent/keyword/regex 业务分支；`ume run` 直接对原始文本续写 |
| 1 | 用 Wiki 资料训练 | 英文维基 parquet → 清洗去重 → byte-level BPE → 定长 token 分片 → 训练 | 数据清单 `artifacts/data/manifest.json` 记录来源、条数、token 数 |
| 2 | **丢掉记忆网络** | ① 模型内**无**任何记忆/检索模块：无外部记忆层、无向量库、无 RAG、无 KV 跨会话落盘、无 memory token。② 架构层面放弃"记忆网络"这类独立参数模块，记忆只来自**权重本身**。③ 会话上下文仅存在于 CLI 进程内存的 KV cache 中，进程退出即消失；超出 `ctx_len` 截断 | 全仓 grep 无 `memory`/`retriev`/`vector_store`/`faiss`/`chroma`；CLI `--help` 无 memory 相关开关 |
| 3 | **丢掉图形化界面，仅 cmd/shell** | 唯一入口 `ume` 命令（`ume train` / `ume data` / `ume tokenize` / `ume run` / `ume chat` / `ume eval` / `ume info`）。无 web、无桌面、无 TUI 框架 | 全仓无 GUI 依赖（无 tkinter/PyQt/electron/flask）；所有功能 `ume --help` 可见 |

---

## 2. 系统架构

```
                 ┌──────────────────────────────────────────────┐
  English Wiki   │  1. fetch   wikimedia/wikipedia 20231101.en   │
  (41 × ~320MB)  │     └─ parquet shards (hf-mirror)           │
                 │  2. clean   drop markup/refs/short/dupes     │
                 │            + ASCII-ratio filter (English)   │
                 │  3. token   byte-level BPE (32k)             │
                 │  4. pack    fixed-length uint16 shards       │
                 └───────────────────┬──────────────────────────┘
                                     ▼
   ┌─────────────────────────────────────────────────────────┐
   │  Trainer  ·  AdamW + cosine + warmup + clip 1.0        │
   │            grad accumulation · grad checkpointing       │
   │            torchrun/DDP · bf16 amp on GPU              │
   └───────────────────┬─────────────────────────────────────┘
                       ▼
   ┌─────────────────────────────────────────────────────────┐
   │  Ume v1  ·  decoder-only Transformer                    │
   │            RMSNorm · RoPE · SwiGLU · GQA                │
   │            tied embeddings · no bias · no memory net    │
   └───────────────────┬─────────────────────────────────────┘
                       ▼
   ┌─────────────────────────────────────────────────────────┐
   │  CLI (cmd / powershell / bash)                         │
   │    ume run "..."   ume chat (REPL)   ume eval          │
   └─────────────────────────────────────────────────────────┘
```

---

## 3. 模型规格

### 3.1 目标模型 `ume-0.5b`（本机无法训练，为 GPU 交付的正式配方）

| 项 | 值 |
|---|---|
| 架构 | decoder-only Transformer（GPT 式），pre-norm |
| 归一化 | RMSNorm（pre-norm），无 bias |
| 位置编码 | RoPE（theta 10000，可配置），无绝对位置嵌入 |
| 注意力 | GQA（分组查询），causal，PyTorch SDPA |
| 头数 / KV 头 | 20 / 4，head_dim 64 |
| 隐藏维度 d_model | 1280 |
| 层数 | 24 |
| FFN | SwiGLU，hidden = 4096 |
| 词表 | 32768（byte-level BPE，英文专用） |
| 上下文 | 2048 |
| 词嵌入 | 与 lm_head 绑定（tied） |
| **总参数** | **513,864,960 ≈ 0.514B** |

参数明细：embedding 41.94M + 24 层 × 19.66M（attn 3.93M + ffn 15.73M + norm）= 471.92M + final norm。

### 3.2 本机可训档位（i3-12100 / 无 GPU / 7.8GB RAM）

| 配置 | d_model | layers | heads/kv | ffn | ctx | 参数 | 用途 |
|---|---|---|---|---|---|---|---|
| `ume-135m` | 768 | 12 | 12/4 | 2048 | 1024 | 100.7M | 本机主力档 |
| `ume-42m` | 512 | 8 | 8/2 | 1376 | 512 | 38.9M | 本机端到端验证档 |
| `ume-12m` | 256 | 4 | 4/2 | 688 | 256 | 11.3M | 流水线冒烟测试 |

参数量为 `ume info` 实测值：0.5B = 513,864,960；135M = 100,682,496；42M = 38,937,088；12M = 11,290,880。

### 3.3 为什么 0.5B 不在本机训练（诚实结论）

- 训练算力 ≈ 6·N·T。N=5.14e8、T=1e10 token（Chinchilla 量级下限）→ **3.08e19 FLOP**。
- 本机实测吞吐 **≈190 GFLOPS**（见第 11 节）→ 0.5B 约 62 token/s，10.5B token 需 **1.7e8 秒 ≈ 5.4 年**。
- 单张 RTX 4090（有效 ~60 TFLOPS bf16）→ 约 **6.3 天**；10B→20B token（更像样）需 2–3 周。
- 结论：**0.5B 从零训练属于 GPU 任务**。本项目交付两件事：
  1. `ume-0.5b` 完整配方与实现（GPU 上可直接开跑，DDP/AMP/梯度检查点齐备）；
  2. 本机真训出可用的英文 Wiki 模型（`ume-135m` 档），全链路经过实测。

### 3.4 内存账（0.5B · 单卡）

| 精度 + 优化器 | 权重 | 梯度 | 优化器态 | 合计 |
|---|---|---|---|---|
| fp32 + AdamW | 2.06 GB | 2.06 GB | 4.11 GB | **8.23 GB**（超出本机 7.8GB） |
| bf16 + AdamW | 1.03 GB | 1.03 GB | 4.11 GB | 6.17 GB（需 8GB 显存的卡，可行） |
| bf16 + Adafactor | 1.03 GB | 1.03 GB | ~0.1 GB | 2.16 GB（24GB 卡可跑大 batch） |

本机训练一律 fp32（无 AMX/AVX512-BF16，bf16 在此 CPU 上反而更慢），并启用梯度检查点。

---

## 4. 数据管线

### 4.1 来源

- `wikimedia/wikipedia` → config `20231101.en` → 41 个 parquet 分片，单片 232–401MB，全量约 12GB。
- 访问通道：`HF_ENDPOINT=https://hf-mirror.com`（直连 huggingface.co 在本网络超时，实测镜像可用）。
- 备选通道：`dumps.wikimedia.org`（可达，200），用于镜像异常时兜底。

### 4.2 清洗规则（"全英文"的硬约束）

1. 去除编辑标记 `[edit]`、`[citation needed]`、HTML 注释、参考文献脚注、文件链接模板。
2. 去除标题行 `== 章节 ==`（保留正文字符级内容，降低模板噪声）。
3. 丢弃正文 < 200 字符的条目；按标题去重。
4. **语言过滤**：条目 ASCII 字符占比 ≥ 0.90 才保留 → 强制英文语料。
5. 保留条目标题作为前缀（`Title\n\nBody`），标题本身是免费的高质量监督信号。
6. 每篇文档首尾加 `<|endoftext|>`，模型学会文档边界。

### 4.3 分词器

- byte-level BPE（GPT-2 风格），vocab 32768。
- 训练：Rust `tokenizers` 库，多线程，采样约 2GB 英文维基文本。
- 特殊符：`<|endoftext|>`（EOS）、`<|pad|>`。
- 继续预训练路径：**直接复用基座模型的 tokenizer**（不重训），避免词表错配。

### 4.4 打包格式

- 长度定长的 `.bin`（uint16），每片 1,048,576 token。
- `manifest.json`：来源 URL、条目数、token 总数、tokenizer 指纹（SHA-256）、每片 token 数。

---

## 5. 训练配方

### 5.1 优化

| 项 | 值 |
|---|---|
| 优化器 | AdamW（betas 0.9/0.95，eps 1e-8，weight decay 0.1，norm/bias 不衰减） |
| LR | 3e-4（0.5B）/ 6e-4（小模型），cosine 衰减至 10%，warmup 2% 步数 |
| 梯度裁剪 | 1.0 |
| batch | 目标 tokens/batch ≈ 0.5M（按 grad accumulation 折算），micro-batch 随显存定 |
| 精度 | GPU: bf16 autocast；CPU: fp32 |
| 梯度检查点 | 按配置开启（0.5B 建议开） |
| 分布 | torchrun/DDP（多卡，**已实现**：按 rank 切分语料、仅 rank 0 落盘与打印）；单进程单卡亦可 |
| 可复现 | 固定 seed，权重初始化与数据顺序均受控 |

### 5.2 Token 预算

| 档位 | tokens | 说明 |
|---|---|---|
| `ume-12m` 冒烟 | 8M | 只验证全链路 |
| `ume-42m` 端到端验证 | 150M–250M | 本次实跑目标 |
| `ume-135m` 本机长训 | 1B–2B | 后续长跑 |
| `ume-0.5b` 正式 | ≥20B | GPU 任务 |

Chinchilla 经验：N=5.14e8 对应最优 T≈10B；低于该量级会欠拟合（训练损失降不下去）。因此 0.5B 的正式训练必须配 GPU。

### 5.3 两条初始化路径（同一份代码）

- `--init random`：从零训练（自研架构）。
- `--init hf:<repo>`：继续预训练。读基座 `config.json` 自动对齐 d_model/layers/heads/kv_heads/ffn/vocab/ctx/tied，
  按 Llama 风格键名映射权重：
  `model.embed_tokens` / `layers.{i}.self_attn.{q,k,v,o}_proj` / `layers.{i}.mlp.{gate,up,down}_proj` /
  `layers.{i}.{input_layernorm,post_attention_layernorm}` / `model.norm` / `lm_head`，
  并同步复制基座 tokenizer。形状不匹配直接报错，不静默截断。
- `--init <本地 safetensors>`：从本项目自己的 checkpoint 续训。

候选基座（均为 Llama 架构、与本实现权重布局一致）：`HuggingFaceTB/SmolLM2-135M`、`HuggingFaceTB/SmolLM2-360M`。

---

## 6. CLI 规格（唯一交互面）

```
ume info                      # 环境、参数量、checkpoint 清单
ume data download --shards 6  # 拉取维基分片
ume data prepare              # 清洗 + 分词 + 打包 + manifest
ume tokenize train            # 训练 BPE 分词器
ume train --config configs/ume-42m.yaml --init random
ume train --config ... --init hf:HuggingFaceTB/SmolLM2-135M
ume train --config ... --tokenizer <path/to/tokenizer.json>   # 从零训练时指定分词器
ume run "Write a short paragraph about ..."   # 单次生成
ume chat                      # 交互式 REPL
ume eval --checkpoint ...     # 验证集 perplexity + 采样
```

REPL 内建命令：`/help` `/reset`（清空本会话上下文）`/temp` `/topk` `/topp` `/ctx` `/stats` `/save` `/quit`。
`/reset` 只清进程内存中的 KV cache——不存在跨会话记忆落盘，这是"丢掉记忆网络"的直接体现。

生成参数：temperature、top-k、top-p、repetition penalty、max_new_tokens、seed（可复现）。

训练产物目录由配置里的 `out_dir` 决定（默认 `artifacts/checkpoints/<run_name>`），分词器副本与 checkpoint 同目录。
从零训练需要一份分词器：默认读 `artifacts/tokenizer/tokenizer.json`，可用 `--tokenizer` 覆盖 —— 干净克隆里仓库不带分词器（`artifacts/` 不进 git），必须显式指定。

---

## 7. 里程碑与验收

| # | 里程碑 | 验收标准 |
|---|---|---|
| M1 | 骨架 + 配置 + 模型实现 | 参数量落在设计值 ±1%；forward 形状正确；RoPE/SwiGLU/GQA 手算对齐 |
| M2 | 数据管线 | manifest 记录来源/token 数；抽查 20 条清洗后文本，确认无 wiki 标记残留、非英文被过滤 |
| M3 | 分词器 | 32k 词表；encode→decode 往返一致率 100%；BPE 压缩率合理 |
| M4 | 训练冒烟 | `ume-12m` 训练损失单调下降；checkpoint 可加载；生成连续英文文本 |
| M5 | **端到端验证** | `ume-42m` 在真实维基数据上训练，val loss 收敛曲线合理，`ume run` / `ume chat` 输出通顺英文 |
| M6 | 双路径 | 从零 + 继续预训练两条路径都跑通并产出 checkpoint |
| M7 | 交付 | PLAN.md 回填实测吞吐/损失；README 英文说明；全部数据/权重在 `Ume v1/` 内 |

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 本机无 GPU | 0.5B 训不动 | 交付配方 + 本机缩小档实跑；DDP/AMP 代码就绪（本机无法验证多卡） |
| 内存 7.8GB | 0.5B 优化器态放不下 | 本机只跑 ≤135M；0.5B 走 bf16+Adafactor 或多卡分片 |
| huggingface.co 超时 | 数据/基座拉不下来 | 走 hf-mirror.com（实测 200）；wikimedia dump 兜底 |
| 语料质量（维基模板噪声/含非英文） | 模型输出带模板味 | 清洗规则 + ASCII 过滤 + 标题前缀 + EOS |
| 训练时间超预算 | 拿不到收敛模型 | 分阶段推进：先冒烟，再 42M，验证无误再拉长训 |
| Python 3.14 新版本兼容 | 轮子缺失 | 已逐个核实 cp314 轮子存在（torch 2.16 / pyarrow 27 / tokenizers 1.0.1 / numpy 2.6） |

---

## 9. 目录结构（与实际一致）

```
Ume v1/
├── PLAN.md                    本计划书
├── README.md                  英文使用说明
├── requirements.txt
├── configs/                   ume-0.5b / ume-135m / ume-42m / ume-12m . yaml
├── ume/
│   ├── config.py              配置数据类 + YAML 加载
│   ├── model.py               Transformer 主体
│   ├── layers.py              RMSNorm / RoPE / SwiGLU / GQA attention
│   ├── tokenizer.py           BPE 训练 / 编码解码 / 基座 tokenizer 载入
│   ├── data.py                维基下载 → 清洗 → 分词 → 打包
│   ├── trainer.py             训练循环 / checkpoint / 续训 / DDP
│   ├── generate.py            KV cache + 采样
│   ├── evaluate.py            perplexity + 采样评估
│   └── cli.py                 cmd / shell 入口
├── .github/workflows/         ci.yml（免费 CPU 自检）+ train.yml（云端训练）
├── cloud/                     云端脚本：自检 / 数据准备 / 训练 / HF 上传 / Colab 引导
├── ume.cmd / ume.sh           cmd / POSIX shell 启动器
└── artifacts/
    ├── wiki_raw/              下载的 parquet 分片
    ├── tokenizer/             tokenizer.json
    ├── data/                  token 分片 + manifest.json
    ├── checkpoints/           权重
    └── logs/                  jsonl 指标
```

---

## 10. 明确不做的事（防止范围蔓延）

- 不做 GUI / Web / 桌面端 / TUI 框架。
- 不做记忆网络、向量库、RAG、跨会话用户画像、长期记忆文件。
- 不做多语言（语料仅英文）。
- 不做 RLHF / 偏好对齐（本版本为纯预训练基座 + 提示续写）。
- 不做量化导出（v1 只保留 fp32/bf16 权重）。

---

## 11. 实测结果（2026-12-31，首轮交付）

### 11.1 运行环境

| 项 | 值 |
|---|---|
| CPU | Intel i3-12100，4 核 8 线程，**无 GPU** |
| 内存 | 7.8 GB |
| 磁盘 | H: 盘，剩余 304 GB |
| Python / PyTorch | 3.14.3 / 2.16.0+cpu |
| 分词器 | tokenizers 0.21.4（0.21.x 提供 `BpeTrainer` 与 `ByteLevel`；1.x 已移除，故锁定 `<1.0`） |
| 语料通道 | `hf-mirror.com`（直连 huggingface.co 在本网络超时） |

### 11.2 语料产出

| 项 | 32k 分词器（自训） | 49k 分词器（SmolLM2 基座） |
|---|---|---|
| 维基分片 | 6 个 parquet | 2 个 parquet |
| 清洗后条目 | **911,301** | 305,732 |
| token 总数 | **784,483,930** | 329,616,698 |
| token 分片 | 748 片 × 1,048,576 | 314 片 × 1,048,576 |
| 打包耗时 | 680 s | 288 s |

### 11.3 实测吞吐（本机 CPU，fp32）

| 模型 | 参数量 | 吞吐 | 有效算力 |
|---|---|---|---|
| ume-12m | 11.3M | 2,721 tok/s | ~185 GFLOPS |
| ume-42m | 38.9M | **850 tok/s** | ~198 GFLOPS |
| SmolLM2-135M | 134.5M | 225 tok/s | ~182 GFLOPS |

按 ~190 GFLOPS 外推：**0.5B 模型在本机约 62 tok/s**，10.5B token 需约 5.4 年。

### 11.4 路径 A：从零训练（ume-42m）

| 项 | 值 |
|---|---|
| 初始化 | random（自研架构，权重全部随机） |
| 语料 | 英文维基 7.84 亿 token |
| 墙钟预算 | 30.0 分钟（实际 1,807.5 s） |
| 完成步数 | 190 步 × 8,192 token = **1,515,520 token** |
| 训练损失 | **10.4482 → 6.4766** |
| 验证 perplexity | **725.74**（随机基线 ln(32768)=10.4） |

模型已学到英文词法与维基文档骨架（能自发产出 "See also / References" 章节标记），但 0.04 token/参数远低于 Chinchilla 所需的 ~20，这是 CPU 预算下的必然结果，不是代码缺陷。

### 11.5 路径 B：继续预训练（ume-smol135m）

| 项 | 值 |
|---|---|
| 基座 | `HuggingFaceTB/SmolLM2-135M`（Llama 架构，134,515,008 参数，与官方一致） |
| 权重映射 | `embed_tokens / q,k,v,o_proj / gate,up,down_proj / input_layernorm / post_attention_layernorm / norm / lm_head` → Ume 模块名，形状不符直接报错 |
| 语料 | 英文维基 3.3 亿 token（用基座分词器重新打包） |
| 墙钟预算 | 25.0 分钟（实际 1,511.4 s） |
| 完成步数 | 82 步 × 4,096 token = 335,872 token |
| 训练损失 | **2.8096 → 2.7136**（中途因 LR 冲高到 2.91，随后随余弦衰减回落） |
| 验证 perplexity | **17.58** |

输出为通顺英文并带维基章节结构，例如：
> In computer science, a neural network is a system composed of mathematical models, or artificial neural networks, and algorithms. Artificial neural networks are inspired by biological brain's neurons...

### 11.6 关键校验记录

1. **参数量**：`ume-0.5b` = 513,864,960，与设计值逐位一致。
2. **KV cache 一致性**：分块前向与整段前向的 logits 最大偏差 **2.98e-07**。
3. **架构对齐外部权重**：把 SmolLM2-135M 真实权重载入本实现后能生成通顺英文 —— 证明 RoPE 约定、GQA 分组、SwiGLU、RMSNorm、head_dim 全部与业界标准一致。
4. **HF 权重往返**：自建 Llama 风格 state dict → `from_hf_state_dict` → 全部参数逐位相同；形状不符时抛 `ValueError`。
5. **清洗效果**：真实维基条目清洗后 ASCII 占比 1.000，`[edit]`、`[[File:…]]`、`{|` 表格模板全部消除。
6. **无记忆网络 / 无 GUI**：全仓扫描 `memory|retriev|vector_store|faiss|chroma` 仅命中"声明其不存在"的注释；`tkinter|PyQt|electron|flask|fastapi|textual|matplotlib` 零命中；源码无任何中文字符。
7. **CLI**：`info / data / tokenize / train / run / chat / eval` 全部实跑通过；`/reset` 将上下文清回 1 token，进程退出后不留任何记忆。
8. **GitHub CI**：公开仓库 `Lozy-Foth/ume-v1`（`https://github.com/Lozy-Foth/ume-v1`）的 `ci` 工作流在 ubuntu-latest + Python 3.12 上实跑。首次运行失败，根因是干净检出下训练缺少分词器（见 11.7）；修复后在本地"全新克隆"中复跑同一套检查全绿，且不再往检出目录写任何文件。

### 11.7 修复过程中抓到的真实缺陷

| 缺陷 | 根因 | 后果 |
|---|---|---|
| KV cache 从不写入 | 缓存槽初始为 `None`，注意力层拿到的是 `None` 而非可写列表 | 第二段前向的 RoPE 位置从 0 重算，生成结果错乱 |
| 首个分块无因果约束 | 掩码在 `key_len <= query_len` 时返回全 1 | 训练时可选到未来 token |
| 分词器语料为空 | 生成器漏写 `yield` | BPE 只吃到空迭代，训练直接失败 |
| top-p 把候选全抹掉 | 掩码回写用了 gather，应为 scatter | softmax 全 -inf → NaN，采样崩溃 |
| 绑定权重加载失败 | 校验要求存在 `lm_head.weight`，但绑定模型没有该键 | 继续预训练路径无法加载基座 |
| 干净克隆跑不了训练 | 训练前强制要求 `artifacts/tokenizer/tokenizer.json`，而 `artifacts/` 不进 git | 全新 checkout 里 `ume train` 直接 `SystemExit` 退出，GitHub CI 红灯 | 新增 `--tokenizer` 覆盖项；CI 检查自己训练一份小分词器，不再依赖仓库产物 |
| 配置里的 `out_dir` 未生效 | CLI 把 `out_root` 写死成 `artifacts/checkpoints`，覆盖了配置值 | 产物位置无法配置；CI 检查往检出目录里写文件 | 改为读取 `config.out_dir`（相对路径按仓库根解析），分词器副本与 checkpoint 同目录 |
| 云端脚本语料词表错位 | Colab/Kaggle 引导脚本在没有预制数据集时用自训 32k BPE 打包，而基座 SmolLM2-360M 的词表是 49152 | token id 与基座语义错位，训练等于学噪声；**不报错**，最难发现 | 引导脚本在 `--init hf:` 时自动下载基座分词器，并用 `ume data prepare --tokenizer` 打包 |

### 11.8 下一轮调优建议（供长训时采纳）

1. **继续预训练峰值 LR 降到 1e-4 ~ 2e-4**：本次 5.3e-4 造成明显损失冲高（2.74→2.91），虽最终回落但浪费了预算。
2. **从零训练建议从 ume-12m 起步长跑**：单位算力下的损失下降更快，适合 CPU 长训。
3. **0.5B 正式训练请上 GPU**：`torchrun --nproc_per_node=N -m ume train --config configs/ume-0.5b.yaml`；本机仅跑得动 ≤135M。
4. **语料可扩到全量 41 个分片**（约 12GB parquet / 约 50 亿 token），本机磁盘与清洗管线已支持。
5. `ume-0.5b.yaml` 的 DDP / bf16 / 梯度检查点路径**未在本机验证**（无多卡与 GPU 环境），首次上机需先做小步冒烟。DDP 代码已实现（`ume/trainer.py` 的 `setup_distributed` / `shard_for_rank`），但只在单进程下跑过。

---

## 12. 云端训练方案（GitHub + GPU）

### 12.1 什么搬到哪里

| 产物 | 去处 | 原因 |
|---|---|---|
| 源码 / 配置 / workflow | git 仓库 | 体积小、可版本化、可评审 |
| 维基 parquet 分片（12GB） | 运行时重新下载 | 绝不能进 git |
| token 分片（1.5GB/套） | 运行时重建或 Actions cache 复用 | 单次重建约 11 分钟 |
| checkpoint（0.5B：bf16 1GB / fp32 2GB） | **HuggingFace 模型仓库** | GitHub 硬限制单文件 >100MB，git 不是模型仓库 |

### 12.2 GitHub Actions 的真实能力边界（已核实）

| 项 | 值 |
|---|---|
| 标准 runner | **无 GPU**；公开仓库免费不限量，私有仓库 2,000 分钟/月 |
| GitHub 自家 GPU runner | 1× NVIDIA T4（16GB VRAM）+ 4 核 + 28GB 内存 + 176GB SSD |
| GPU runner 价格 | Linux **$0.052/分钟**（≈$3.12/小时），Windows $0.102/分钟 |
| GPU runner 可用性 | **仅 Team / Enterprise Cloud 付费计划** |
| 单 job 上限 | GitHub 托管 **6 小时**；自托管 5 天；单次 workflow 35 天 |
| 并发 | 免费计划标准 runner 20 个并发作业 |

### 12.3 0.5B（10.5B token）的四种云端路线与成本

| 路线 | 硬件 | 预计耗时 | 预计费用 | 备注 |
|---|---|---|---|---|
| A. GitHub 自家 GPU | T4 | **约 13 天** | **约 $1,000** | 6 小时 job 上限 → 需约 55 个链式 job，用 `--resume` 续训；T4 比 4090 慢 3–4 倍 |
| B. 租 4090（Vast.ai / RunPod / Modal / Lambda） | RTX 4090 | **约 6.3 天** | **约 $45–75** | **性价比最优**；4 卡约 1.6 天 |
| C. Kaggle 免费 GPU | 2× T4 | 每周 30 GPU 小时 | 免费 | 适合先跑通与试训 |
| D. Colab 免费 GPU | T4 | 会话上限约 12 小时 | 免费 | 适合冒烟与短训 |

> 结论：**GitHub 适合放代码、跑 CI、编排与断点续训，不适合当 0.5B 的算力主力**。
> 算力主力应选路线 B；路线 C/D 适合零成本验证。

### 12.4 已落地的云端资产

| 文件 | 作用 |
|---|---|
| `.github/workflows/ci.yml` | 免费 CPU runner 上跑 `cloud/ci_checks.py`：架构/前向/KV cache/采样/分词器/训练循环/CLI 全套自检 |
| `.github/workflows/train.yml` | `workflow_dispatch` 手动触发：可选 runner 标签、配置、分片数、墙钟预算、初始化方式、是否推 HF Hub；token 分片用 Actions cache 复用 |
| `cloud/ci_checks.py` | 仓库健康自检（本地/CI 通用，已在 Windows 上实跑全绿） |
| `cloud/prepare_data.sh` | 云主机上一次准备语料 |
| `cloud/train.sh` | 云主机上训练，支持 `UME_NPROC`（torchrun 多卡）、`UME_PRECISION`、`UME_GRAD_CHECKPOINTING` |
| `cloud/upload_to_hf.py` | 把 checkpoint 推到 HF 模型仓库 |
| `cloud/colab_bootstrap.py` | Colab 单格引导：clone → 装依赖 → 备语料（**分词器与基座词表对齐**）→ 开训 → 断点续训 |
| `cloud/colab_ume_v1.ipynb` | Colab 开箱 notebook：克隆 → 验卡 → 训练 → 上传 HF（JSON 与单元格语法已校验） |
| `cloud/README.md` | 四条路线逐条的操作手册与成本对照 |

### 12.5 多卡训练（torchrun）

训练器已支持 `torchrun`：每个 rank 领取自己的语料分片（`shard_for_rank`），仅 rank 0 打印与落盘，结束时 barrier 同步。

### 12.6 选定路线：Colab 免费 T4（已就绪）

在四条路线中选定 **Colab**。交付物已就位并在本机实测通过：

| 环节 | 做法 | 实测 |
|---|---|---|
| 拉代码 | `git clone --depth 1 https://github.com/Lozy-Foth/ume-v1.git` | 仓库公开，CI 全绿 |
| 装依赖 | `pip install -r requirements.txt` | torch ≥2.16 已满足时不动 Colab 预装版本 |
| 分词器 | `snapshot_download(SmolLM2-360M, allow_patterns=["tokenizer.json"])`，用它打包语料 | 词表 **49152**，与基座一致 |
| 备语料 | `ume data download --shards N` → `ume data prepare --tokenizer <基座分词器> --out-dir artifacts/data` | 1 个 parquet 分片 → **153,267 篇 / 178,091,366 token / 169 片 / 152 秒** |
| 开训 | `ume train --config configs/ume-360m.yaml --init hf:HuggingFaceTB/SmolLM2-360M --data-dir artifacts/data --precision bf16 --max-minutes 600` | 待跑 |
| 传权重 | `cloud/upload_to_hf.py`，`HF_TOKEN` 走 Colab Secrets，不经对话 | 待跑 |

**关键规则：分词器必须与被训练模型的词表一致。** 继续预训练时若用自训的 32k BPE 打包语料，token id 与基座 49152 词表语义错位，模型学到的全是噪声，而且**不会报任何错**——这是本项目最危险的一类缺陷。该规则已写进 `cloud/colab_bootstrap.py` 与 `cloud/kaggle_bootstrap.py`：`--init hf:` 时自动下载基座分词器并传给 `ume data prepare --tokenizer`。

```bash
torchrun --nproc_per_node=4 -m ume train --config configs/ume-0.5b.yaml \
  --precision bf16 --gradient-checkpointing
```

**未在本机验证**（本机无 GPU、无多卡），首次上机请先用 `ume-12m.yaml` 跑 20 步确认 DDP 路径。

### 12.7 选定路线：Kaggle 免费 T4（脚本已实测跑通，待账号）

Colab 路线在本机网络下不可用（`www.google.com` 整体不可达），改选 **Kaggle**。
交付物 `cloud/kaggle_kernel/script.py` 已在本机完成**全链路干跑**（不消耗任何云端配额）：

| 环节 | 做法 | 实测结果 |
|---|---|---|
| 取源码 | `git clone --depth 1`，失败 3 次后回退分支压缩包 | 已修：`run()` 抛的是 `CalledProcessError`，原重试分支只接 `SystemExit`，等于没重试 |
| 装依赖 | 只装 requirements 中非 torch 的行 | 保住 Kaggle 预装的 CUDA torch |
| 选端点 | `huggingface.co` → `hf-mirror.com` 依次探测 | 本机 hf-mirror 证书已过期，故本机干跑改用本地分词器 |
| 备语料 | `ume data prepare --tokenizer <基座分词器>` | **305,732 篇 / 329,616,698 token / 314 片**（49k 词表） |
| 开训 | `ume train --init <本地 checkpoint> --precision fp32 --max-minutes 3` | 134.5M 参数，step 1 loss 1.8010，162 tok/s |
| 导出 | 复制 `latest/`、`tokenizer.json`、`metrics.jsonl` | 已修：原先压平成 `latest-model.safetensors`，CLI 读不到，权重拉回来也用不了 |
| 验收 | `ume run` + `ume eval` 加载导出的权重 | **perplexity 15.824**，生成通顺英文 |

干跑暴露并修掉 3 个真缺陷：clone 重试接错异常类型、kernel 重启会重下 1.5 GB 语料、导出目录结构与 CLI 预期不一致。
导出布局与复用逻辑分别由 `3300df5`、`4f9fb82` 提交，均已推送到 GitHub。

**Kaggle 账号门槛（本机无法代劳）**

1. 注册页的 reCAPTCHA 脚本来自 `www.google.com`，Kaggle 的 CSP 只放行 `https://www.google.com/recaptcha/` 作为 frame 源。
   本机该域名 DNS 被投毒（解析到 31.13.92.37）且真实 IP 443 端口不通，**改用官方镜像 `www.recaptcha.net` 会被 CSP 拒绝**，
   页面报 *无法连接到 reCAPTCHA 服务*，表单恒定提示 *Captcha must be filled out*，账号不会被创建。
2. 已核实：注册**未成功**（`kaggle.com/lozyfoth` 返回 404），收件箱与垃圾箱均无 Kaggle 邮件，因此没有验证邮件可等。
3. 唯一可行路径：**在手机上用移动数据注册**（手机流量可访问 Google 域名），勾选 *I'm not a robot*。
4. 生成 API token **不需要邮箱验证**，账号建成即可在 `kaggle.com/settings/api` 生成。
5. **免费 GPU 配额需要手机验证**（+86 号码可收短信），验证通过后才每周赠送 30 GPU 小时。

**限流学习**：带 `--max-minutes` 时学习率按**墙钟进度**走余弦，能正常衰减到 `min_lr_ratio`；
不带该参数时按总步数衰减，计划步数远大于实际可跑步数就会停在高学习率区、损失冲高（此前 CPU 续训已实测复现）。

### 12.8 Kaggle 账号已开通，训练待冷却期结束后自动开跑

账号 **lozysikt**（Kaggle 自动分配的用户名，非注册时填写的 lozyfoth）已创建，
邮箱验证已完成（`account/verify` 返回 `alreadyConfirmed`），手机验证已通过
（`kaggle quota` 显示 GPU `used 0.00h / remaining 30.00h / total 30.00h`）。

**仍被拦住的唯一原因是新账号冷却期**：`kaggle kernels push` 返回
`Your account is too new to run notebooks`，与 kernel 内容无关（最小 hello kernel 同样被拒），
属账号级限制，公开资料普遍指向 24–48 小时。

**已接管的动作**（`cloud/kaggle_push_watch.py`，已随 `25142ca` 推送）：
后台常驻，识别该报错 → 退避重试（10min → 15min → … → 60min 封顶）→ 平台放行后
自动 push `ume-v1-360m`（2×T4 / bf16 / 600 分钟预算）→ 轮询状态 → 拉回权重到
`artifacts/kaggle/`。全程无需人工介入。

**顺带查清的两件事**

1. **CLI 2.2.6 的元数据字段**：需要 `code_file`（不是 `code`）、`title`，且
   `title` 必须与 id 的 slug 一致，否则告警。
2. **Models API 不受冷却期限制**（`kaggle models list` 正常返回），但那是推理服务，不能训练；
   训练只能走 notebook/kernel。

**注册环节的实测结论（供以后复用）**

- Kaggle 注册页的 reCAPTCHA 脚本来自 `www.google.com`；本机该域名 DNS 被投毒
  （解析到 31.13.92.37），真实 Google IP 的 443 端口也不通。
- 换用 reCAPTCHA 官方镜像 `www.recaptcha.net` 能加载脚本（`gstatic.cn` 亦可达），
  但 Kaggle 的 CSP `frame-src` 只放行 `https://www.google.com/recaptcha/`，
  浏览器会拒帧并报 *无法连接到 reCAPTCHA 服务*，表单恒显 *Captcha must be filled out*。
- **可行解**：用火狐 + Header Editor 把脚本域改写为 `www.recaptcha.net`（用户在手机/本机实测成功）。
