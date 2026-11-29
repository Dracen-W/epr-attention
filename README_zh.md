<div align="center">

# EPR Attention

**将共享距离打分、自适应衰减与静默槽折叠进标准头维度（`d_r + d_g + 2 = D`）的实验性省参注意力模块**

[English](README.md) | **简体中文** · [🤗 HF 1.08B 模型权重](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic) · [📝 24 组真实生成样本库](docs/QUALITATIVE_SAMPLES.md) · [🏗️ 架构图解](docs/ARCHITECTURE.md) · [📐 数学细节](docs/MATH.md) · [🗂️ v3.0 原始数据](benchmarks/raw_v3/README.md) · [🏷️ v3.0 存档](https://github.com/Dracen-W/epr-attention/releases/tag/3.0) · [🗂️ v2.0 原始数据](benchmarks/raw_v2/README.md) · [🏷️ v2.0 存档](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) · [📊 v1.0 归档](docs/BENCHMARKS_zh.md) · [🏷️ v1.0 存档](https://github.com/Dracen-W/epr-attention/releases/tag/1.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-TinyLlama--1.1B--EPR--Elastic-ffb000)](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic)
[![9-Pillar Audit](https://img.shields.io/badge/9--Pillar%20Audit-0.00e+00%20Leak-brightgreen)](audit_all.py)
[![Release: v3.0](https://img.shields.io/badge/Release-v3.0%20(1.3M%20%E2%86%92%201.1B)-0284c7)](https://github.com/Dracen-W/epr-attention/releases/tag/3.0)

</div>

> 💡 **先自黑一句**：代码里有些变量名（比如 `wormhole` 虫洞、`proper_time` 固有时间、`vacuum` 真空）纯属作者早期在草稿纸上瞎起的中二代号，千万别当真——底下没有任何物理玄学，全是标准的 PyTorch/Triton 运算：共享欧氏距离打分、内容自适应衰减、零值静默槽和局部 `KV Cache` 物理页回收。

## 核心结论与诚实边界

- **确定性省参 + 早期收敛更快**：把常规内积、共享欧氏/RBF 距离子空间和静默槽塞进标准 `64 / 128` 头维度（`V` 零填充，`1.1B` 净省 **`2,217 万`** `Q/K` 参数）。在充分收敛的 `6.0M` 三随机种子实验（`49.2M tokens`，比 Llama 2 低 `-20.7%` PPL、比 `FoX` 低 `-15.1%`）及 **`1.1B` 早期从零预训练（`4.92M tokens`，单种子）**中，EPR 取得 **`-26.7%` 更低验证困惑度（`225.38` vs `307.32`）**，整网单步速度达 `FlashAttention-2` 的 **`97.2%`**（注：`T=1024` 下主要由 MLP 矩阵乘主导；注意力占比更高的 `6M` 档单步比 `FA2` 慢 `1.71×`，但按挂钟时间仍更快达标）。
- **非对称分页 `KV Cache` 显存省 `72.1%`**：通过 `@triton.jit` 分页解码核将 `3/4` 局部 KV 头限制在 `W=128` 滚动窗口（8 个物理页）、仅保留 `1/4` 全局 `NoPE` KV 头的完整历史，`1.1B` 并发（`B=16`，至长 `8K`）物理 KV 显存池从全历史 `PagedAttention` 的 `1,357 MB` 降至 **`379 MB`**（`bf16` 零误差 `0.00e+00`）。
- **`8K` 稀疏跳块比稠密版 EPR `FlexAttention` 快 `1.63×`**：利用 `FlexAttention BlockMask` 跳过远距衰减块（`W=512` + 全长全局头），在 `T=8192` 下注意力层前反向比**稠密版 EPR `FlexAttention`** 提速 **`1.63×`**。
- **`TinyLlama-1.1B` 47 分钟低成本改造手术（如实披露收益与代价）**：原地裁掉 `TinyLlama-1.1B-3T` 的 `-22.17M` 参数（权重见 [`DracenW/TinyLlama-1.1B-EPR-Elastic`](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic)）并在单张 L4 热身 `300` 步（`9.83M tokens`）：**做到的部分**是避免了裸 `RoPE`（未加 `YaRN`/`NTK`）在 `4K` 处的乱码雪崩（`14.69` vs `13,399`），保住 **`93.9%` 账面比值（扣除随机猜测底线后约 `80%–83%`）** 的 5 榜能力；**付出的代价**是域内短文 PPL **退化约 `25%`（`1K` 处 `5.08 → 6.33`，`2K` 处 `8.92 → 11.29`）**，且精确数字捞针 `Passkey` **连 `1K` 处都跌至 `0%`**——说明仅 `9.8M tokens` 尚不足以唤醒新初始化的全局 `NoPE` 头，该手术 `checkpoint` 目前实质上主要靠局部衰减窗口工作。

---

## 实验路径导读：阅读表格前请先区分三条测试赛道

> [!IMPORTANT]
> **重要导读 —— 不同赛道回答不同问题，切勿混淆 Track A 与 Track B（训练量相差 `30.5 万倍`）：**
> 受单张 `NVIDIA L4 22 GiB` 算力限制，本项目分三条独立路径评测：
> - **Track A（从零同起跑线早期预训练）**：双方从随机初始化吃**完全一致的 `4.92M tokens` 语料流**（`1.1B` 单种子；辅以第二节充分收敛的 `6.0M / 49.2M tokens` 三种子实验）。*注：`1.1B` 跑 `4.92M tokens` 属于极早期预训练阶段，仅检验早期样本效率与整网吞吐，不代表百亿 `tokens` 终局收敛上限。*
> - **Track B（存量开源模型原地手术 + 47 分钟极短愈合）**：从训满 `3,000B`（`3T`）`tokens` 的 `TinyLlama-1.1B` 中**当场切除 `-22.17M` 个 `Q/K` 权重（`25%` 通道）**，换上随机初始化的 EPR 参数，仅热身 **`0.0098B tokens`（47 分钟）**，对比未裁参裸 `RoPE` 对照组 `base_1b_cpt`（未叠加 `YaRN`/`NTK`）。*用于实测极低预算改造下什么能立刻保住、什么会暂时退化。*
> - **Systems Track（算子微基准与物理 KV 池显存）**：实测 `1.1B GQA` 物理 KV 池占用（`MB ↓`）、22 层注意力核微基准延迟及稀疏 vs 稠密 EPR `FlexAttention` 吞吐。

![EPR v3.0 1.1B 从零预训练、Triton PagedAttention、8K 稀疏跳块与 TinyLlama-1.1B 手术实测总图](docs/figures/v3_1b_and_paged_industrial.png)

**核心总表（`NVIDIA L4`, `bfloat16`）**：困惑度（`PPL`）与显存（`MB`）**越低越好（`↓`）**；准确率（`%`）、吞吐（`tok/s`）与加速比（`×`）**越高越好（`↑`）**。

| 所属赛道与测试内容 | 对照 `baseline` (`FA2` / `PagedAttn` / `TinyLlama`) | **EPR + Mass-Elastic RBF (`v3.0`)** | 核心结果与客观边界说明 |
| :--- | :---: | :---: | :--- |
| **Track A：`1.1B` 早期从零预训练** *(`4.92M tokens`, 单种子, `T=1024`)* | `Val PPL = 307.32` (`1,034.5M`, `924.3s`) | **`Val PPL = 225.38`** (`1,012.3M`, **`913.7s`**) | **早期 PPL 低 `-26.7%`**，净省 **`-22.17M` 参数**，整网速度达 `FA2` **`97.2%`** *(`1K` 下 MLP 主导)* |
| **Track A：`1.1B` 零样本 `4×` 外推** *(`T_train=1024 → [2K:4K]`)* | `PPL = 358.08` *(裸 RoPE)* | **`PPL = 236.07`** | 早期预训练阶段 **`4×` 越界 PPL 低 `-34.1%`** |
| **Systems：`1.1B` 非对称分页 KV 池** *(`B=16`, 变长至 `8192`)* | `1,357.1 MB` *(4 全长头)* / `2,816.0 MB` *(静态)* | **`379.0 MB`** *(`3×W=128 + 1` 全长头)* | 靠 `3/4` 局部页回收**比全历史 PagedAttn 省 `-72.1%`**（`bf16` 误差 `0.00e+00`） |
| **Systems：`1.1B` `8K` 稀疏跳块** *(`T=8192`, 注意力层前反向)* | `159,765 tok/s` *(稠密 EPR Flex)* | **`261,076 tok/s`** *(`W=512 + 全长全局头`)* | **相比稠密版 EPR `FlexAttention` 提速 `1.63×`** *(非对比原生 `FA2`)* |
| **受控 `6M` 三随机种子套件** *(`49.2M tokens`, `WikiText-2`, 3 种子)* | `Llama 2: 47.68` / `FoX: 44.52` | **`37.80 ± 0.07`** *(`4×` 外推 `34.21`)* | **比 Llama 2 低 `-20.7%`**、**比 `FoX` 低 `-15.1%`**，`@1536` 捞针 `31.9%` vs `25.8%` |
| **Track B：`TinyLlama-1.1B` 47 分钟手术** *(砍 `-22.2M` + `9.83M tokens`)* | `1K/4K PPL: 5.08 / 13,399` *(无 YaRN)* · `61.80%` | **`1K/4K PPL: 6.33 / 14.69`** · **`58.05%`** | 消除裸 RoPE `4K` 崩溃；5 榜保住 **`93.9%` 账面（`~80–83%` 超随机）**，**但域内 PPL `+25%` 且 `Passkey` `0%`** |

---

## 真机生成文本实测：各自最佳、各自最差与随机盲抽三组对比

为杜绝主观挑样，我们在 NVIDIA L4（`bfloat16`，确定性贪婪解码 `temperature = 0`）上批量跑满 **`N = 24` 组未见过的真实样本**（`10` 组域内 `FineWeb-Edu` `128..1536 tokens` + `10` 组越界长文 `2304..3840 tokens` + `4` 组 `Passkey` 精确捞针），统一按真实后文 64 `tokens` 的客观困惑度（`gt_ppl`）排序，分别列出 **（1）各自最佳表现**、**（2）各自最差翻车案例** 与 **（3）固定随机种子盲抽两组（`seed = 20260329`）**；**其余全部 24 组一字未改的原始输出**完整归档于 **[`docs/QUALITATIVE_SAMPLES.md`](docs/QUALITATIVE_SAMPLES.md)**（[原始 JSON](benchmarks/raw_v3/qualitative_1b_24samples.json)）。

### 第一组：各自最佳表现对比 *(24 组中双方各自 `gt_ppl` 最低的高光样本)*

| **`TinyLlama-1.1B`（`3T` 原版）最佳样本**（`in_02_L128`，域内 `128 tokens`） | **`EPR-Elastic`（`1.08B`）最佳样本**（`ood_08_L3456`，越界 `3,456 tokens`） |
| :--- | :--- |
| **输入末尾**：*"...For the United States the message was to stay clear of inter-Asian disputes. China chose the area for confrontation rather well. China contends"* | **输入末尾**：*"...The CDU is also supportive of national energy self-sufficiency and of more equitable and progressive tax rates so as"* |
| **`TinyLlama-1.1B`（`gt_ppl = 5.00`）**：`"that the shoals are part of its territory and that the Philippines has no right to claim them. The Philippines, however, has a claim to the shoals and has been trying to assert its claim for years..."` *(精准扣住前文 `"shoals"` 细节；EPR 在此短文题上 `gt_ppl = 5.86`)* | **`EPR-Elastic`（全长 `gt_ppl = 5.06` / `W=256` 驱逐 `71.9%` KV 后 `4.91`）**：`"to reduce the burden on the middle class. The Christian Democratic Union of Germany (CDU) is a Christian democratic party in Germany..."` *(原版在这道 `3,456 tokens` 题上已彻底乱码，`gt_ppl = 12,715.74`：`"ised, orised, and the part, and and and parts..."`)* |

### 第二组：各自最差短板对比 *(24 组中双方各自最严重的退化/翻车现场)*

| **`TinyLlama-1.1B`（`3T` 原版）最差崩溃现场**（`ood_04_L2688`，越界 `2,688 tokens`） | **`EPR-Elastic`（`1.08B`）最差翻车现场**（`passkey_02_L1024` 与 `ood_05_L3072`） |
| :--- | :--- |
| **输入末尾**：*"...- Kwak C, Dat Vuong K, Jankovic J. \"Premonitory sensory phenomenon in Tourette's syndrome\". Mov Disord. 2003 Dec;18(12):153"* | **输入（`passkey_02_L1024`，`974 tokens`）**：*"...[中段埋入密码 `'73941'`]... What is the pass key? The pass key is"* |
| **`TinyLlama-1.1B`（`gt_ppl = 30,593.73`）**：`"encesences orxicning orning or orningningningningningencesencesencesencesencesencesencesencesencesencesencesences orcibleencesences..."` *(超出 `2048` 后裸 RoPE 相位彻底崩坏；EPR 同题保持正常文献格式 `gt_ppl = 12.23`：`"9–40 PMID 14729929..."`)* | **`EPR-Elastic`（`Passkey` 捞针失败 ❌）**：`"a key that is used to open the computer. The key is a key that"` *(`9.8M tokens` 极短续训尚未唤醒全局 `NoPE` 头，而同题原版精准答出 **`"73941. Remember it. 73941"` ✅**；此外 EPR 在 `FineWeb` 最高 PPL 为 `ood_05_L3072` 的 `25.58`，并在 `in_10_L1536` 出现排比句复读)* |

### 第三组：固定种子盲抽同题对比 *(`random.Random(20260329)` 随机抽取 1 组域内 + 1 组越界)*

| 盲抽样本与输入末尾 | `TinyLlama-1.1B`（`3T` 原版，裸 RoPE） | `EPR-Elastic`（`1.08B`，省 `-22.2M` 参数，`W=256` 驱逐态） |
| :--- | :--- | :--- |
| **`in_09_L1536`** *(`1,536 tokens`，域内)*<br>*"...subtle distortions of activities and thoughts that are positive: sinful meditations do not occur in"* | **`gt_ppl = 20.24`**：`"the absence of positive thoughts, and the sinful act of stealing does not occur in the absence of positive thoughts. The problem of sin is not a problem of the brain, but a problem of the heart..."` | **`gt_ppl = 22.09`** *(全长 KV 为 `22.49`)*：`"the context of a sinful mind, and sinful thoughts do not occur in a sinful mind. The most important point is that the teshuvah of the soul is not a matter of the mind, but of the heart..."` |
| **`ood_09_L3840`** *(`3,840 tokens`，越界)*<br>*"...Barbara W. Murck, Brian J. Skinner, Geology Today: Understanding Our Planet, Study Guide, Wiley, ISBN 978-0-471"* | **`gt_ppl = 7,872.23`**：`", about about P, P P, P P P P and and and Pe P P from from from from from from from from from from from from from from from P or and and P. e. P later, later, by by by..."` | **`gt_ppl = 12.93`** *(全长 KV 为 `12.50`)*：`"-72999-9, 2005, p. 10. - B. J. Winkleman, The Geology of the Earth, 2nd ed. (Oxford University Press, 2005), pp. 25–2"` |

> 📂 **其余全部 24 组样本的输入片段、真实原文续写与逐字生成输出见 [`docs/QUALITATIVE_SAMPLES.md`](docs/QUALITATIVE_SAMPLES.md)。**

---

## 原理速览与精确省参公式

![EPR Attention v3.0 架构与张量折叠示意图](docs/figures/epr_architecture_v3.png)

不在标准注意力之外拼装异构 RNN/SSM 层，**EPR Attention**（[`epr_attention.py`](epr_attention.py)、[`epr_paged_attention.py`](epr_paged_attention.py)、[`hf_epr.py`](hf_epr.py)）把三项机制塞进单个标准 `head_dim`（`D = 32, 64, 128`）内积核（张量形状拆解见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，推导见 [`docs/MATH.md`](docs/MATH.md)）：

1. **共享距离子空间（`d_r + d_g + 2 = D`）**：每个头拆为常规内积通道（`d_r`）、跨头共享欧氏/RBF 距离通道（`d_g`，带自适应宽度）与 `2` 个范数/偏置槽，对齐硬件 `64 / 128` 维，`V` 零填充。
2. **零值静默槽（Attention Sink）**：自带输出为零的可学习静默槽，在 Triton 分页推理核中直接写入在线 Softmax 累加器初值，零额外显存读取。
3. **层内 `3/4` 局部衰减头 + `1/4` 全局 `NoPE` 头**：局部头带 `RoPE` 与自适应衰减（支持跳块与 $O(1)$ 过期页回收），同时留出一组无位置编码（`NoPE`）、零衰减全局头保留远距通路。

### 精确矩阵省参公式
因 Query 复用共享距离坐标 `z` 且末尾 `+2` 槽无需投影矩阵，相比同 `head_dim` 标准 MHA/GQA 确定性净减 `Q/K` 参数：

$$\Delta P_{\text{matrix}} = - L \cdot C \cdot \big[\, H(d_g + 1) + H_{\text{kv}} + H_{\text{wh}} \,\big]$$

*（$L$ 为层数，$C$ 为隐藏维，$H$ 为 Query 头数，$H_{\text{kv}}$ 为 KV 头数，$H_{\text{wh}}$ 为全局 `NoPE` Query 头数，$d_g$ 在 `D=32/64/128` 下取 `6/14/30`。已在 `1.3M` `-16,896`、`6.0M` `-99,840`、`28M` `-396,288` 及 `1.1B` GQA `-22,167,552` 矩阵参数 / 净 `-22,166,760` 上逐位实测核对；`7B+` 规模理论上遵循同一线性代数计数，尚未真机训练。）*

> **开源归属：** 基于 Andrej Karpathy 的 [`llama2.c`](https://github.com/karpathy/llama2.c)（MIT）与 Meta Llama 2 构建（[`v2.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) · [`v1.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/1.0)；遗留 C 导出脚本 `export.py / run.c` 暂不支持 EPR）。

---

## 一、 `v3.0` 十亿参数级（`1.1B`）与系统算子实测（原始数据见 [`benchmarks/raw_v3/`](benchmarks/raw_v3/README.md)）

### 1.1 Track A（从零同起跑线）：`1.1B` 早期预训练样本效率与吞吐（`FineWeb-Edu`）
**边界与判读**：对比随机初始化出发的两个 `1.1B` 模型（`22L, dim=2048, 32Q/4KV`）在相同流式语料与预算（`300 steps × 16,384 tokens/step = 4.92M tokens`, `seed=1337`, `T_train = 1024`, `torch.compile`）下的表现。对于 `1.1B` 模型，`4.92M tokens` 处于**极早期预训练阶段**，本表反映早期收敛效率与整网单步开销，不代表百亿 `tokens` 终局精度。

| 模型（`1.1B` 从零预训练，`4.92M tokens`） | 衰减矩阵参数量 (`↓`) | 整网单步耗时 (`↓`) / 吞吐 (`↑`) | 峰值显存 | `step 100` PPL (`↓`) | `step 200` PPL (`↓`) | `step 300` PPL (`↓`) | `4K` 分桶 `[0:1K] / [1K:2K] / [2K:4K]` (`↓`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pure_llama_1b` (`FA2` baseline)** | `1,034,420,224` | `2808.6 ms` (`5,833 tok/s`) | `10.90 GiB` | `607.46` (`357s`) | `364.09` (`641s`) | `307.32` (`924.3s`) | `287.34 / 315.58 / 358.08` |
| **`epr_elastic_1b` (Ours)** | **`1,012,252,672` (`-22.17M`)** | `2890.1 ms` (**`5,669 tok/s`, `FA2` 的 `97.2%`**) | `11.03 GiB` | **`512.71`** (`330s`) | **`285.79` (`622s`)** | **`225.38` (`913.7s`, `-26.7%`)** | **`205.04 / 227.27 / 236.07` (`-34.1%`)** |

*吞吐说明*：`1.1B` 在 `T=1024` 下计算量主要由 SwiGLU MLP 矩阵乘主导，因此 `FlexAttention` 仅使整网单步变慢 `2.8%`（达 `FA2` 的 `97.2%`），使 `epr_elastic_1b` 在第 `200` 步（`622s`）即超越 `pure_llama_1b` 第 `300` 步成绩（`924.3s`）。

---

### 1.2 Track B（存量模型原地手术）：`TinyLlama-1.1B-3T` 47 分钟改造全貌与得失诊断
**边界与判读**：测试对 `TinyLlama-1.1B-intermediate-step-1431k-3T` 原地裁参（[`upgrade_hf_llama_to_epr()`](hf_epr.py)，砍 `-22.17M`）后仅续训 **`300` 步（`9.83M` `FineWeb-Edu` `tokens` = `3T` 的 `0.00033%`，单卡 L4 47 分钟）** 的真实得失。选择题每榜 `N=400` 样本（单榜统计标准误约 `±2.4%`，`*` 为 `acc_norm`）；基线采用原版**未缩放裸 `RoPE`**（`T_train = 2048`，未外挂 `YaRN` / `Dynamic NTK`）。

#### (a) 短文本零样本选择题榜单（随机底线：四选一 `25%`、二选一 `50%`；`BoolQ` 全选 `"yes"` 多数类底线约 `62%`）

| 模型变体 | 总参数量 | `ARC-Easy` (`↑`) | `HellaSwag*` (`↑`) | `WinoGrande` (`↑`) | `PIQA*` (`↑`) | `BoolQ*` (`↑`) | **5 榜原始均值 (`↑`)** | **相对 `3T` 保留率（账面 / 扣除随机底线）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TinyLlama-1.1B` (`3T` 原版锚点)** | `1,100.05M` | `62.25%` | `53.50%` | `55.25%` | `73.00%` | `65.00%` | `61.80%` | `100.0%` / `100.0%` |
| **`base_1b_cpt` (无删减续训对照)** | `1,100.05M` | `60.75%` | `52.75%` | `59.50%` | `74.00%` | `65.25%` | `62.45%` | `101.1%` / `103.0%` |
| **`epr_elastic_1b_cpt` (减参手术)** | **`1,077.88M` (`-22.2M`)** | **`57.75%`** | **`47.00%`** | **`53.50%`** | **`70.75%`** | **`61.25%`** | **`58.05%`** | **`93.9%` 账面 / `~80–83%` 超随机净保留** |

#### (b) `0 → 4K` 全区间困惑度剖面与 5 位数字精确捞针 `Passkey`（每长度 `80` 次试验）

| 模型变体 | 域内 `[0:1K]` PPL (`↓`) | 域内 `[1K:2K]` PPL (`↓`) | `2×` 越界 `[2K:3K]` PPL (`↓`) | `2×` 越界 `[3K:4K]` PPL (`↓`) | `Passkey @1K / @2K / @3.5K` (`↑`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TinyLlama-1.1B` (`3T` 原版，裸 RoPE)** | `5.06` | `8.82` | `1,444.35` | `12,829.90` | `100.0% / 83.8% / 0.0%` |
| **`base_1b_cpt` (无删减对照，裸 RoPE)** | `5.08` | `8.92` | `1,760.35` | `13,399.39` | `100.0% / 12.5% / 0.0%` |
| **`epr_elastic_1b_cpt` (手术组，全长 KV)** | `6.33` *(`+24.6%`)* | `11.29` *(`+26.6%`)* | **`12.26`** | **`14.69`** | `0.0% / 0.0% / 0.0%` |
| **`epr_elastic_1b_cpt` (`W=256` 驱逐 `-71.9%` KV)** | `6.40` | `11.40` | **`12.36`** | **`14.71`** *(`+0.02`)* | `0.0% / 0.0% / 0.0%` |

> [!WARNING]
> **47 分钟（`9.83M tokens`）手术权重的坦诚机理诊断：**
> 把 `(a)`、`(b)` 两张表合起来看，可以非常清楚地看清切掉 `25%` `Q/K` 权重后仅训 `300` 步的真实状态：
> 1. **为什么 `[3K:4K]` PPL 从 `13,399` 压到 `14.69`（砍掉 `71.9%` KV 后仍是 `14.71`），但 `Passkey` 连 `1K` 处都掉到了 `0%`？** 因为在短短 `9.83M` 通用语料下，新插入且带较高静默初值（`v0_init = +1.8`）的全局 `NoPE` 头**尚未被唤醒学会远距搬运**（对比第二节从零训练充分收敛时，全局 `NoPE` 头在 `3×` 越界长度能拿到 `31.9%` 捞针率）。因此，当前这个 47 分钟手术 `checkpoint` **实质上退化为了一个依赖最近约 `256 tokens` 的局部衰减滑窗模型**：它靠遗忘远端上下文自然避开了裸 `RoPE` 的越界乱码雪崩，但代价是**域内短中程 PPL 上升约 `25%`（`5.08 → 6.33`）且丧失了跨距离精确复制能力（`100% → 0%`）**。
> 2. **扣除随机猜测底线后的能力保留率**：由于二选一任务随机底线高达 `50%`（`BoolQ` 全猜 `"yes"` 约 `62%`），`58.05%` 相对 `61.80%` 的**账面比值为 `93.9%`**，而**扣除均匀随机底线（`40%`）后的有效净保留率为 `82.8%`**（若将 `BoolQ` 按多数类底线折算则为 **`80.6%`**，其中 `WinoGrande` `53.5%` 与 `BoolQ` `61.25%` 已接近基线底噪）。要追回域内 PPL 并唤醒全局 `NoPE` 头，必须投入更大规模（`1B+ tokens`）或含检索样本的续训。

---

### 1.3 Systems Track：`@triton.jit` 非对称 PagedAttention 与 `8K` 稀疏 `BlockMask`（`1.1B GQA`）
**边界与判读**：上表测 `1.1B GQA`（`22L, 32Q/4KV, D=64`）在 `B=16` 变长并发（`260..8192`，均值 `3944`，`page_size=16`）下的物理 KV 显存池占用；下表测单抽 22 层注意力模块在 `T=1024..8192` 下的前反向吞吐，对比对象为**稀疏版 EPR `FlexAttention` vs 稠密版 EPR `FlexAttention`**。

| `KV Cache` 分页池策略（`1.1B GQA`, `B=16` 变长至 `8192`） | 物理 KV 池占用 (`MB ↓`) | 相比静态预分配节省 (`↑`) | 相比全历史 PagedAttn 节省 (`↑`) |
| :--- | :---: | :---: | :---: |
| **静态连续预分配 (`Contiguous Static`, `max=8192`)** | `2,816.00 MB` | `0.0%` | — |
| **标准全历史 PagedAttention（`4 KV` 头全驻留）** | `1,357.12 MB` | `51.8%` | `0.0%` |
| **EPR 非对称 PagedAttention（`3×W=128` 局部页回收 + `1` 全长 KV）** | **`379.02 MB`** | **`86.5%`** | **`72.1%`（缩小 `3.58×`）** |

*（结构说明：`-72.1%` 直接源于 `3/4` KV 头仅保留 `8` 个滚动页（`W=128`）+ `1/4` KV 头保留全长历史，在渐近显存量级上与 Mistral SWA / Gemma / DuoAttention 等局部+全局混合缓存同属一类，此处将其与零读取静默槽融合进了单个 `@triton.jit` 内核。22 层纯注意力核在 `B=8` 下的微基准延迟为 `@1K` `1.381 ms` · `@2K` `2.497 ms` · `@4K` `4.823 ms` · `@8K` `9.462 ms`；接入 `vLLM` 完整调度引擎尚待后续工程。）*

| 序列长度 `T`（`1.1B GQA` 纯注意力层前反向） | 稠密 EPR `FlexAttention` (`tok/s ↑`) | 稀疏 EPR `BlockMask` `W=512` (`tok/s ↑`) | 相比稠密 EPR Flex 加速比 (`× ↑`) |
| :--- | :---: | :---: | :---: |
| `T = 1024` (`B=8`) | `375,414 tok/s` | `376,158 tok/s` | `1.00×` |
| `T = 2048` (`B=4`) | `310,138 tok/s` | `341,473 tok/s` | `1.10×` |
| `T = 4096` (`B=2`) | `236,032 tok/s` | `309,781 tok/s` | `1.31×` |
| **`T = 8192` (`B=1`)** | `159,765 tok/s` | **`261,076 tok/s`** | **`1.63×`** |

---

## 二、 `v2.0` 受控多种子统计与消融套件（`6.0M`，原始数据见 [`benchmarks/raw_v2/`](benchmarks/raw_v2/README.md)）

![EPR v2.0 6M 同Step收敛、同挂钟耗时、无稀释外推与200次捞针总图](docs/figures/v2_6m_convergence_and_extrap.png)

### 2.1 三随机种子同起跑线统计总表（`seeds = 1337, 2026, 42`，`Mean ± Std`）
**边界与判读**：在 `WikiText-2`（`dim=256, 6L, 4H, T_train=512, 3000 steps = 49.15M tokens`，约 `8.5 tokens/param`）上跑满 3 组独立随机种子。不同于 `1.1B` 仅训 `9.8M tokens` 的半成品手术，此处从零充分训练下，层内 `NoPE` 全局头**明确学会了跨距离精确捞针**（`3×` 越界 `@1536` 达 `~31.9%`，显著高于 `FoX` 的 `25.8%` 和标准 RoPE 的 `13.9%`）。

| 架构（3 种子均值 ± 样本标准差） | 参数量 (`↓`) | 域内 `Val PPL@512` (`↓`) | `[256:512]` (`↓`) | `2×` 外推 `[512:1024]` (`↓`) | `4×` 外推 `[1024:2048]` (`↓`) | 捞针 `@512` (`↑`) | 捞针 `@1024` (`↑`) | 捞针 `@1536` (`↑`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure Llama 2 (RoPE)** | `5.87M` | `47.68 ± 0.51` | `46.44 ± 0.66` | `97.59 ± 11.10` | `168.41 ± 18.90` | `25.28 ± 0.46%` | `13.89 ± 0.86%` | `13.86 ± 0.44%` |
| **FoX (Forgetting Transformer, ICLR'25)** | `5.87M` | `44.52 ± 0.25` | `43.57 ± 0.42` | `42.93 ± 0.36` | `42.22 ± 0.33` | `26.14 ± 0.21%` | `26.28 ± 0.46%` | `25.82 ± 0.23%` |
| **EPR v2.0 精简基座 (`bilat=F, nest=F`)** | **`5.77M`** | **`37.80 ± 0.07`** | **`35.58 ± 0.11`** | **`34.80 ± 0.14`** | **`34.21 ± 0.26`** | **`34.95 ± 0.96%`** | **`33.07 ± 0.59%`** | **`31.89 ± 0.39%`** |
| **EPR v2.0 + Mass-Elastic RBF** | **`5.77M`** | `37.95 ± 0.23` | `35.71 ± 0.32` | `34.96 ± 0.27` | `34.39 ± 0.35` | `34.65 ± 0.20%` | `32.90 ± 0.17%` | **`31.88 ± 0.86%`** *(最高 `32.58%`)* |

*（同配置 `seed=1337` 其他外推 `baseline`：**Dynamic NTK** `[1024:2048] PPL = 52.22`；**YaRN** `126.63`；**ALiBi** `42.60`、`Needle@1536 = 23.13%`。八变体消融、OOD 过自信探针与 `W=128` 滑窗驱逐（仅 `+0.05` PPL 漂移）归档于 [`v2.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) 及 [`v2_6m_ood_and_kv_eviction.png`](docs/figures/v2_6m_ood_and_kv_eviction.png)。）*

---

## 三、 与 2025–2026 相关文献的坐标对照

- **内容自适应衰减（$\tau_i - \tau_j$）**：在 $M=I$ 时与 **FoX（ICLR 2025）** 累积遗忘门数学同构；EPR 在此之上耦合了跨头共享欧氏/RBF 距离子空间与层内全局 `NoPE` 头（`6M` 同台比 `FoX` 低 `15.1%` `4×` PPL、高 `+6.1%` `@1536` 捞针）。
- **零值静默槽（$e^{v_0}, V_{\text{vac}} = \mathbf{0}_D$）**：与 **Softmax1**（Miller, 2023）、**OpenAI `gpt-oss`** 可学习 Sink（2025）及 **ICML 2026** *SinkProbe* 相呼应，并在 Triton 分页核中化为在线 Softmax 寄存器初值。
- **层内单核折叠 vs 跨层混合缓存**：在 `KV Cache` 预算思路上与 **Llama 4 (`iRoPE`)**、**Gemma 3/4**、**DuoAttention (ICLR 2025)** 同属局部+全局混合范式，区别在于 EPR 将局部衰减、全局 `NoPE` 与共享欧氏打分直接折叠进**每一层同一个 $D$ 维内积核**，并顺带砍掉约 `20%` `Q/K` 投影参数。

---

## 四、 已知局限与尚未完成的消融实验（Open Questions）

受单张 L4 算力限制，以下关键对照实验**目前尚未完成**，在此明确列出供评估参考：

1. **`1.1B` 同等缩减 `qk_dim` 的标准 RoPE 对照未跑**：尚未对比 `qk_head_dim = 48, v_head_dim = 64` 的标准 RoPE GQA（即不引入欧氏 RBF 折叠、单纯等量缩减 `Q/K` 维度时的基线表现）。
2. **`1.1B` 量级的单组件拆分消融未跑**：仅保留衰减（类 `FoX`）vs 仅保留欧氏 RBF vs 完整 EPR 的逐项消融目前仅在 `6.0M`（`v2.0`）完成，尚未在 `1.1B` 逐项复跑。
3. **`TinyLlama-1.1B` 上的免训练 RoPE 缩放（`YaRN` / `Dynamic NTK`）同台对比未跑**：Track B 对照组使用的是未缩放裸 `RoPE`（`YaRN` / `NTK` 仅在 `6.0M` 测试过），尚未在 `TinyLlama-1.1B` 上直接对比免训练 `YaRN` 在 `4K` PPL 与 `Passkey` 上的性价比。
4. **百亿 `tokens` 长周期收敛与手术全局头唤醒**：Track A 在 `1.1B` 仅跑了 `4.92M tokens`（单种子），Track B（`9.83M tokens`）则存在域内 PPL `+25%` 与全局 `NoPE` 头未唤醒（`Passkey 0%`）的问题；如何在更长续训或合成检索混合数据下低成本唤醒全局 `NoPE` 头，是目前最核心的待解工程问题。

---

## 五、 快速上手

```bash
# 1. 运行 9 维全栈审计（fp64 等价 + 因果零泄漏 + 环形/分页 PagedKVCache + HF 封装 + CUDA/Triton 核对）
python3 audit_all.py

# 2. v3.0 1.1B 与系统算子评测套件（需 CUDA GPU）
python3 bench_paged_and_sparse.py
python3 eval_1b_industrial.py

# 3. 6M 受控多种子预训练与消融套件（WikiText-2）
python3 train.py config/train_wikitext2_colab_scale.py --out_dir=out-6m-epr-elastic --use_epr=True --use_elastic_rbf=True
python3 eval_extrapolation.py out-6m-epr-elastic --lengths=256,512,1024,2048
python3 eval_kv_eviction.py out-6m-epr-elastic
```

---

## 六、 构想来源、文献归属与 AI 协作披露

- **独立构想来源**：本项目关于有界欧氏距离打分、自适应捕获宽度、内容驱动衰减、零值静默槽与层内零衰减全局头的初始构想由作者在未阅读第三节同期文献前独立推演提出。
- **后验文献归属**：与 `Softmax1`、`FoX`、`DuoAttention`、`iRoPE / Gemma 3-4`、`gpt-oss` 及 `ICLR/ICML 2026` 相关工作的数学同构与趋同关系均在后验文献查重中识别，并已在 [`CITATION.bib`](CITATION.bib) 中完整引用。
- **AI 协作分工披露**：人类作者提出核心几何/衰减假设、取舍方向与实验审定；AI 助手（`Gemini` / `Antigravity`）完成 `d_r + d_g + 2 == D` 代数折叠与省参公式形式化、PyTorch/`FlexAttention`/`@triton.jit` PagedAttention 与 HuggingFace 手术代码及 9 维审计脚本开发、文献查重与 GPU 基准执行。
- **开源协议**：MIT License（保留 Andrej Karpathy 原始 `llama2.c` 版权声明，见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)）。

```bibtex
@misc{dracenw2026epr,
  title        = {EPR Attention: A Geometry-Folded, Parameter-Saving Long-Context Attention Architecture},
  author       = {Dracen-W},
  year         = {2026},
  howpublished = {\url{https://github.com/Dracen-W/epr-attention}},
  note         = {Built on karpathy/llama2.c and the Meta Llama 2 architecture}
}
```
