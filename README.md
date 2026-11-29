<div align="center">

# EPR Attention

**An Experimental Geometry-Folded Attention Module (`d_r + d_g + 2 = D`) for Lower `Q/K` Parameters and Asymmetric Paged KV Caching**

**English** | [简体中文](README_zh.md) · [🤗 HF 1.08B Model](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic) · [📝 24 Generation Samples](docs/QUALITATIVE_SAMPLES.md) · [🏗️ Architecture Guide](docs/ARCHITECTURE.md) · [📐 Math Details](docs/MATH.md) · [🗂️ Raw v3.0 Data](benchmarks/raw_v3/README.md) · [🏷️ v3.0 Release](https://github.com/Dracen-W/epr-attention/releases/tag/3.0) · [🗂️ Raw v2.0 Data](benchmarks/raw_v2/README.md) · [🏷️ v2.0 Release](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) · [📊 v1.0 Archive](docs/BENCHMARKS.md) · [🏷️ v1.0 Release](https://github.com/Dracen-W/epr-attention/releases/tag/1.0)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-TinyLlama--1.1B--EPR--Elastic-ffb000)](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic)
[![9-Pillar Audit](https://img.shields.io/badge/9--Pillar%20Audit-0.00e+00%20Leak-brightgreen)](audit_all.py)
[![Release: v3.0](https://img.shields.io/badge/Release-v3.0%20(1.3M%20%E2%86%92%201.1B)-0284c7)](https://github.com/Dracen-W/epr-attention/releases/tag/3.0)

</div>

> 💡 **Quick naming confession**: Variable names like `wormhole`, `proper_time`, and `vacuum` in the codebase are leftover 2 AM whiteboard nicknames—please don't take them literally. Zero physics mysticism inside; under the hood it is standard PyTorch/Triton math: shared L2/RBF distance scoring, content-driven decay, a zero-value attention sink, and local KV-page recycling.

## Core Findings & Candid Scope

- **Exact `Q/K` Parameter Reduction & Early Sample Efficiency**: Packs directional inner products, a shared L2/RBF distance subspace, and an attention sink into standard `head_dim` (`64` / `128`) with zero `V` padding (`-22.17M` params at `1.1B`). Across a 3-seed `6.0M` suite (`49.2M` tokens, `-20.7%` Val PPL vs. Llama 2, `-15.1%` vs. `FoX`) and an **early-stage `1.1B` from-scratch run (`4.92M` tokens, 1 seed)**, EPR reaches **`-26.7%` lower validation PPL (`225.38` vs. `307.32`)** at **`97.2%` of end-to-end `FlashAttention-2` step speed** (`T=1024`, MLP-dominated; attention-heavy `6M` steps are `1.71×` slower than `FA2` but still converge faster in wall-clock).
- **`72.1%` Smaller Asymmetric Paged KV Pool**: Capping `3/4` of KV heads to a rolling `W=128` window (`8` pages) while keeping `1/4` global `NoPE` KV head at full history shrinks `1.1B` (`B=16`, up to `8K`) KV pools from `1,357 MB` (full-history PagedAttention) to **`379 MB`** via a custom `@triton.jit` decode kernel (`0.00e+00` `bf16` parity).
- **`1.63×` Sparse vs. Dense EPR `FlexAttention` at `8K`**: Skipping decayed tiles (`W=512` + full global head) via `FlexAttention` `BlockMask` speeds up `1.1B` attention Fwd+Bwd by **`1.63×` over dense EPR `FlexAttention`** at `T=8192`.
- **47-Minute `TinyLlama-1.1B` Retrofit Surgery (What Works & What Breaks at `9.8M` Tokens)**: Cutting `-22.17M` `Q/K` params from `TinyLlama-1.1B-3T` ([`DracenW/TinyLlama-1.1B-EPR-Elastic`](https://huggingface.co/DracenW/TinyLlama-1.1B-EPR-Elastic)) and healing for `300` steps (`9.83M` tokens on 1 L4) prevents **unscaled naked-RoPE `4K` collapse (`14.69` vs. `13,399`)** and retains **`93.9%` nominal (`~80%–83%` above-chance)** 5-task accuracy—**but** raises in-domain PPL by **`~25%` (`5.08 → 6.33` at `1K`, `8.92 → 11.29` at `2K`)** and drops verbatim `Passkey` retrieval to **`0%` even at `1K`** because `9.8M` tokens is too short to wake up the newly initialized global `NoPE` head (leaving the surgical checkpoint acting primarily as a local-decay model).

---

## Experimental Roadmap: Three Distinct Tracks

> [!IMPORTANT]
> **Read Before Comparing Tables — Do Not Conflate Track A and Track B (`305,000×` Training Gap):**
> Under single-GPU (`NVIDIA L4 22 GiB`) limits, we evaluate three separate questions:
> - **Track A — Equal-Budget From-Scratch Pretraining (Early Sample-Efficiency Test)**: Both `Pure Llama` and `EPR` start from random init on the **exact same `4.92M`-token stream** (`1.1B`, 1 seed; complemented by Section 2's converged 3-seed `6.0M` / `49.2M`-token suite). *Note: `4.92M` tokens at `1.1B` tests early-stage convergence, not multi-hundred-billion-token asymptotics.*
> - **Track B — Post-Training Checkpoint Surgery + 47-Min Healing (Low-Budget Retrofit Test)**: Deletes `-22.17M` `3T`-trained `Q/K` weights (`25%` of channels) from `TinyLlama-1.1B`, inserts randomly initialized EPR parameters, and heals for **`0.0098B` tokens (`47` min)** vs. an untouched `3,000.01B`-token control (`base_1b_cpt`, naked RoPE without `YaRN`/`NTK`). *Tests what `47` minutes of surgical CPT recovers and what still degrades.*
> - **Systems Track — Kernel Microbenchmarks & Physical KV-Pool Memory**: Measures physical KV-pool allocation (`MB ↓`), single-layer `×22` `@triton.jit` decode latency, and `FlexAttention` `BlockMask` vs. dense EPR `FlexAttention` throughput on `1.1B GQA`.

![EPR v3.0 1.1B Pretraining, Triton PagedAttention, 8K Sparse BlockMask & TinyLlama-1.1B Surgery](docs/figures/v3_1b_and_paged_industrial.png)

**Overview Table (`NVIDIA L4`, `bfloat16`)**: Lower is better (`↓`) for Perplexity (`PPL`) and Memory (`MB`); higher is better (`↑`) for Accuracy (`%`), Throughput (`tok/s`), and Speedup (`×`).

| Track & Evaluation Scenario | Baseline (`FA2` / `PagedAttn` / `TinyLlama`) | **EPR + Mass-Elastic RBF (`v3.0`)** | Outcome & Key Caveats |
| :--- | :---: | :---: | :--- |
| **Track A: `1.1B` Early Pretraining** *(`4.92M` tok, 1 seed, `T=1024`)* | `Val PPL = 307.32` (`1,034.5M`, `924.3s`) | **`Val PPL = 225.38`** (`1,012.3M`, **`913.7s`**) | **`-26.7%` early Val PPL**, **`-22.17M` params**, **`97.2%` `FA2` step speed** *(MLP-dominated at `1K`)* |
| **Track A: `1.1B` Zero-Shot `4×` Extrap** *(`T_train=1024 → [2K:4K]`)* | `PPL = 358.08` *(unscaled RoPE)* | **`PPL = 236.07`** | **`-34.1%` lower `4×` PPL** in early-stage `1.1B` regime |
| **Systems: `1.1B` Asymmetric Paged KV Pool** *(`B=16`, lens up to `8192`)* | `1,357.1 MB` *(4 full KV)* / `2,816.0 MB` *(Static)* | **`379.0 MB`** *(`3×W=128 + 1` full KV)* | **`-72.1%` vs. full-history PagedAttn** via `3/4` local page recycling (`0.00e+00` `bf16` err) |
| **Systems: `1.1B` `8K` Sparse `BlockMask`** *(`T=8192`, Attn Fwd+Bwd)* | `159,765 tok/s` *(Dense EPR Flex)* | **`261,076 tok/s`** *(`W=512 + Full Global`)* | **`1.63×` vs. dense EPR `FlexAttention`** *(not vs. native `FA2`)* |
| **Controlled `6M` 3-Seed Suite** *(`49.2M` tok, `WikiText-2`, 3 seeds)* | `Llama 2: 47.68` / `FoX: 44.52` | **`37.80 ± 0.07`** *(`4×` Extrap `34.21`)* | **`-20.7%` vs. Llama 2**, **`-15.1%` vs. `FoX`**, **`+6.1%` `@1536` Passkey** (`31.9%` vs. `25.8%`) |
| **Track B: `TinyLlama-1.1B` 47-Min Surgery** *(`-22.2M` cut + `9.83M` tok)* | `1K/4K PPL: 5.08 / 13,399` *(no YaRN)* · `61.80%` | **`1K/4K PPL: 6.33 / 14.69`** · **`58.05%`** | Avoids naked-RoPE `4K` cliff; **`93.9%` nominal (`~80–83%` >chance)** MC, **but `+25%` in-domain PPL & `0%` Passkey** |

---

## Side-by-Side Real Generation Samples: Best, Worst & Blind Random Draws

To avoid cherry-picking, we evaluated **`N = 24` real samples** (`10` in-domain `FineWeb-Edu` `128..1536` tokens + `10` out-of-window `FineWeb-Edu` `2304..3840` tokens + `4` `Passkey` probes) on NVIDIA L4 (`bfloat16`, deterministic greedy `temperature = 0`), ranking every sample objectively by teacher-forced ground-truth continuation perplexity (`gt_ppl` on the real next 64 tokens). Below are **(1) each model's best sample**, **(2) each model's worst failure**, and **(3) two fixed-seed blind random draws (`seed = 20260329`)**; **all 24 unedited samples** are archived in **[`docs/QUALITATIVE_SAMPLES.md`](docs/QUALITATIVE_SAMPLES.md)** ([raw JSON](benchmarks/raw_v3/qualitative_1b_24samples.json)).

### Group 1 — Best vs. Best *(Each Model's Lowest-PPL Sample Across All 24 Runs)*

| **`TinyLlama-1.1B` (`3T` Base)'s Best Sample** (`in_02_L128`, `128` in-domain tokens) | **`EPR-Elastic` (`1.08B`)'s Best Sample** (`ood_08_L3456`, `3,456` out-of-window tokens) |
| :--- | :--- |
| **Prompt tail**: *"...For the United States the message was to stay clear of inter-Asian disputes. China chose the area for confrontation rather well. China contends"* | **Prompt tail**: *"...The CDU is also supportive of national energy self-sufficiency and of more equitable and progressive tax rates so as"* |
| **`TinyLlama-1.1B` (`gt_ppl = 5.00`)**: `"that the shoals are part of its territory and that the Philippines has no right to claim them. The Philippines, however, has a claim to the shoals and has been trying to assert its claim for years..."` *(recalls exact `"shoals"` entity from earlier context; EPR on this prompt: `gt_ppl = 5.86`)* | **`EPR-Elastic` (`gt_ppl = 5.06` Full / `4.91` at `W=256`, `-71.9%` KV)**: `"to reduce the burden on the middle class. The Christian Democratic Union of Germany (CDU) is a Christian democratic party in Germany..."` *(Base on this `3,456`-tok prompt collapses to `gt_ppl = 12,715.74`: `"ised, orised, and the part, and and and parts..."`)* |

### Group 2 — Worst vs. Worst *(Each Model's Worst Breakdown / Failure Mode)*

| **`TinyLlama-1.1B` (`3T` Base)'s Worst Breakdown** (`ood_04_L2688`, `2,688` OOD tokens) | **`EPR-Elastic` (`1.08B`)'s Worst Failure Modes** (`passkey_02_L1024` & `ood_05_L3072`) |
| :--- | :--- |
| **Prompt tail**: *"...- Kwak C, Dat Vuong K, Jankovic J. \"Premonitory sensory phenomenon in Tourette's syndrome\". Mov Disord. 2003 Dec;18(12):153"* | **Prompt (`passkey_02_L1024`, `974` tokens)**: *"...[needle `'73941'` buried at midpoint]... What is the pass key? The pass key is"* |
| **`TinyLlama-1.1B` (`gt_ppl = 30,593.73`)**: `"encesences orxicning orning or orningningningningningencesencesencesencesencesencesencesencesencesencesencesences orcibleencesences..."` *(unscaled RoPE phase meltdown past `2048`; EPR on this prompt stays intact at `gt_ppl = 12.23`: `"9–40 PMID 14729929..."`)* | **`EPR-Elastic` (`Passkey Miss ❌`)**: `"a key that is used to open the computer. The key is a key that"` *(global `NoPE` head still asleep after `9.8M` CPT tokens, whereas `TinyLlama-1.1B` hits **`"73941. Remember it. 73941"` ✅**; EPR's highest `FineWeb` PPL is `25.58` on `ood_05_L3072`, plus bullet repetition on `in_10_L1536`)* |

### Group 3 — Blind Random Draw (`random.Random(20260329)` — 1 In-Domain + 1 Out-of-Window)

| Sample & Prompt Tail | `TinyLlama-1.1B` (`3T` Unscaled RoPE) | `EPR-Elastic` (`1.08B`, `-22.2M` Params, `W=256` Evicted) |
| :--- | :--- | :--- |
| **`in_09_L1536`** *(`1,536` tok, In-Domain)*<br>*"...subtle distortions of activities and thoughts that are positive: sinful meditations do not occur in"* | **`gt_ppl = 20.24`**: `"the absence of positive thoughts, and the sinful act of stealing does not occur in the absence of positive thoughts. The problem of sin is not a problem of the brain, but a problem of the heart..."` | **`gt_ppl = 22.09`** *(`22.49` Full KV)*: `"the context of a sinful mind, and sinful thoughts do not occur in a sinful mind. The most important point is that the teshuvah of the soul is not a matter of the mind, but of the heart..."` |
| **`ood_09_L3840`** *(`3,840` tok, Out-of-Window)*<br>*"...Barbara W. Murck, Brian J. Skinner, Geology Today: Understanding Our Planet, Study Guide, Wiley, ISBN 978-0-471"* | **`gt_ppl = 7,872.23`**: `", about about P, P P, P P P P and and and Pe P P from from from from from from from from from from from from from from from P or and and P. e. P later, later, by by by..."` | **`gt_ppl = 12.93`** *(`12.50` Full KV)*: `"-72999-9, 2005, p. 10. - B. J. Winkleman, The Geology of the Earth, 2nd ed. (Oxford University Press, 2005), pp. 25–2"` |

> 📂 **See all 24 unedited prompts, reference continuations, and verbatim outputs in [`docs/QUALITATIVE_SAMPLES.md`](docs/QUALITATIVE_SAMPLES.md).**

---

## How It Works & Exact Parameter-Saving Formula

![EPR Attention v3.0 Architecture Schematic](docs/figures/epr_architecture_v3.png)

Instead of adding auxiliary RNN/SSM layers outside attention, **EPR Attention** ([`epr_attention.py`](epr_attention.py), [`epr_paged_attention.py`](epr_paged_attention.py), [`hf_epr.py`](hf_epr.py)) packs three mechanisms into one standard `head_dim` (`D = 32, 64, 128`) inner product (tensor walkthrough in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); derivations in [`docs/MATH.md`](docs/MATH.md)):

1. **Shared Distance Subspace (`d_r + d_g + 2 = D`)**: Splits each head into directional channels (`d_r`), a cross-head shared L2/RBF distance subspace (`d_g`, with key-adaptive width), and `2` norm/bias slots—fitting power-of-2 GPU Tensor Core shapes with zero `V` padding.
2. **Zero-Value Attention Sink**: Adds a learnable silent slot (zero output vector) so heads can stay quiet on irrelevant context—folded directly into Triton online-Softmax initial accumulators with zero extra memory reads.
3. **Intra-Layer Local Decay + `1` Global `NoPE` Group**: `3/4` of head groups apply RoPE + content-driven decay (enabling `BlockMask` tile-skipping and $O(1)$ KV-page recycling), while `1/4` uses `NoPE` + zero decay to retain an unattenuated global pathway.

### Exact Matrix Parameter-Saving Formula
Because Query reuses the shared distance coordinates `z` and the `+2` norm slots need no projection weights, EPR deterministically reduces `Q/K` matrix parameters relative to standard MHA/GQA of the same `head_dim`:

$$\Delta P_{\text{matrix}} = - L \cdot C \cdot \big[\, H(d_g + 1) + H_{\text{kv}} + H_{\text{wh}} \,\big]$$

*(Here $L$ = layers, $C$ = hidden size, $H$ = query heads, $H_{\text{kv}}$ = KV heads, $H_{\text{wh}}$ = global `NoPE` query heads, and $d_g$ = shared distance dim: `6` at `D=32`, `14` at `D=64`, `30` at `D=128`.)*

- **Empirically Verified (`1.3M` → `1.1B`)**: Exact match across **`1.3M` MHA** (`-16,896`), **`6.0M` MHA** (`-99,840`), **`28M` MHA** (`-396,288`), and **`1.1B` GQA** (`22L, C=2048, 32Q/4KV` $\implies$ **`-22,167,552`** matrix params; `-22,166,760` net delta after `+792` 1D scalars). Larger (`7B+`) models follow the same tensor-shape algebra in theory but have **not yet been trained**.
- **Attribution**: Built on Andrej Karpathy's [`llama2.c`](https://github.com/karpathy/llama2.c) (MIT) and Meta Llama 2 ([`v2.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) · [`v1.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/1.0); legacy `export.py / run.c` does not support EPR).

---

## 1. `v3.0` Billion-Scale (`1.1B`) & Systems Benchmarks (Raw Data in [`benchmarks/raw_v3/`](benchmarks/raw_v3/README.md))

### 1.1 Track A (Equal-Budget From-Scratch): Early-Stage `1.1B` Pretraining on `FineWeb-Edu`
**Scope & reading**: Equal-compute comparison from random init on streamed `FineWeb-Edu` (`22L, dim=2048, 32Q/4KV`, `300 steps × 16,384 tokens/step = 4.92M tokens`, `seed=1337`, `T_train = 1024`, `torch.compile` on NVIDIA L4). At `4.92M` tokens, a `1.1B` model is in the **early pretraining regime**, so this table measures early sample efficiency and full-step throughput rather than converged `1.1B` quality.

| Model (`1.1B` From-Scratch, `4.92M` tok) | Matrix Params (`↓`) | Full Step Time (`↓`) / Speed (`↑`) | Peak VRAM | Val PPL `@100` (`↓`) | Val PPL `@200` (`↓`) | Val PPL `@300` (`↓`) | `4K` Buckets `[0:1K] / [1K:2K] / [2K:4K]` (`↓`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pure_llama_1b` (`FA2` Baseline)** | `1,034,420,224` | `2808.6 ms` (`5,833 tok/s`) | `10.90 GiB` | `607.46` (`357s`) | `364.09` (`641s`) | `307.32` (`924.3s`) | `287.34 / 315.58 / 358.08` |
| **`epr_elastic_1b` (Ours)** | **`1,012,252,672` (`-22.17M`)** | `2890.1 ms` (**`5,669 tok/s`, `97.2%` FA2**) | `11.03 GiB` | **`512.71`** (`330s`) | **`285.79` (`622s`)** | **`225.38` (`913.7s`, `-26.7%`)** | **`205.04 / 227.27 / 236.07` (`-34.1%`)** |

*Note on throughput*: At `1.1B` (`dim=2048, T=1024`), SwiGLU MLP GEMMs dominate step FLOPs, so `FlexAttention` overhead reduces full-model step speed by only `2.8%` (`97.2%` of `FA2`), allowing `epr_elastic_1b` at step `200` (`622s`, `PPL 285.79`) to pass `pure_llama_1b`'s step-`300` PPL (`307.32` at `924.3s`).

---

### 1.2 Track B (Post-Training Surgery): `TinyLlama-1.1B-3T` 47-Min Retrofit, Trade-Offs & Diagnostics
**Scope & reading**: Tests in-place surgery ([`upgrade_hf_llama_to_epr()`](hf_epr.py), `-22.17M` params) on `TinyLlama-1.1B-intermediate-step-1431k-3T` followed by **`300` CPT steps (`9.83M` `FineWeb-Edu` tokens = `0.00033%` of `3T`, 47 min on L4)**. Zero-shot accuracy uses `N=400` validation examples/task (`±2.4%` binomial SE per task; `*` = `acc_norm`). Baselines use **unscaled naked RoPE** (`T_train = 2048`, without `YaRN` / `Dynamic NTK`).

#### (a) Short-Context Zero-Shot Multiple-Choice (`N=400`/task; Random Floors: `25%` 4-way, `50%` 2-way; `BoolQ` majority `"yes"` `~62%`)

| Model Variant | Total Params | `ARC-Easy` (`↑`) | `HellaSwag*` (`↑`) | `WinoGrande` (`↑`) | `PIQA*` (`↑`) | `BoolQ*` (`↑`) | **5-Task Raw Avg (`↑`)** | **Retention vs. `3T` (Nominal / Above-Chance)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TinyLlama-1.1B` (`3T` Anchor)** | `1,100.05M` | `62.25%` | `53.50%` | `55.25%` | `73.00%` | `65.00%` | `61.80%` | `100.0%` / `100.0%` |
| **`base_1b_cpt` (Intact Control)** | `1,100.05M` | `60.75%` | `52.75%` | `59.50%` | `74.00%` | `65.25%` | `62.45%` | `101.1%` / `103.0%` |
| **`epr_elastic_1b_cpt` (Surgery)** | **`1,077.88M` (`-22.2M`)** | **`57.75%`** | **`47.00%`** | **`53.50%`** | **`70.75%`** | **`61.25%`** | **`58.05%`** | **`93.9%` nominal / `~80–83%` above-chance** |

#### (b) Full `0 → 4K` Perplexity Profile & Verbatim 5-Digit `Passkey` Retrieval (`80` trials/length)

| Model Variant | In-Domain `[0:1K]` PPL (`↓`) | In-Domain `[1K:2K]` PPL (`↓`) | `2×` OOD `[2K:3K]` PPL (`↓`) | `2×` OOD `[3K:4K]` PPL (`↓`) | `Passkey @1K / @2K / @3.5K` (`↑`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`TinyLlama-1.1B` (`3T` Anchor, unscaled RoPE)** | `5.06` | `8.82` | `1,444.35` | `12,829.90` | `100.0% / 83.8% / 0.0%` |
| **`base_1b_cpt` (Intact Control, unscaled RoPE)** | `5.08` | `8.92` | `1,760.35` | `13,399.39` | `100.0% / 12.5% / 0.0%` |
| **`epr_elastic_1b_cpt` (Surgery, Full KV)** | `6.33` *(`+24.6%`)* | `11.29` *(`+26.6%`)* | **`12.26`** | **`14.69`** | `0.0% / 0.0% / 0.0%` |
| **`epr_elastic_1b_cpt` (`W=256`, `-71.9%` KV `@4K`)** | `6.40` | `11.40` | **`12.36`** | **`14.71`** *(`+0.02`)* | `0.0% / 0.0% / 0.0%` |

> [!WARNING]
> **Honest Diagnostic of the 47-Minute (`9.83M`-Token) Surgical Checkpoint:**
> Putting Tables `(a)` and `(b)` together shows clearly what `300` generic CPT steps do—and do **not**—achieve after deleting `25%` of `TinyLlama`'s `3T`-trained `Q/K` channels:
> 1. **Why `[3K:4K]` PPL drops from `13,399` to `14.69` (`14.71` at `W=256`) while `Passkey` drops to `0%` even at `1K`**: After only `9.83M` tokens, the newly initialized global `NoPE` head (`v0_init = +1.8`) has **not yet woken up** (unlike in Section 2's from-scratch training, where `NoPE` reaches `31.9%` Passkey at `3×` training length). Consequently, `epr_elastic_1b_cpt` currently behaves **predominantly like a local-decay / effective `~256`-token sliding-window model**: it smoothly avoids naked RoPE's out-of-window explosion and is virtually invariant to `W=256` KV eviction (`+0.02` PPL), at the cost of **`~25%` higher in-domain PPL (`5.08 → 6.33`)** and **loss of exact long-range `Passkey` copying (`100% → 0%`)**.
> 2. **Chance-Adjusted Zero-Shot Retention**: Because `PIQA`, `WinoGrande`, and `BoolQ` have `50%` random (`~62%` majority-`"yes"` on `BoolQ`) floors, `58.05%` vs. `61.80%` corresponds to **`93.9%` nominal ratio** and **`82.8%` above uniform random (`80.6%` adjusting `BoolQ` for majority class)**—with `WinoGrande` (`53.5%`) and `BoolQ` (`61.25%`) sitting close to chance/majority baselines until longer (`1B+`-token) CPT.

---

### 1.3 Systems Track: `@triton.jit` Asymmetric PagedAttention & `8K` Sparse `BlockMask` (`1.1B GQA`)
**Scope & reading**: Top table measures physical KV-pool memory (`MB ↓`) for `B=16` variable-length sequences (`260..8192`, avg `3944`, `page_size=16`) on `1.1B GQA` (`22L, 32Q/4KV, D=64`). Bottom table measures standalone 22-layer attention Fwd+Bwd throughput (`tok/s ↑`) comparing **sparse EPR `FlexAttention` (`W=512` + full global head)** against **dense EPR `FlexAttention`**.

| KV-Cache Pool Strategy (`1.1B GQA`, `B=16`, up to `8192`) | Physical KV Pool (`MB ↓`) | Saved vs. Static (`↑`) | Saved vs. Full Paged (`↑`) |
| :--- | :---: | :---: | :---: |
| **Contiguous Static Pre-Allocation (`max=8192`)** | `2,816.00 MB` | `0.0%` | — |
| **Standard Full-History PagedAttention (`4 KV` heads)** | `1,357.12 MB` | `51.8%` | `0.0%` |
| **EPR Asymmetric PagedAttention (`3×W=128` local + `1` full KV)** | **`379.02 MB`** | **`86.5%`** | **`72.1%` (`3.58×` smaller)** |

*(Structural note: `-72.1%` follows directly from retaining `8` pages (`W=128`) on `3/4` KV heads and full history on `1/4` KV head—the same asymptotic memory budget class as hybrid local/global KV caches such as Mistral SWA / Gemma / DuoAttention, implemented here with zero-read sink initialization inside a single `@triton.jit` kernel. Attention-only 22-layer kernel microbenchmark latency at `B=8`: `@1K` `1.381 ms` · `@2K` `2.497 ms` · `@4K` `4.823 ms` · `@8K` `9.462 ms`; end-to-end `vLLM` engine integration is future work.)*

| Sequence Length `T` (`1.1B GQA` Attn-Only Fwd+Bwd) | Dense EPR `FlexAttention` (`tok/s ↑`) | Sparse EPR `BlockMask` `W=512` (`tok/s ↑`) | Speedup vs. Dense EPR Flex (`× ↑`) |
| :--- | :---: | :---: | :---: |
| `T = 1024` (`B=8`) | `375,414 tok/s` | `376,158 tok/s` | `1.00×` |
| `T = 2048` (`B=4`) | `310,138 tok/s` | `341,473 tok/s` | `1.10×` |
| `T = 4096` (`B=2`) | `236,032 tok/s` | `309,781 tok/s` | `1.31×` |
| **`T = 8192` (`B=1`)** | `159,765 tok/s` | **`261,076 tok/s`** | **`1.63×`** |

---

## 2. Controlled `v2.0` Multi-Seed & Ablation Suite (`6.0M`, Raw Data in [`benchmarks/raw_v2/`](benchmarks/raw_v2/README.md))

![EPR v2.0 6M Convergence, Iso-Wallclock, Extrapolation & Needle Recall](docs/figures/v2_6m_convergence_and_extrap.png)

### 2.1 Three-Seed Equal-Budget Statistical Summary (`seeds = 1337, 2026, 42`, `Mean ± Std`)
**Scope & reading**: Converged multi-seed from-scratch training on `WikiText-2` (`dim=256, 6L, 4H, T_train=512, 3000 steps = 49.15M tokens`, `~8.5 tokens/param`). Unlike the ultra-short `1.1B` Track B surgery, here the intra-layer `NoPE` global head trains from scratch and **actively learns distance-invariant `Passkey` retrieval** (`~31.9%` at `3×` training length vs. `25.8%` on `FoX` and `13.9%` on RoPE).

| Architecture (`Mean ± Sample Std`, 3 seeds) | Params (`↓`) | In-Domain `Val PPL@512` (`↓`) | Bucket `[256:512]` (`↓`) | `2×` Extrap `[512:1024]` (`↓`) | `4×` Extrap `[1024:2048]` (`↓`) | Needle `@512` (`↑`) | Needle `@1024` (`↑`) | Needle `@1536` (`↑`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure Llama 2 (RoPE)** | `5.87M` | `47.68 ± 0.51` | `46.44 ± 0.66` | `97.59 ± 11.10` | `168.41 ± 18.90` | `25.28 ± 0.46%` | `13.89 ± 0.86%` | `13.86 ± 0.44%` |
| **FoX (Forgetting Transformer, ICLR'25)** | `5.87M` | `44.52 ± 0.25` | `43.57 ± 0.42` | `42.93 ± 0.36` | `42.22 ± 0.33` | `26.14 ± 0.21%` | `26.28 ± 0.46%` | `25.82 ± 0.23%` |
| **EPR v2.0 Distilled (`bilat=F, nest=F`)** | **`5.77M`** | **`37.80 ± 0.07`** | **`35.58 ± 0.11`** | **`34.80 ± 0.14`** | **`34.21 ± 0.26`** | **`34.95 ± 0.96%`** | **`33.07 ± 0.59%`** | **`31.89 ± 0.39%`** |
| **EPR v2.0 + Mass-Elastic RBF** | **`5.77M`** | `37.95 ± 0.23` | `35.71 ± 0.32` | `34.96 ± 0.27` | `34.39 ± 0.35` | `34.65 ± 0.20%` | `32.90 ± 0.17%` | **`31.88 ± 0.86%`** *(peak `32.58%`)* |

*(Additional `seed=1337` baselines at `6M`: **Dynamic NTK** `[1024:2048] PPL = 52.22`; **YaRN** `126.63`; **ALiBi** `42.60`, `Needle@1536 = 23.13%`. Full 8-variant ablations, OOD overconfidence probes (`ΔP_max = -1.55%` vs. `+8.06%` on Llama 2), and `W=128` KV eviction (`+0.05` PPL drift) are archived in [`v2.0` Release](https://github.com/Dracen-W/epr-attention/releases/tag/2.0) and [`v2_6m_ood_and_kv_eviction.png`](docs/figures/v2_6m_ood_and_kv_eviction.png).)*

---

## 3. Convergent 2025–2026 Literature Positioning

- **Content-Driven Decay ($\tau_i - \tau_j$)**: Mathematically isomorphic to **FoX (Forgetting Transformer, ICLR 2025)** when $M = I$; EPR pairs $\tau$ with a shared L2/RBF distance subspace and an intra-layer `NoPE` global head (`-15.1%` lower `4×` PPL and `+6.1%` higher `@1536` recall than `FoX` at `6M`).
- **Zero-Value Sink ($e^{v_0}, V_{\text{vac}} = \mathbf{0}_D$)**: Related to **Softmax1** (Miller, 2023), **OpenAI `gpt-oss`** learnable sinks (2025), and **ICML 2026** *SinkProbe* analyses, folded into Triton online-Softmax initial registers with zero extra memory reads.
- **Intra-Layer Single-Kernel Dual-Regime vs. Layer-Interleaved Hybrids**: Related in KV-budget spirit to **Llama 4 (`iRoPE`)**, **Gemma 3/4**, and **DuoAttention (ICLR 2025)**, while packing local decay + global `NoPE` + L2-RBF distance scoring inside **every layer within one $D$-aligned attention kernel** that trims `~20%` of `Q/K` router parameters.

---

## 4. Known Limitations & Unrun Ablations

To keep the empirical boundary clear for researchers evaluating or extending this repo, the following experiments have **not yet been run** under single-L4 constraints:

1. **Matched Smaller-`qk_dim` Standard RoPE Baseline at `1.1B`**: We have not yet compared `epr_elastic_1b` against a standard RoPE GQA baseline configured with `qk_head_dim = 48, v_head_dim = 64` (same `-22M` parameter reduction without L2-RBF folding).
2. **Component-Wise Ablations at `1.1B` Scale**: Decay-only (`FoX`-style) vs. L2-RBF-only vs. full EPR has been ablated at `6.0M` (`v2.0`), not yet isolated at `1.1B`.
3. **Training-Free RoPE Scaling (`YaRN` / `Dynamic NTK`) on `TinyLlama-1.1B`**: Track B compared against unscaled `TinyLlama-1.1B` (`base_1b_cpt` control); `YaRN` and `Dynamic NTK` were benchmarked at `6.0M`, not yet evaluated side-by-side on `TinyLlama-1.1B` `4K` PPL and `Passkey`.
4. **Multi-Billion-Token Convergence & Surgical Global-Head Wakeup**: Track A (`1.1B`) covers only `4.92M` tokens (`1` seed), and Track B (`9.83M` tokens) leaves the retrofitted global `NoPE` head inactive on `Passkey` (`0%`) with `+25%` in-domain PPL. Testing `1B–10B+` token training and lower-barrier `v0_init` / synthetic retrieval mixtures to wake up the surgical `NoPE` head is the top open next step.

---

## 5. Quick Start

```bash
# 1. Run 9-pillar mathematical, causality, stateful/paged KV-cache, HF wrapper & CUDA/Triton audit
python3 audit_all.py

# 2. v3.0 Industrialization & 1.1B Suite (CUDA GPU: Triton PagedAttention, 8K Sparse BlockMask & 1.1B Benchmarks)
python3 bench_paged_and_sparse.py
python3 eval_1b_industrial.py

# 3. Controlled 6M research & ablation suite (WikiText-2)
python3 train.py config/train_wikitext2_colab_scale.py --out_dir=out-6m-epr-elastic --use_epr=True --use_elastic_rbf=True
python3 eval_extrapolation.py out-6m-epr-elastic --lengths=256,512,1024,2048
python3 eval_kv_eviction.py out-6m-epr-elastic
```

---

## 6. Origin, Literature Attribution & AI Collaboration Disclosure

- **Independent Conceptual Origin**: The core hypotheses—bounded Euclidean distance scoring, key-adaptive capture width, content-driven decay, zero-value attention sinks, and intra-layer zero-decay global heads—were conceived independently by the author prior to reading the concurrent/prior papers cited in Section 3.
- **Post-Hoc Literature Credit**: Mathematical equivalences and convergent relationships with `Softmax1`, `FoX`, `DuoAttention`, `iRoPE / Gemma 3-4`, `gpt-oss`, and `ICLR/ICML 2026` sink analyses were identified during subsequent AI-assisted literature auditing and cited in [`CITATION.bib`](CITATION.bib).
- **Transparent AI Collaboration**: The human author originated the conceptual hypotheses, steered pruning/refinement decisions, and directed validation; AI assistants (`Gemini` / `Antigravity`) formalized the `d_r + d_g + 2 == D` algebraic folding and parameter formula, implemented the PyTorch/`FlexAttention`/`@triton.jit` PagedAttention & HuggingFace surgery codebase and 9-pillar audit suite, conducted literature cross-checks, and ran GPU benchmarks.
- **License**: MIT License (preserving Andrej Karpathy's original `llama2.c` copyright; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

```bibtex
@misc{dracenw2026epr,
  title        = {EPR Attention: A Geometry-Folded, Parameter-Saving Long-Context Attention Architecture},
  author       = {Dracen-W},
  year         = {2026},
  howpublished = {\url{https://github.com/Dracen-W/epr-attention}},
  note         = {Built on karpathy/llama2.c and the Meta Llama 2 architecture}
}
```
