# Fuzzy layer replacement (worktree: `worktree-fuzzy-replacement`)

Replace components of a pretrained network with a fuzzy inference block, matching the original component's activations layer by layer, then measure what the replacement costs in the task metric. The replacement scaffolding follows the staged matching of **Network of Theseus** (Subramaniam, Conwell, Katz, Barbu, Cheung; arXiv:2512.04198; code at github.com/vsubramaniam851/net-convert). The fuzzy block is our own design; the paper uses ordinary neural modules and does not use fuzzy logic.

This directory runs alongside `experiments/fuzzy-language-model`, which trains an all-fuzzy language model from scratch. Nothing here reads or writes that directory.

## Goals

1. **ResNet-18 (ImageNet).** Replace a component (for example the classifier head or a residual block) with a fuzzy block; report top-1 change. **Status: not run.** Weights are downloaded and verified (`MODELS.md`). No labelled image dataset is on this machine. A CIFAR-10 or ImageNet-validation subset needs approval before it is downloaded.
2. **Pythia-14M.** Replace one GPT-NeoX MLP with a fuzzy block; report held-out next-token cross-entropy change. **Status: first run complete (seed 0); see results below.**

## Method (Pythia stage)

- **Model.** `EleutherAI/pythia-14m` at revision `cf967c0a…`, frozen. 6 layers, width 128, 14.07M parameters.
- **Replaced component.** `layers[L].mlp`, the MLP with 128 → 512 → 128 and GELU. GPT-NeoX uses a parallel residual, so the MLP takes `LayerNorm(h)`; the fuzzy block has the same input and output shape and drops in unchanged.
- **Fuzzy block** (`fuzzy.py`, `TSKFuzzyFFN`). Takagi–Sugeno–Kang form with K rules:
  - firing `f_k(x) = exp(-||x − c_k||² / (2σ_k²))`, Gaussian membership on the input;
  - normalized weights `w̄_k = f_k / Σ_j f_j`, computed as a softmax over the log-firing values, so the rules form a partition of unity;
  - output `y(x) = Σ_k w̄_k (A_k x + b_k)`, a linear consequent per rule.
  - Parameters: `K·(d² + d) + 2K` for `d = 128`. For K = 4 that is 66,564 + 8 versus 131,712 in the teacher MLP.
- **Objective** (`pythia_stage.py`). Teacher-forced on TinyStories training text, per token:
  `loss = (1 − linearCKA(ŷ, y)) + mean((ŷ − y)²) / mean(y²)`, where `y` is the original MLP output on the same token.
  The replacement never sees the next-token label. Only the fuzzy block is trained.
- **Evaluation.** Every 100 steps the fuzzy block is spliced into the model and next-token cross-entropy is measured on the same validation windows as the unmodified model. The validation slice is the first 400k characters of TinyStories-V2 valid, 256-token windows, 32 windows. Units are nats per token. The teacher is the same model with the original MLP.
- **Optimizer.** AdamW, lr 1e-3, cosine decay to zero, batch 8 × 256 tokens, grad clip 1.0, 4000 steps, seed 0.

## Reproduce

```bash
cd experiments/fuzzy-replacement
uv sync
uv run --with pytest pytest -q test_fuzzy.py
uv run python pythia_stage.py --layer 3 --rules 4 --steps 4000 --name pythia-L3-K4
uv run python make_dashboard.py --run pythia-L3-K4
```

`pythia_stage.py` reads TinyStories from `$GRAD_SCHOOL_DATA/tinystories/` (default: the main checkout's `data/`). Outputs go to `runs/<name>/`: `config.json`, `log.jsonl` (one row per evaluation), `status.json` (live state), `summary.json`, and `fuzzy_ffn.pt` (gitignored checkpoint).

## Results: Pythia-14M, layer 3, K = 4, seed 0

Teacher held-out cross-entropy is 3.6310 nats/token on the 400k-character slice (32 windows of 256 tokens). Gap = fuzzy − teacher. All four runs: seed 0, 4000 steps, the same data and optimizer.

| run | layer L | rules K | fuzzy params | fuzzy CE | gap (nats) | gap (% of teacher) | train linear CKA | train rel. MSE |
|---|---|---|---|---|---|---|---|---|
| pythia-L1-K4 | 1 | 4 | 66,564 | 3.7747 | 0.1437 | 3.96% | 0.948 | 0.088 |
| **pythia-L3-K4** | 3 | 4 | 66,564 | 3.6994 | 0.0684 | 1.88% | 0.979 | 0.048 |
| pythia-L5-K4 | 5 | 4 | 66,564 | 3.7331 | 0.1021 | 2.81% | 0.995 | 0.028 |
| pythia-L3-K8 | 3 | 8 | 133,128 | 3.6725 | 0.0415 | 1.14% | 0.986 | 0.033 |

Readings, with the seed-0 caveat:

- **Replacing the MLP of layer 3 with four rules costs 1.9% held-out loss while using half the MLP's parameters.** The gap was still shrinking at step 4000 (0.0728 at step 2000, 0.0684 at step 4000), so this run is not converged.
- **Doubling the rules (K = 8) halves the gap** to 1.1%, at the cost of doubling the fuzzy block's parameters to about the teacher's size (133k vs 132k). Not a free result: it is a parameter-count tradeoff, not a more efficient block.
- **Matching metrics and the task metric disagree on layer 5.** Layer 5 has the highest training CKA (0.995) and the lowest relative MSE (0.028), yet its held-out gap (2.8%) is worse than layer 3's. Activation match on training batches does not predict the next-token cost by itself. Layer choice has to be decided on the task metric.
- **Layer 1 is the worst placement** (3.96%). Earlier layers appear to be harder to replace with this block.

None of these four runs was pre-registered, and each is a single seed. The ranking above describes seed 0 only. (A separate 40-step smoke run checked that the pipeline works; its output was deleted and is not reported.)

## Pre-registered predictions: multi-seed check of the two best configurations (registered 2026-12-13, before any new run)

Scope: L3-K4 and L3-K8, seeds 0–9 (ten seeds, the repo protocol), same settings as above. Scored on the held-out gap at step 4000.

1. **L3-K4 mean gap lies between 0.05 and 0.09 nats** (60%).
2. **L3-K8 mean gap is below L3-K4 mean gap** (90%), and between 0.4× and 0.8× of it (55%).
3. **Seed standard deviation of the L3-K4 gap is below 0.02 nats** (70%).
4. **No seed has a gap above 0.12 nats for L3-K4** (75%).

Scoring rule: a prediction is "right" only if the stated interval holds on the ten-seed mean (or on every seed, for 4). Results go in the README whichever way they fall.

## Pre-registered predictions: all six MLPs replaced (registered before any run of `multi_stage.py`)

Scope: every MLP in Pythia-14M (layers 0–5) replaced by a K = 4 TSK Gaussian block; attention is not replaced. Two schedules, seed 0, 2000 steps per block:

- **progressive** (the paper's default): block t is trained with blocks 0..t−1 already spliced in; its target is the original MLP applied to the input the replaced prefix produces.
- **independent**: every block is trained on the original model's inputs and spliced in at the end.

1. **Full progressive replacement has a held-out gap below 0.5 nats** (65%).
2. **The full-replacement gap is larger than the single-layer L3-K4 gap of 0.068** (85%): errors compound across layers.
3. **Progressive has a smaller full-replacement gap than independent** (60%), because each block sees the inputs it will actually receive.

## Results: ten-seed check (seeds 0–9), and all six MLPs replaced

**Ten seeds, held-out gap at step 4000 (nats/token; teacher 3.631):**

| config | mean gap | sd | min | max | mean train CKA |
|---|---|---|---|---|---|
| L3-K4 | 0.0698 | 0.0035 | 0.0661 | 0.0781 | 0.9785 |
| L3-K8 | 0.0423 | 0.0022 | 0.0402 | 0.0464 | 0.9857 |

Scoring of the pre-registered predictions: **all four held.**
1. L3-K4 mean gap 0.0698, inside [0.05, 0.09]. ✔
2. L3-K8 mean gap 0.0423 is below L3-K4, and 0.61× of it, inside [0.4, 0.8]. ✔
3. L3-K4 seed sd 0.0035, below 0.02. ✔
4. Largest L3-K4 seed gap 0.078, below 0.12. ✔

The single-seed numbers in the sweep table above fall within these ranges (seed 0 gave 0.0684 and 0.0415). Seed-to-seed variation is small next to the difference between configurations.

**All six MLPs replaced (K = 4, seed 0, 2,000 steps per block; attention untouched; 12,000 steps total):**

| schedule | held-out gap (nats) | % of teacher |
|---|---|---|
| progressive | 0.7208 | 19.9% |
| independent | 0.7743 | 21.3% |

Progressive gap by block: 0.20 after block 0, 0.31 after 1, 0.47 after 2, 0.53 after 3, 0.61 after 4, 0.72 after 5.

Scoring of the all-layer predictions: 1 wrong, 2 right, 3 right.
1. Progressive gap below 0.5: **wrong** (0.72). The gap passes 0.5 at block 2.
2. Larger than the single-layer L3-K4 gap of 0.068: **right**.
3. Progressive below independent: **right**, by 0.05 nats on one seed. That is not enough to claim the schedule matters; it needs seeds.

**All six MLPs replaced, ten seeds (0–9; K = 4; 12,000 steps each):**

| schedule | mean gap | sd | min | max | % of teacher (mean) |
|---|---|---|---|---|---|
| progressive | 0.7006 | 0.0158 | 0.678 | 0.721 | 19.3% |
| independent | 0.7787 | 0.0210 | 0.744 | 0.805 | 21.4% |

Paired by seed, progressive is lower on 10 of 10 seeds, by 0.05–0.10 nats (mean 0.078). The seed spreads do not overlap, so the schedule difference is not a seed effect at this sample size. Progressive is the default for a reason here.

Ten-seed runs use `run_all_seeds.sh`. The independent runs were first written under a mistyped name (`pythia-all-inde-K4-s*`), which was renamed to `pythia-all-ind-K4-s*` after the sweep finished; their contents are unchanged.

Reading: replacing one block costs about 2%, and replacing all six costs about 20%. The loss compounds across blocks, so the single-block result does not extrapolate linearly to full replacement.

## Pre-registered predictions: parameter sweep, all six MLPs (registered before any K ≠ 4 all-six run)

Parameter count per block is K · 16,641 (d = 128: A_k 16,384, b_k 128, centers 128, log-width 1). The original MLP has 131,712. So K = 8 (133,128 per block, +1.1%) is the count-matched point; K = 2, 8, 16 run for both schedules, seed 0, 2,000 steps per block. K = 4 is the existing run.

1. **Progressive K = 8 has a gap at least 0.2 nats below progressive K = 4 (0.72)** (60%).
2. **Progressive gap falls monotonically with K** over K = 2, 4, 8, 16 (60%).
3. **Progressive K = 8 stays above 0.3 nats**: matching the parameter count does not close the gap (65%).
4. **Progressive is below independent at every K tested** (70%).

If any of these holds, the matched-count configuration gets ten seeds before it is reported.

**Results (seed 0; teacher 3.631; "params" = total over six blocks, teacher total 790,272):**

| K | params per block | total params / teacher | progressive gap | independent gap |
|---|---|---|---|---|
| 2 | 33,282 | 0.25× | 0.915 (25.2%) | 1.016 (28.0%) |
| 4 | 66,564 | 0.51× | 0.721 (19.9%) | 0.774 (21.3%) |
| **8** | 133,128 | **1.01×** | **0.521 (14.3%)** | 0.575 (15.8%) |
| 16 | 266,256 | 2.02× | 0.391 (10.8%) | 0.433 (11.9%) |

Scoring:
1. Progressive K=8 is 0.2001 below K=4 at the level of the table: the drop is 0.7208 − 0.5209 = 0.1999, **missed the 0.2 threshold by 0.0001** (scored wrong on the letter).
2. Progressive gap falls monotonically with K: **right**.
3. Progressive K=8 stays above 0.3 nats (0.52): **right**.
4. Progressive is below independent at every K tested: **right**.

Reading: matching the parameter count (K = 8, 1.01×) brings the all-six gap from about 20% to about 14% of teacher loss, but does not close it. Doubling again to 2× gets to about 11%. The gap keeps shrinking with parameters, with diminishing returns, and the progressive schedule stays ahead of independent at every size.

Ten seeds for progressive K=8 (`run_prog_k8_seeds.sh`) were triggered by predictions 2–4 holding, per the registration above.

**Ten-seed result, progressive K = 8 (seeds 0–9):** mean gap **0.529** nats (sd 0.016; range 0.501–0.559; 14.6% of teacher). Per seed: 0.521, 0.533, 0.559, 0.545, 0.501, 0.531, 0.539, 0.515, 0.528, 0.519.

Against the ten-seed progressive K = 4 mean (0.701), K = 8 is 0.17 nats lower, not the 0.2 the seed-0 prediction assumed, so prediction 1 is scored as missed on the ten-seed comparison as well. Prediction 3 (stays above 0.3) holds on every seed. The seed-0 numbers in the table above were representative: the ten-seed mean differs from seed 0 by 0.008 nats.

Seed 5 through seed 9 ran slowly for several hours while the Mac was under load from another job and a security agent; that did not change the results. The seed runs are identical in configuration apart from the seed.

## Pre-registered predictions: cheaper consequent parameterizations (registered before any run of these)

Two cheaper consequents replace the dense `A_k` (still the same Gaussian partition, all six MLPs, progressive schedule, seed 0, 2,000 steps per block):
- **low-rank** `A_k = U_k V_k^T`, rank r: K · (256r + 257) params per block.
- **diagonal** `A_k = diag(a_k)`: K · 385 params per block.

Budgets against the original MLP's 131,712 per block (per-block ratio in brackets):

| config | params per block | ratio |
|---|---|---|
| dense K=8 (existing, seed 0 gap 0.521) | 133,128 | 1.01× |
| low-rank r=32, K=16 | 135,184 | 1.03× |
| low-rank r=8, K=64 | 147,520 | 1.12× |
| diagonal K=320 | 123,200 | 0.94× |
| low-rank r=16, K=16 | 69,808 | 0.53× |
| diagonal K=128 | 49,280 | 0.37× |
| low-rank r=8, K=16 | 36,880 | 0.28× |

Predictions:
1. **Low-rank r=32, K=16 has a gap within 0.05 of dense K=8 (≤ 0.57)** (50%).
2. **Diagonal K=320 (0.94×) has a larger gap than low-rank r=32, K=16** (65%).
3. **Low-rank r=8, K=16 (0.28×) has a gap above 0.6** (60%).
4. **Diagonal K=128 (0.37×) has a gap above 0.7** (55%).
5. **At about 1× budget, no alternative beats dense K=8 (0.521) by more than 0.02 nats** (65%).

Scoring is on seed 0. Any config that scores as predicted gets ten seeds before it is reported.

**Results (seed 0, progressive, all six MLPs; `run_cheap_screen.sh`):**

| config | params per block / teacher | gap (nats) | last-block train CKA | last-block train rel. MSE |
|---|---|---|---|---|
| dense K=8 (reference) | 1.01× | 0.521 | 0.995 | 0.022 |
| low-rank r=32, K=16 | 1.03× | 0.601 | 0.996 | 0.026 |
| low-rank r=8, K=64 | 1.12× | 0.696 | — | — |
| low-rank r=16, K=16 | 0.53× | 0.756 | — | — |
| low-rank r=8, K=16 | 0.28× | 0.936 | — | — |
| diagonal K=320 | 0.94× | 4.461 | 0.983 | 0.102 |
| diagonal K=128 | 0.37× | 3.691 | — | — |

(The dense K=4 reference is 0.721 at 0.51×. "—" means that run didn't log the last-block fit values in this summary; they are in `log.jsonl`.)

Scoring:
1. Low-rank r=32, K=16 has gap 0.601, **not** within 0.05 of dense K=8 (needed ≤ 0.57). Missed by 0.03: **wrong**.
2. Diagonal K=320 (4.46) is above low-rank r=32, K=16 (0.60): **right**.
3. Low-rank r=8, K=16 (0.94) is above 0.6: **right**.
4. Diagonal K=128 (3.69) is above 0.7: **right**.
5. At about 1× budget, nothing beats dense K=8 by more than 0.02 (both low-rank r=32 and diagonal K=320 are worse): **right**.

Reading. At matched parameters, dense consequents beat low-rank by 0.08 nats, and low-rank at r=32 is close to dense. Low-rank loses a lot of accuracy when cut to r=8 or r=16. Diagonal consequents are far worse, even though their training CKA is high (0.98). A plausible explanation is that CKA is invariant to scale, so the diagonal blocks can match the directions of the MLP output while getting its magnitude wrong, and the error compounds across six blocks. That is a hypothesis. One way to test it is a single-block diagonal run, which would show whether the problem is capacity or compounding. I have not run that test.

## Pre-registered predictions: single-block diagonal test (registered before the run)

Question: is the diagonal failure a capacity limit, or does it compound across the six blocks? Test: diagonal consequent in **one** block (layer 3 only), seed 0, the same settings as the single-block runs. Reference single-block dense results: K=4 gap 0.068 (ten seeds), K=8 gap 0.042 (ten seeds).

1. **Single-block diagonal K=320 (0.94× of one MLP) has a gap below 0.2 nats** (65%). If so, the all-six failure is mostly compounding, not capacity.
2. **Single-block diagonal K=320 has a gap above 0.042** (the dense K=8 single-block value) (80%).
3. **Single-block diagonal K=128 (0.37×) has a gap below 0.1 nats** (55%).

If prediction 1 holds and the all-six diagonal gap is still about 4.5, the compounding explanation is supported and the next step is a single-block test on other layers. If prediction 1 fails, capacity is the more likely cause.

**Results (seed 0, layer 3 only, 4000 steps; `single-L3-diag-*`):**

| block | params | gap (nats) | train CKA | rel. MSE |
|---|---|---|---|---|
| diagonal K=320 | 123,200 (0.94×) | **0.168** | 0.969 | 0.097 |
| diagonal K=128 | 49,280 (0.37×) | 0.226 | 0.961 | 0.121 |
| dense K=8 (ten-seed mean, reference) | 133,128 (1.01×) | 0.042 | — | — |

Scoring:
1. Diagonal K=320 single-block gap 0.168 is below 0.2: **right**.
2. It is above 0.042: **right**.
3. Diagonal K=128 single-block gap 0.226 is above 0.1, not below: **wrong**.

Reading. A single diagonal block is already about four times worse than a dense block at the same budget (0.17 vs 0.04). So the diagonal form has a capacity cost on its own, and this is not only a compounding effect. The all-six gap of 4.46 is much larger than six single-block costs added together (roughly 6 × 0.17 ≈ 1.0), so errors also compound across blocks, and more than additively. Both explanations hold to some degree. Single-block tests on the other layers, and a ten-seed check on this block, are the next steps if this line is pursued.

## Pre-registered predictions: single-block diagonal at layers 1 and 5 (registered before the run)

Same settings as the layer 3 single-block test: one block, seed 0, 4000 steps. Each layer gets a diagonal K=320 (0.94×) run and a dense K=8 (1.01×) run at the same budget, so the comparison is matched within each layer. Layer 3 reference (seed 0): diagonal 0.168, dense K=8 ten-seed mean 0.042.

1. **Diagonal K=320 gap is larger at layer 1 than at layer 3 (0.168)** (60%).
2. **Diagonal K=320 gap is smaller at layer 5 than at layer 1** (55%).
3. **Dense K=8 is below diagonal K=320 at both layers 1 and 5** (85%).

**Results (seed 0, single block, 4000 steps, budget 0.94× diagonal vs 1.01× dense):**

| layer | diagonal K=320 gap | dense K=8 gap | diagonal ÷ dense |
|---|---|---|---|
| 1 | 0.157 | 0.081 | 1.9× |
| 3 | 0.168 | 0.042 (ten-seed mean) | ~4× |
| 5 | 0.473 | 0.061 | 7.7× |

Scoring:
1. Diagonal at layer 1 (0.157) is **below** layer 3 (0.168), not above: **wrong**.
2. Diagonal at layer 5 (0.473) is **above** layer 1 (0.157), not below: **wrong**.
3. Dense K=8 is below diagonal K=320 at both layers 1 and 5: **right**.

Reading. The diagonal penalty depends on depth. It is small at layer 1 and grows sharply at layer 5, the last block before the output head. Dense consequents show no such penalty (0.04 to 0.08 at every layer tested). So the diagonal form is not uniformly weaker: it fails where the output has to be most precise. I have not measured per-layer contributions to the all-six diagonal gap, so the link between this and the all-six result is unverified. Layers 0, 2 and 4 are untested.

## Pre-registered predictions: ten-seed check, single-block diagonal K=320 at layer 3 (registered before the run)

Seeds 1–9 (seed 0 exists: 0.168). Same settings: one block, progressive, 4000 steps.

1. **Ten-seed mean gap between 0.12 and 0.22 nats** (60%).
2. **Seed standard deviation below 0.03 nats** (70%).
3. **Ten-seed mean above the dense K=8 ten-seed mean (0.042)** (90%).

**Result (seeds 0–9):** mean gap **0.1672**, sd 0.0035, range 0.161–0.173. Per seed: 0.168, 0.170, 0.169, 0.164, 0.161, 0.173, 0.164, 0.169, 0.167, 0.168. Scoring: 1 **held** (0.167 is inside 0.12–0.22), 2 **held** (sd 0.0035), 3 **held** (0.167 against 0.042). The single-block diagonal penalty at layer 3 is real and stable across seeds, not a seed effect.

## Pre-registered predictions: membership functions, single block (registered before the run)

Membership types (all normalized through the same softmax partition, dense consequent, K = 8):
- **gaussian** (current): log f = −u/2, with u the squared distance scaled by σ².
- **cauchy** (heavy tails): log f = −log(1 + u).
- **bell** (generalized, learned shape b per rule): log f = −log(1 + u^b).

Test: layer 3, seed 0, 4000 steps, against the Gaussian reference 0.0415 (seed 0; ten-seed mean 0.042).

1. **Cauchy is within 0.01 of Gaussian** (gap ≤ 0.052) (45%).
2. **Bell beats Gaussian by at least 0.005** (gap ≤ 0.036) (40%).
3. **At least one alternative beats Gaussian** (30%).

Any membership that beats Gaussian by 0.005 or more gets ten seeds on the single block, then the all-six check, before it is reported.

**Results (layer 3, K = 8, seed 0, 4000 steps):**

| membership | params | gap | vs Gaussian |
|---|---|---|---|
| gaussian (reference, seed 0) | 133,128 | 0.0415 | — |
| cauchy | 133,128 | 0.0625 | +0.021 (worse) |
| bell (learned shape) | 133,136 | 0.0560 | +0.015 (worse) |

Scoring: 1 (Cauchy within 0.01) **missed**, Cauchy is 0.021 worse. 2 (bell beats Gaussian by 0.005) **missed**, bell is 0.015 worse. 3 (at least one alternative wins) **missed**.

Reading. On this block, the Gaussian membership is the best of the three. Heavier tails (Cauchy) and a learned bell shape both lose accuracy, so the extra flexibility does not help here. The result is a single seed, so it does not rule out a small difference, but the gaps are large relative to the seed spread seen for Gaussian (sd 0.002). No alternative is carried forward. Gaussian stays the default.

## Pre-registered predictions: end-to-end fine-tuning, progressive K = 8 checkpoints (registered before the run)

Post-step to the count-matched all-six run. The six spliced blocks come from `runs/pythia-all-prog-K8/` (seed 0). Every parameter is trained with next-token cross-entropy on TinyStories training text, AdamW, lr 3e-5 with cosine decay, batch 8 × 256, 2,000 steps. Held-out windows are the same 32 as the matching runs. Control: the original model, same schedule, gap measured against the fixed original teacher.

0. **Sanity: before training, the spliced model's gap is 0.521 (±0.005)**, reproducing the matching run (99%). If not, the checkpoint loading is wrong and no training result is reported.
1. **After fine-tuning, the fuzzy model's gap is below 0.2 nats** (50%).
2. **The control's held-out CE falls by at least 0.02 nats** (TinyStories adaptation alone) (55%).
3. **The fuzzy model's gap at the final step is below its gap at step 250** (85%).

**Results (seed 0, 2,000 steps, lr 3e-5 cosine; held-out CE on the same 32 windows):**

| step | fuzzy model | control (original model fine-tuned) | gap vs control |
|---|---|---|---|
| 0 | 4.152 | 3.631 (fixed original, no training) | 0.521 |
| 250 | 2.991 | 2.690 | 0.301 |
| 2000 | 2.658 | 2.449 | **0.209** |

Scoring:
0. Sanity: the spliced model starts at gap 0.5209, reproducing the matching run. **Held.**
1. Fine-tuned fuzzy gap below 0.2: the correct baseline is the fine-tuned control, and the gap there is 0.209. **Missed by 0.009.** (Against the fixed teacher the gap is negative, −0.97, which says nothing about the replacement, because the teacher itself adapted to TinyStories. My prediction used the wrong baseline and I should have said so when registering it.)
2. Control's held-out CE falls by at least 0.02: it falls by 1.18 (3.631 to 2.449). **Held.** The fixed teacher is not a valid baseline after training; TinyStories adaptation alone accounts for most of the drop.
3. Fuzzy gap at the final step lower than at step 250: **held** (2.658 against 2.991 against the fixed teacher; the gap to the control also falls, 0.30 to 0.21).

Reading. End-to-end fine-tuning closes most of the matching gap. The six-block replacement at the original parameter count goes from 0.52 nats behind the teacher (matching only) to 0.21 nats behind a fine-tuned original, on the same data and steps. The remaining gap is still open at step 2000 and falling, so more steps may close more of it. One seed, one schedule, one learning rate. The control shows that training the original on this data is the larger effect, so the fuzzy model's result should be read as "0.21 nats behind a fine-tuned original".

## Pre-registered predictions: ResNet-18 classifier head replacement (registered before the run)

Setup. Pretrained torchvision ResNet-18 (IMAGENET1K_V1, pinned in `MODELS.md`). The 100 classes of the mini-ImageNet test split (5,000 ImageNet-validation images, 50 per class) are the task. The teacher head is the 512→1000 linear layer restricted to those 100 classes; top-1 is over the 100. Replaced component: that head, as a TSK block (512 → 100, dense consequents) with K ∈ {1, 2, 4, 8}. K=1 is an affine map, the count-matched control with no fuzzy structure. Original head: 51,300 parameters; K=1 adds centers and widths; K=8 is about 8× the original.

Fit/test split. The 5,000 images are split 25/25 per class (seeded). Matching uses only the teacher's 100 logits on the fit half, never labels. Accuracy and agreement are measured on the held-out half. Both halves come from the same downloaded test split, so this is not an independent split from the source data; it is disclosed as a limitation.

Predictions:
0. **Sanity: teacher restricted top-1 on the held-out half is at least 0.85** (75%). If not, the label mapping is wrong and nothing downstream is reported.
1. **K=2 head is within 2 points of the teacher's top-1** (50%).
2. **K=1 (affine) head is at least 1 point below K=2** (60%). Fuzzy structure should help at equal-ish parameter count, which is a weak test since K=2 is about twice the parameters.
3. **K=8 agreement with the teacher's predictions is at least 0.95** (50%).

**Results (seed 0; 2,500 held-out images; teacher 100-class head top-1 = 0.8824):**

| K | params | top-1 | drop vs teacher | agreement with teacher | fit CKA |
|---|---|---|---|---|---|
| 1 (affine) | 51,813 (≈ original 51,300) | 0.8828 | −0.0004 | 0.9896 | 0.9999 |
| 2 | 103,626 (2.0×) | 0.8812 | +0.0012 | 0.9952 | 0.9999 |
| 4 | 207,252 (4.0×) | 0.8816 | +0.0008 | 0.9948 | 0.9999 |
| 8 | 414,504 (8.0×) | 0.8816 | +0.0008 | 0.9956 | 1.0000 |

Scoring:
0. Sanity: teacher top-1 0.882 ≥ 0.85. **Held** (the label mapping is correct).
1. K=2 within 2 points of the teacher: drop 0.0012. **Held.**
2. K=1 at least 1 point below K=2: K=1 is 0.0016 *higher*. **Missed.**
3. K=8 agreement ≥ 0.95: 0.9956. **Held.**

Reading. This test cannot show a benefit from fuzziness, and the miss is why. The teacher head is already linear in the pooled features, so the affine K=1 block represents it exactly, and every K recovers nearly the same map. Agreement rises slightly with K (0.990 to 0.996), but top-1 does not change beyond noise. The honest conclusion is that a linear head is the wrong place to test a fuzzy replacement. A meaningful ResNet test needs a nonlinear component inside the network, such as a residual block in layer 3 or 4, where a linear-only replacement cannot match the teacher exactly.

Limitations. The fit and held-out halves come from the same downloaded test split. Fitting uses only teacher logits, but the images are shared. A cleaner version would fit on ImageNet training images (a train shard of `timm/mini-imagenet` is about 485 MB and needs approval). Results are one seed.

## Pre-registered predictions: sequential back-to-front replacement of ResNet-18 blocks (registered before the run)

Scope. The eight BasicBlocks, replaced one per stage from the end (`layer4.1`) back to the start (`layer1.0`). Each replacement is a TSK block over the 3×3 patch around each position (9·C_in inputs, C_out outputs, dense consequents, K = 2, about parameter-matched to the block's residual branch). The block's shortcut (identity or downsample) is kept. Linear parts stay: conv1 and bn1 at inference, average pooling, and the restricted 100-class head. The ReLU and max-pool have no parameters and are kept as-is. Fitting uses teacher activations only (the input to each block is the teacher's prefix, so targets do not depend on later replacements), with the teacher's residual branch as the target. Same 25/25 fit/test split as the head test; teacher held-out top-1 0.8824.

Predictions:
1. **After all eight blocks are replaced, held-out top-1 is within 2 points of the teacher** (≤ 0.862) (45%).
2. **After the first stage (`layer4.1`), top-1 is within 1 point of the teacher** (≥ 0.872) (65%).
3. **Each block's held-out branch CKA is at least 0.95** (60%).
4. **Accuracy drops non-monotonically but overall**: the final stage has the lowest top-1 (60%).

**Results (seed 0, K = 2, 1500 steps per block; teacher top-1 0.8824):**

| stage | block | fuzzy params / teacher branch | held branch CKA | held rel. MSE | top-1 | agreement |
|---|---|---|---|---|---|---|
| 1 | layer4.1 | 4.73M / 4.72M | 0.756 | 0.518 | 0.837 | 0.885 |
| 2 | layer4.0 | 2.36M / 3.54M | 0.847 | 0.352 | 0.778 | 0.813 |
| 3 | layer3.1 | 1.18M / 1.18M | 0.767 | 0.210 | 0.738 | 0.762 |
| 4 | layer3.0 | 0.59M / 0.88M | 0.813 | 0.321 | 0.602 | 0.618 |
| 5 | layer2.1 | 0.30M / 0.29M | 0.752 | 0.237 | 0.509 | 0.524 |
| 6 | layer2.0 | 0.15M / 0.22M | 0.763 | 0.350 | 0.293 | 0.304 |
| 7 | layer1.1 | 0.08M / 0.07M | 0.789 | 0.222 | 0.288 | 0.296 |
| 8 | layer1.0 | 0.08M / 0.07M | 0.920 | 0.130 | 0.217 | 0.220 |

Scoring:
1. Final top-1 within 2 points of the teacher (≥ 0.862): final 0.217. **Missed.**
2. After stage 1, top-1 within 1 point (≥ 0.872): 0.837. **Missed.**
3. Every block's held branch CKA ≥ 0.95: range 0.75–0.92. **Missed.**
4. Final stage has the lowest top-1: 0.217 is the minimum. **Held.**

Reading. The method fails as configured. The main problem is the fit: each block's branch is approximated poorly (CKA 0.75–0.92, relative MSE 0.13–0.52), and the errors compound. Accuracy falls at every stage, not gradually. Stage 1 alone already costs 4.6 points, and the first block fitted to clean inputs is the one that breaks down when later stages see its output.

Possible causes, not yet tested: (a) K = 2 is too few rules to represent a nonlinear residual branch over 4,608-dimensional patch inputs, so the TSK block reduces close to a single linear patch map; (b) 1,500 steps on 4,096 tokens per step is too little for the larger blocks; (c) the back-to-front order means a block's targets never see upstream error, so the fit is never corrected during training. The next test should separate (a) and (b) on one block, layer4.1, with K = 8 and longer training.

Limitations. Held-out and fit halves come from the same test split. One seed. The branch parameter count for layer4 blocks is approximately count-matched, but these are dense consequents over 9·C inputs, so the affine part alone is large.

## Pre-registered predictions: front-to-back (progressive forward) ResNet-18 replacement (registered before the run)

Same blocks, K = 2, 1500 steps, same split and seed as the back-to-front run (teacher 0.8824). The order is now layer1.0 first. Each block is fitted to the teacher's branch on the input from the already-replaced prefix, so the fit can correct upstream error.

1. **Final top-1 (all eight replaced) is at least 0.3 higher than back-to-front's 0.217** (70%).
2. **After stage 1 (layer1.0), top-1 is at least 0.87** (55%).
3. **Final top-1 is at least 0.5** (45%). Full replacement still costs a lot at K = 2.
4. **Top-1 falls monotonically across stages, allowing 0.5 points of noise per stage** (65%).

**Results (seed 0, K = 2, 1500 steps per block; teacher top-1 0.8824):**

| stage | block | held branch CKA | held rel. MSE | top-1 | agreement |
|---|---|---|---|---|---|
| 1 | layer1.0 | 0.916 | 0.134 | 0.851 | 0.899 |
| 2 | layer1.1 | 0.814 | 0.213 | 0.772 | 0.797 |
| 3 | layer2.0 | 0.860 | 0.256 | 0.725 | 0.746 |
| 4 | layer2.1 | 0.820 | 0.181 | 0.638 | 0.651 |
| 5 | layer3.0 | 0.897 | 0.248 | 0.510 | 0.521 |
| 6 | layer3.1 | 0.846 | 0.180 | 0.376 | 0.377 |
| 7 | layer4.0 | 0.909 | 0.269 | 0.248 | 0.247 |
| 8 | layer4.1 | 0.887 | 0.249 | 0.167 | 0.168 |

Scoring:
1. Final top-1 at least 0.3 above back-to-front (0.217): final 0.167, which is 0.05 *below* it. **Missed.**
2. After stage 1, top-1 ≥ 0.87: 0.851. **Missed.**
3. Final top-1 ≥ 0.5: 0.167. **Missed.**
4. Monotone decline within 0.5 points per stage: **held.**

Reading. Ordering does not fix the problem. The progressive fit was supposed to let each block correct upstream error, but per-block fits stay at CKA 0.81–0.92 with relative MSE 0.13–0.27, and the errors still compound. The two orders end within 5 points of each other. The per-block fit quality is the common bottleneck, so the next test should address fit capacity and training length (K = 8, longer training) on one block, before any further ordering comparison.

## Pre-registered predictions: layer4.1 at K = 8, individual and progressive (registered before the run)

Reference individual K = 2 (layer4.1 alone, rest teacher; the back-to-front stage 1): held CKA 0.756, top-1 0.837.
Reference progressive K = 2 (front-to-back stage 8, layer4.1 last after the K = 2 prefix): held CKA 0.887, top-1 0.167.

- **Individual**: layer4.1 alone at K = 8 (rest teacher).
- **Progressive**: layers 1.0–4.0 replaced at K = 2 in front-to-back order, then layer4.1 at K = 8. This retrains the prefix, so it is a fresh run of the same stack.

Predictions:
1. **Individual K = 8 held branch CKA is at least 0.95** (40%).
2. **Individual K = 8 top-1 is at least 0.87** (50%).
3. **Progressive K = 8 top-1 is at least 0.2** (about 0.03 above the K = 2 reference) (40%).
4. **K = 8 raises held branch CKA over K = 2 by at least 0.03 in both cases** (55%).

**Results (seed 0, 1500 steps; layer4.1 at K = 8):**

| case | K (layer4.1) | params (layer4.1) | held branch CKA | held rel. MSE | top-1 |
|---|---|---|---|---|---|
| individual | 2 (reference) | 4.7M | 0.756 | 0.518 | 0.837 |
| individual | **8** | 18.9M | **0.756** | 0.516 | **0.833** |
| progressive | 2 (reference) | 4.7M | 0.887 | 0.249 | 0.167 |
| progressive | **8** | 18.9M | **0.888** | 0.244 | **0.169** |

The progressive K=2 reference is the front-to-back stage 8. The progressive rerun reproduces its first seven stages exactly, which confirms the run is deterministic.

Scoring:
1. Individual K=8 CKA ≥ 0.95: 0.756. **Missed.**
2. Individual K=8 top-1 ≥ 0.87: 0.833. **Missed.**
3. Progressive K=8 top-1 ≥ 0.2: 0.169. **Missed.**
4. K=8 raises CKA by ≥ 0.03 in both cases: +0.000 individual, +0.001 progressive. **Missed.**

**Linear bound (`diag_linear_bound.py`).** The best linear map from the 3×3 patch to layer4.1's teacher branch, fitted by ridge regression on the same fit half, reaches held CKA 0.752 and relative MSE 0.486. The TSK block reaches 0.756 and 0.52 at K=2, and 0.756 and 0.52 at K=8. So the fuzzy block on this layer performs at the level of a single linear patch map, and adding rules does not change that.

Reading. The failure is not capacity. Eight times more rules leaves the fit where it was, so the membership partition is not separating the inputs in a useful way. The most likely cause is that the Gaussian memberships over 4,608-dimensional patch inputs are close to uniform, so every rule contributes about the same linear map. That is a hypothesis; I have not measured the membership weights. Testing it would mean checking the spread of the normalized weights across inputs for a trained block, and it is the natural next step.

## Membership-spread check, layer4.1, K = 8 (predictions registered AFTER launch; the runs had already started)

Question: are the Gaussian memberships over the 4,608-dimensional patch inputs nearly uniform, so every rule contributes about the same linear map? Measured on held-out tokens of a block trained with the individual objective (1500 steps). Uniform weights give max-weight 0.125 and entropy log 8 = 2.08 nats. Width scales: 1 (current, sqrt(d) initial width), 0.25 and 0.1.

Predictions (made after launch, so weaker evidence than a pre-registration):
1. **At width scale 1, mean max-weight is between 0.15 and 0.35, and entropy is at least 0.9 × log 8** (60%): the partition is close to uniform.
2. **Narrower width raises mean max-weight by at least 0.1** (60%).
3. **Narrower width raises held CKA by at least 0.03 over 0.756** (35%).

**Result of the membership-spread check (logged after the run).** Measured on 256 held-out images, layer4.1, K = 8:

| width scale | held CKA | rel. MSE | mean max-weight | entropy (nats; uniform 2.08) | std of weights across tokens |
|---|---|---|---|---|---|
| 1 (current) | 0.756 | 0.516 | 0.341 | 1.14 | 0.0001 |
| 0.25 | 0.759 | 0.504 | 1.000 | 0.004 | 0.0000 |
| 0.1 | 0.755 | 0.523 | 1.000 | 0.002 | 0.0000 |

Scoring of the post-launch predictions:
1. At scale 1, max-weight in [0.15, 0.35] and entropy ≥ 1.87: max-weight 0.341 is in range, but entropy 1.14 is not. **Missed.**
2. Narrower width raises max-weight by ≥ 0.1: 0.34 → 1.00. **Held.**
3. Narrower width raises held CKA by ≥ 0.03: +0.003. **Missed.**

Reading. The memberships do not respond to the input. The weights vary by about 1e-4 across tokens at the default width, and at narrower widths every token selects the same rule. The block therefore computes a fixed linear map, whichever width is used. That accounts for the flat K-dependence and matches the linear bound.

## Standardized-input check (layer4.1, K = 8; predictions registered before the run)

Hypothesis: the patch features are large and non-negative, so the input-dependent part of the distance is swamped by the width. Standardizing each feature with fit-set mean and standard deviation should let the memberships respond to the input.

1. **Standardized inputs: weight std across tokens is at least 0.01** (60%).
2. **Standardized inputs: held CKA is at least 0.80** (45%).

**Result of the standardized-input check (logged after the run).** Standardized inputs, width scale 1: weight std across tokens 0.0100 (at the threshold; the input now matters); mean max-weight 0.139; entropy 2.075 against uniform 2.079; held CKA 0.773; relative MSE 0.470 (against 0.756 and 0.516 unstandardized).

Scoring: 1 (std across tokens ≥ 0.01): **held, at the threshold.** 2 (held CKA ≥ 0.80): 0.773. **Missed.**

Reading. Standardization makes the memberships respond to the input, but the partition is still almost flat across rules (entropy 2.075 of 2.079). The fit improves a little, and no more. The next idea is to sharpen the partition by narrowing the width on standardized inputs.

## Sharpened partition on standardized inputs (layer4.1, K = 8; predictions registered before the run)

Width scales 0.3 and 0.1 with standardized inputs.

1. **Scale 0.3: entropy below 1.5 nats** (55%): the partition sharpens.
2. **Scale 0.3: held CKA at least 0.80** (40%).

**Result (logged after the run).** Standardized inputs, K = 8, layer4.1:

| width scale | held CKA | rel. MSE | mean max-weight | entropy (uniform 2.079) | std across tokens |
|---|---|---|---|---|---|
| 1 | 0.773 | 0.470 | 0.139 | 2.075 | 0.0100 |
| 0.3 | **0.792** | **0.439** | 0.221 | 1.997 | 0.0419 |
| 0.1 | 0.768 | 0.483 | 0.491 | 1.413 | 0.1572 |

Scoring: 1 (scale 0.3, entropy < 1.5): entropy 1.997. **Missed.** 2 (scale 0.3, CKA ≥ 0.80): 0.792. **Missed**, by 0.008.

Reading. Narrowing the width on standardized inputs makes the partition input-dependent, and the best fit (scale 0.3, CKA 0.792) is the first case where the block beats the linear bound (CKA 0.752). Narrower still (0.1) makes the partition sharper but fits worse, so there is an interior optimum. The gain is small, and CKA is still well short of 0.95. Standardization and width help, but they don't make the block a good replacement on this layer yet.

## Pre-registered predictions: sequential replacement with standardized inputs and width 0.3 (registered before the run)

Same blocks, K = 2, 1500 steps, seed 0, teacher 0.8824. Changes from the unstandardized runs: each block's patch features are z-scored with statistics of its own input (fit half), and the initial membership width is 0.3 × sqrt(d_in). Compared with the earlier front-to-back run (stage 1 0.851, final 0.167) and back-to-front (stage 1 0.837, final 0.217).

Predictions:
1. **Front-to-back with standardization and width 0.3: stage 1 top-1 is at least 0.90** (35%).
2. **Front-to-back: final top-1 is at least 0.40** (35%).
3. **Front-to-back: every stage's top-1 is at least the earlier front-to-back run's value at that stage** (50%).
4. **Back-to-front with standardization and width 0.3: final top-1 is at least 0.40** (30%).

**Results (logged after the run; standardized inputs, width 0.3, K = 2, seed 0):**

| stage | block | front-to-back: top-1 | front-to-back, earlier unstandardized: top-1 | back-to-front: top-1 |
|---|---|---|---|---|
| 1 | layer1.0 / layer4.1 | 0.873 | 0.851 | 0.850 |
| 2 | layer1.1 / layer4.0 | 0.840 | 0.772 | 0.788 |
| 3 | layer2.0 / layer3.1 | 0.784 | 0.725 | 0.749 |
| 4 | layer2.1 / layer3.0 | 0.730 | 0.638 | 0.616 |
| 5 | layer3.0 / layer2.1 | 0.604 | 0.510 | 0.519 |
| 6 | layer3.1 / layer2.0 | 0.481 | 0.376 | 0.284 |
| 7 | layer4.0 / layer1.1 | 0.320 | 0.248 | 0.281 |
| 8 | layer4.1 / layer1.0 | **0.280** | 0.167 | **0.218** |

Front-to-back held-out CKA per stage: 0.947, 0.833, 0.841, 0.811, 0.882, 0.832, 0.906, 0.877 (unstandardized: 0.916 down to 0.887).

Scoring:
1. Front-to-back stage 1 ≥ 0.90: 0.873. **Missed.**
2. Front-to-back final ≥ 0.40: 0.280. **Missed.**
3. Front-to-back: every stage at least the earlier value: **held** at all eight stages.
4. Back-to-front final ≥ 0.40: 0.218. **Missed.**

Reading. Standardization and width 0.3 help front-to-back consistently, by about 0.1 at the final stage (0.167 → 0.280), and at every stage. They do not help back-to-front (0.217 → 0.218), where the upstream error reaches the downstream fits too late. Full replacement is still far from the teacher: 28% against 88%. The gain is real but small, so the sequential replacement is not yet a usable model. The per-block fits are still CKA 0.81–0.95, below the 0.95 level I'd want. This is one seed.

## Caveats

- **Single seed.** Nothing here is a claim until it has several seeds.
- **Predictions were not registered before the run.** The repo convention is to register predictions first. This was a first look. Any follow-up comparison should register its predictions in advance.
- **Matching is not the task.** A low CKA or MSE says the fuzzy block reproduces the MLP's outputs. The cross-entropy gap says how much that costs on the task. End-to-end fine-tuning with the next-token loss, which the paper also uses, is not part of this stage.
- **Validation slice.** The teacher's loss is measured on 400k characters of TinyStories. It is not the Pile and not a held-out split of the original training corpus.
- **Teacher loss is nats per token,** not bits per character. Earlier notes in `experiments/fuzzy-language-model/PLAN_PYTHIA.md` report bits per character, so the two are not directly comparable.

## Files

| File | What it is |
|---|---|
| `fuzzy.py` | `TSKFuzzyFFN`, the fuzzy block |
| `test_fuzzy.py` | partition, affine-with-one-rule, and gradient checks |
| `pythia_stage.py` | staged replacement, training, held-out evaluation, logging |
| `make_dashboard.py` + `dashboard_template.html` | builds the review page from `runs/` |
| `dashboard.html` | generated snapshot (republished as the review artifact) |
| `MODELS.md` | pinned revisions and checksums of the reference models |
| `runs/` | logs and summaries per run (checkpoints gitignored) |
