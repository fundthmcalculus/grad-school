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
