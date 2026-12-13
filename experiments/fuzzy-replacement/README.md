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
