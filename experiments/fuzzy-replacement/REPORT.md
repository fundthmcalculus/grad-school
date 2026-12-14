# Dense TSK fuzzy MLP replacement in Pythia-14M

Status: dense consequents only. Ten seeds where stated; other numbers are single-seed screens. Nothing here has been fine-tuned end to end.

## Question

Can a Takagi–Sugeno–Kang (TSK) fuzzy block with Gaussian memberships replace the MLP of a pretrained GPT-NeoX block, trained only by matching the original MLP's outputs, and at what parameter cost does the replacement stay close to the original model?

## Method

- **Model.** `EleutherAI/pythia-14m` at revision `cf967c0a…`, frozen. Six blocks, width 128, original MLP 131,712 parameters per block.
- **Block.** For input x in R^128, K Gaussian rules with centers c_k and per-rule widths σ_k. Normalized firing weights w̄_k = softmax_k(−‖x − c_k‖² / 2σ_k²). Output y = Σ_k w̄_k (A_k x + b_k), with a dense 128×128 matrix A_k per rule. Parameters per block: K · 16,641.
- **Objective.** Per token, teacher-forced on TinyStories training text: (1 − linear CKA(ŷ, y)) + mean((ŷ − y)²)/mean(y²), where y is the original MLP output. The next-token label is never used.
- **Schedules.** *Single block*: one MLP replaced. *Progressive*: blocks replaced in order, each trained with earlier blocks already spliced in. *Independent*: each block trained against the original model's inputs, all spliced in at the end.
- **Evaluation.** Held-out next-token cross-entropy on the first 400k characters of TinyStories-V2 validation, 32 windows of 256 tokens. Units are nats per token. Teacher loss 3.631.
- **Optimizer.** AdamW, lr 1e-3, cosine decay, batch 8 × 256 tokens, grad clip 1.0. 4,000 steps for a single block, 2,000 per block for the all-six runs.

## Results

Gap = replaced model minus original, nats per token. Percentages are of the teacher's 3.631.

### One block replaced (layer 3)

| K | params per block | ten-seed mean gap | sd | range | % of teacher |
|---|---|---|---|---|---|
| 4 | 66,564 (0.51×) | 0.0698 | 0.0035 | 0.066–0.078 | 1.9% |
| 8 | 133,128 (1.01×) | 0.0423 | 0.0022 | 0.040–0.046 | 1.2% |

### One block, other layers (K = 8, seed 0)

| layer | gap | % of teacher |
|---|---|---|
| 1 | 0.081 | 2.2% |
| 3 | 0.042 (ten-seed mean) | 1.2% |
| 5 | 0.061 | 1.7% |

Layer 1 and layer 5 also have K = 4 screens (seed 0): 0.144 and 0.102. Layer 3 at K = 4 is the best K = 4 placement tested.

### All six blocks replaced

| schedule | K | params total / teacher | ten-seed mean gap | sd | % of teacher |
|---|---|---|---|---|---|
| progressive | 4 | 0.51× | 0.7006 | 0.016 | 19.3% |
| independent | 4 | 0.51× | 0.7787 | 0.021 | 21.4% |
| progressive | 8 | 1.01× | 0.5291 | 0.016 | 14.6% |

Progressive is below independent on all ten seeds at K = 4 (paired difference 0.05–0.10 nats).

Seed-0 screen across rule counts (all six blocks):

| K | params / teacher | progressive gap | independent gap |
|---|---|---|---|
| 2 | 0.25× | 0.915 | 1.016 |
| 4 | 0.51× | 0.721 | 0.774 |
| 8 | 1.01× | 0.521 | 0.575 |
| 16 | 2.02× | 0.391 | 0.433 |

Progressive K = 8 at ten seeds (0.529) matches its seed-0 value closely, so the seed-0 screen is a reasonable guide to the rule-count trend.

## What the dense results establish

1. **One block is cheap.** Replacing a single MLP with a dense TSK block at matched parameters costs 1.2–2.2% of held-out loss across the layers tested (K = 8, seed 0 at layers 1 and 5; ten-seed mean at layer 3), with the seed spread small (sd 0.002 at layer 3).
2. **Full replacement is expensive.** All six blocks cost about 15% of held-out loss at matched parameters (K = 8, progressive). The loss compounds across blocks; it is not additive, and the gap keeps climbing as blocks are added.
3. **Parameters help, with diminishing returns.** Each doubling of rules cuts the all-six gap, from 0.92 (K = 2) to 0.52 (K = 8) to 0.39 (K = 16) on seed 0. Matching the original parameter count does not close the gap.
4. **Progressive beats independent.** At every rule count tested the progressive schedule has the smaller gap. At K = 4 this holds on all ten seeds.
5. **Layer depth matters for one block, but only weakly for dense.** At K = 8 the single-block gaps lie between 0.04 and 0.08 across layers 1, 3 and 5. Layers 0, 2 and 4 are untested.

## Addendum: alternatives and end-to-end fine-tuning

**Cheaper consequents (seed 0, six blocks, progressive).** Low-rank consequents get close to dense at matched parameters (rank 32, K = 16: 0.60 against dense K = 8 at 0.52), but worsen quickly as rank falls. Diagonal consequents are much worse: 0.17 for one block at layer 3 (ten seeds, sd 0.004, against 0.04 for dense), and the penalty grows with depth (0.47 at layer 5, against 0.06 for dense). The all-six diagonal gap is 4.46.

**Membership functions (layer 3, K = 8, seed 0).** Gaussian 0.042, Cauchy 0.063, learned generalized bell 0.056. Gaussian stays.

**End-to-end fine-tuning (K = 8 progressive checkpoints, seed 0, 2,000 steps, lr 3e-5).** The spliced model starts at 0.52 nats behind the original. Fine-tuning every parameter brings it to 0.21 nats behind a control: the original model fine-tuned with the same schedule (2.66 against 2.45 held-out cross-entropy). The fixed-teacher baseline is not valid after training. The original alone falls from 3.63 to 2.45 on TinyStories, so most of the fine-tuned improvement reflects adaptation, not replacement. The remaining gap was still falling at step 2000. One seed and one learning rate; no sweep.

Scoring against registered predictions: the sanity check held, and so did the control and final-step predictions. The prediction that the fine-tuned gap would be below 0.2 nats missed by 0.009 against the proper control. It is recorded as missed; an earlier draft of that prediction compared against the fixed teacher, which made it look like a pass.

## Caveats

- **Matching is not the task.** The training loss matches activations. The held-out gap is the task measure. A high CKA does not guarantee a small gap (see the diagonal results, which had CKA 0.98 and a large gap).
- **Teacher-forced training only.** No end-to-end fine-tuning with next-token loss, which the Network of Theseus paper also applies after matching. A fine-tuning stage could narrow the all-six gap; we have not measured that.
- **Single validation slice.** Gaps are on 400k characters of TinyStories-V2 validation (32 windows). They are not measured on a different corpus.
- **Units.** Nats per token. Earlier notes in `experiments/fuzzy-language-model/PLAN_PYTHIA.md` use bits per character, so the numbers are not directly comparable.
- **Seeds.** Ten seeds for the one-block K = 4 and K = 8 results and the all-six K = 4 and K = 8 progressive/independent results. Everything else is seed 0.
- **Not tested.** ResNet-18 (tabled; the ImageNet subset is on disk), and layers 0, 2 and 4 for one-block replacement. Low-rank and diagonal consequents are excluded from this report; their results are in the README.

## Reproduce

```bash
cd experiments/fuzzy-replacement
uv sync
uv run --with pytest pytest -q test_fuzzy.py
uv run python pythia_stage.py --layer 3 --rules 8 --steps 4000 --name pythia-L3-K8
uv run python multi_stage.py --schedule progressive --rules 8 --steps-per-layer 2000 --name pythia-all-prog-K8
uv run python make_dashboard.py --run pythia-L3-K4
```

Ten-seed runs use `run_seeds.sh`, `run_all_seeds.sh` and `run_prog_k8_seeds.sh`. Run logs live in `runs/`. Checkpoints and stdout captures are gitignored.
