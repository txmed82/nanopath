# nanopath competition plan — play to WIN

Goal: **top the validated nanopath leaderboard** under the 1M-sample / 1e18-FLOP
caps, on a ~$100 RunPod budget. Not "a validated improvement" — the top spot.

This plan is built on the **live board** (api.labless.dev) and the **public
review patches of the frontier runs**, not the stale README snapshot. Every top
recipe's exact diff is fetchable at `api.labless.dev/api/runs/<run_id>/review.patch`
— we have reverse-engineered the current best and plan to leapfrog it.

---

## 1. Real standings (live, not the README)

| | run | score | status | who |
|---|---|---|---|---|
| **Validated bar** | **jepa-fino-s2026** | **0.6485** | validated (replicated) | ml-and-ml |
| old "leader" | I-JEPA contig patch | 0.6444 | leader | NimaAsh |
| current `main` | lr-and-curation | 0.6357 | validated | nevasini1 |
| **Frontier** | **block-strided-214** | **0.6640** | unvalidated | RyanKim17920 (76 runs, autoresearch) |

- **To top the board you must beat the highest _validated_ run by ≥0.006.**
  Today that's 0.6485 → a validated win needs **≥0.6545**.
- But RyanKim17920 is running an automated evo loop with a cluster of unvalidated
  runs at **0.660–0.664**. When a maintainer validates their best, the bar jumps
  to **~0.670**. **We target ≥0.675 to win with margin, and move fast.**
- The big movers (main 0.636 → frontier 0.664): fewshot **+0.068**, linear
  **+0.046**, knn **+0.039**, robustness **+0.035**, seg **+0.025**. Slide-level
  columns (progression/mutation/survival) are **noise-frozen** — do not chase them.

---

## 2. The frontier recipe, fully reverse-engineered (all legal, all public)

The validated 0.6485 base + the eval-only readouts that take it to 0.6640. We will
reproduce this verbatim, then build past it.

### 2a. Objective (validated, seed-robust)
- **I-JEPA** replaces iBOT: contiguous **block masking** (`make_block_mask`,
  `n_blocks=4`, `block_scale=0.10`) + a **JEPAPredictor** head (4 transformer
  blocks) regressing **EMA-teacher patch features** via **smooth-L1** on masked
  blocks. Kept alongside **DINO-CLS** (Sinkhorn) + **KDE** uniformity.
- **FINO** (the validated innovation — *uses public TCGA metadata, explicitly
  legal*): join TCGA clinical master + cBioPortal genomics CSVs by barcode; turn
  metadata columns into auxiliary CLS-token targets:
  - *discrete* (e.g. `subtype`): EMA **prototype bank**, student CLS vs prototype
    logits / τ=0.023, fp32.
  - *continuous* (e.g. `expr512`, `fga`): small **MLP regressors**, z-scored.
  - **DANN gradient gating** via `GradScale` with per-factor sign (+ encourage M+
    / − suppress M−), ramp `gamma_max=0.7` keyed to **sample** progress.
  - Two-phase: `freeze_backbone_fraction` warms heads/banks first; optional
    per-branch **gradient equalisation**.
- **Schedules keyed to SAMPLE progress, not FLOPs** (the C2 idea, already done by
  the frontier): because the run is sample-capped at ~19% of the FLOP budget, a
  FLOP-keyed ramp stalls. They re-key kde_scale / gamma / decay to the realized
  1M-sample horizon.

### 2b. Tuned augs + optimizer (validated)
`global_crop_scale [0.4,1.0]`, `local_crop_scale [0.08,0.35]`, `color_jitter 0.3`,
`color_jitter_saturation 0.25`, **`hed_jitter 0.07`**, **`tissue_thresh 0.0`**
(tissue rejection OFF), `local_size 112`, `lr 1.25e-4`, `adam_beta2 0.999`,
`warmup_fraction 0.0909`.

### 2c. Eval-only readouts — **free (+~0.015), no retrain, seed-robust**
These touch only `model.py` (`probe_features` / `encode_image`); `probe.py` stays
byte-identical → **fully legal** ("probe_features may return your chosen frozen
representation … last four layers' CLS concatenated").
- **Multi-depth CLS concat** (`probe_features`): CLS from blocks **(4,6,8,11)**,
  each through final LayerNorm, channel-concat → 1536-d. Drives
  linear/knn/16-shot (+ mutation/survival, which probe.py also routes through CLS).
  Rationale: late blocks overfit to the DINO prototype manifold; mid-depth CLS
  recovers linear discriminability.
- **Dense fusion + JBU** (`encode_image`): fuse last **4 blocks'** patch tokens
  (each LayerNorm'd, channel-concat), then **Joint Bilateral Upsample** the 16×16
  feature grid → 32×32 using image-guided bilateral weights (parameter-free,
  FeatUp-style). Lifts segmentation (0.289 → 0.331).
- **Post-hoc power-EMA** (optional): snapshot the teacher EMA at each val step;
  after training, pick the averaging horizon minimizing `val_dino`. No effect on
  the training schedule.

### 2d. Wall-clock headroom (the opening)
Frontier ViT-S full run ≈ **730–1200 s** train; the maintainer cap is **2 h
(7200 s)**. FLOP usage ≈ **0.20 × 1e18**. **~5× FLOP and ~4–6× wall headroom is
unspent, and the whole field is ViT-S.** That is our wedge.

---

## 3. Strategy to WIN — reproduce, then leapfrog on trunk capacity

The eval-only readouts (2c) are a fixed bonus *anyone* can bolt onto *any* trunk.
The validated objective (2a/2b) is public. So the only durable differentiator left
is **trunk quality**, and the field has spent **zero** of the 5× compute headroom
on it. Aggressive thesis:

> **DINOv2-B/14** (allowed non-path init, ~4× FLOPs/sample, still < 1e18, still 1M
> samples, est. < 2 h wall) carrying the **same FINO + I-JEPA + multi-depth-CLS +
> JBU** stack should leapfrog the ViT-S frontier. Target **0.675–0.69**.

Supporting evidence: untouched DINOv2-S scores 0.584 frozen vs much higher for
larger DINOv2/path backbones in the baseline table; a stronger *init* alone lifts
frozen-feature quality, and we further adapt it on TCGA. `model.py` already
supports `dinov2_vitb14_reg` (strict-load).

### Levers, ranked by EV-per-H100-hour
| # | lever | locus | confidence | why |
|---|---|---|---|---|
| 1 | **Reproduce frontier stack** (FINO+JEPA+readouts) | all 4 editable files | reference | establishes footing + our noise floor; pure public intel |
| 2 | **ViT-B/14 trunk** (the bet) | `config.model.type`, mem/wall tuning | med-high | spends the 5× headroom nobody touched; stronger init+capacity |
| 3 | **Spend remaining headroom**: +global_views, local_size↑, deeper JEPA predictor, higher global_size | config + `train.py` | med | more compute/sample within caps if ViT-B is marginal |
| 4 | **Readout retune on the new trunk** (CLS depths, JBU grid/σ, n_fuse, post-hoc EMA) | `model.py` | med | depth choices are trunk-specific; free to re-sweep (eval-only) |
| 5 | **FINO factor expansion** | `prepare.py` build_fino_meta + config | low-med | more public genomic/clinical factors (any TCGA column is selectable) |

Tier-D/CAPI from the original proposal is **dropped** — the frontier already
proved I-JEPA, and a from-scratch objective is a worse bet than spending compute
on a bigger trunk.

---

## 4. Legality checklist (every lever verified against README "must NOT change")

| lever | surface touched | verdict |
|---|---|---|
| I-JEPA / FINO objective | `train.py`, `model.py` | ✅ training objective is editable |
| FINO metadata (TCGA clinical + cBioPortal genomics) | `prepare.py`, `dataloader.py` | ✅ "public non-tile information is fair game: metadata, clinical/genomic labels" |
| multi-depth CLS / JBU readout | `model.py` `probe_features`/`encode_image` | ✅ explicitly allowed; `probe.py` untouched |
| ViT-B/14 init | `model.py` (Meta DINOv2-B weights) | ✅ non-pathology pretrained init allowed |
| augs / schedule / LR | `dataloader.py`, `train.py`, config | ✅ all editable |
| caps | keep `max_train_samples 1e6`, `max_train_flops 1e18` | ✅ unchanged → eligible |
| **never touch** | `probe.py`, `benchmarking/`, probe config keys (except `dataset_roots`) | 🔒 enforced via `dry_run` pre-flight on every submit |

**Pre-flight gate (mandatory before every submit):** run
`./labless/submit_to_labless.py … dry_run=true` and confirm `labless_submission.json`
shows changes ONLY in {train.py, model.py, dataloader.py, prepare.py, config} and
that `summary` reports `max_train_samples=1000000`, `tile_presentations<=1000000`,
`max_train_flops=1e18`.

---

## 5. Execution plan & budget (H100-hours; ~$2.5/hr ⇒ ~30–35 H100-hr after storage)

| phase | work | H100-hr | notes |
|---|---|---|---|
| **0. Mine + reconstruct** (off-clock) | apply the public 0.6485 + 0.6640 patches to a clean checkout; build `fino_meta.json` via `prepare.py build_fino_meta` from public TCGA/cBioPortal CSVs; DINOv2-S **embedding not needed** (frontier doesn't curate) | **0** | CPU / cheap box; data deps only |
| **1. Reproduce + noise floor** | run reconstructed ViT-S frontier, **2 seeds**; confirm ~0.664 and measure σ̄ (per-column + mean). This σ̄ is the kill-bar for everything. | **3–4** | if we can't hit ≥0.66, fix repro before spending on ViT-B |
| **2. ViT-B wall-time probe** | one short ViT-B run (cap FLOPs low) purely to measure s/step → extrapolate full-run wall; tune `batch_size` + `activation_checkpointing` to fit 80 GB and stay < 2 h | **1–2** | **gate**: if full ViT-B > ~6500 s, fall back to lever #3 |
| **3. ViT-B leapfrog** (the bet) | full ViT-B runs with the frontier stack; sweep the few trunk-sensitive knobs (lr, layerwise_decay, freeze_backbone_frac) | **12–16** | ~1.5–2.5 h/run ⇒ ~6–8 runs |
| **4. Readout + headroom retune** | on the best trunk: re-sweep CLS depths / JBU grid / n_fuse / post-hoc EMA (cheap, some eval-only) + try +global_views / local_size↑ if budget allows | **5–6** | |
| **5. Stack + 2-seed confirm** | freeze the winning config; **≥2 seeds** (maintainer reruns different-seed). Eval-only tricks are seed-robust; the trunk is what must replicate. | **4–5** | |
| **reserve** | one surprise re-run / repro fix | **~4** | stop launching new ablations below ~$15 left |

**Spend rule:** keep `data/RUNLEDGER.md` (gpu, hrs, $, run, score, Δ vs frontier ±σ̄).
Persist parquet + probe data on **one network volume** (download is multi-hour;
never repeat it). Run pods on-demand; terminate the instant `summary.json` lands +
labless submit. Off-clock data prep + the ViT-B wall probe go on a cheaper card.

---

## 6. Kill criteria & discipline
- A lever "wins" only if mean ≥ (frontier-repro + max(σ̄, 0.006)) with **no > σ
  drop** on a strong column (linear/knn/robustness/seg).
- **ViT-B kill:** if the wall-probe (phase 2) shows no path under 2 h even with
  checkpointing + reduced batch, abandon ViT-B and redirect its ~14 H100-hr into
  lever #3 (more views / resolution / predictor depth on ViT-S) — still spends the
  FLOP headroom, just less aggressively.
- **Submit every completed full run** (incl. nulls — the dense ledger is the point),
  each with its own config, `git diff`, `summary.json`, `metrics.jsonl`,
  `labless_source/`, and a `note.md` (hypothesis, locus, seeds, Δ vs frontier ±σ̄).
- Move before the autoresearch competitor's 0.664 gets validated and resets the bar.

---

## 7. Open risks
- **ViT-B data-starvation:** 4× params on a fixed 1M presentations may underfit.
  Mitigation: stronger init carries it; if not, the readout tricks still bank a
  ViT-S validated win as fallback. Measure, don't assume.
- **FINO repro dependency:** needs the TCGA clinical + cBioPortal genomic CSVs and
  a built `fino_meta.json`. Validate this in phase 0 before any GPU spend.
- **80 GB OOM on ViT-B** with 2 global + 8 local views + 131072-proto heads:
  enable `activation_checkpointing`, lower `batch_size`, shrink local_views if
  needed (FLOP headroom absorbs the per-step cost).
- **2 h maintainer wall:** the hard external constraint on the whole ViT-B thesis —
  phase 2 exists solely to de-risk it before committing budget.
- **Moving bar:** RyanKim17920 is actively pushing; assume the validated bar is
  ~0.670 by the time we submit and aim past it.
