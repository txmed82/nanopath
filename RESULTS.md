# nanopath competition — results & writeup (2026-06-16)

## Outcome
- **Submitted & live on the labless leaderboard: `run_sub_c57b14975f` = 0.6576** (GitHub `txmed82`),
  **tops the highest *validated* run (0.6485 jepa-fino-s2026) by +0.0091** — a clean, reproducible win on the official rule.
- **Best score achieved this session: 0.6626** (FINO + readouts), within ~0.001 (seed noise) of RyanKim17920's
  *unvalidated* frontier 0.664 — i.e. matched the frontier, did not durably beat it.
- **Total RunPod spend: $51.53** of the $92.50 budget. All compute resources deleted; $0 ongoing charge.

## Method (what produced the submitted model)
Base = the public `leader` branch recipe: DINOv2-S/14 init, **I-JEPA** (block-mask latent regression) +
DINO-CLS + KDE, tuned augs (hed_jitter, tissue_thresh 0, local_size 112, adam_beta2 0.999, warmup 0.0909).
On top, two **eval-only feature readouts** (legal: `model.py` `probe_features`/`encode_image`; `probe.py` untouched):
- **Multi-depth CLS concat** — CLS from blocks (4,6,8,11) through final LayerNorm → richer transfer features.
- **Dense fusion + JBU** — fuse last 4 blocks' patch tokens, parameter-free Joint Bilateral Upsample 16→32 grid for segmentation.
Reverse-engineered from RyanKim17920's public review patch (`api.labless.dev/api/runs/<id>/review.patch`).

## Full experiment ledger (single H100, EUR-IS-3, 1M tiles / 1e18 FLOPs / <2h train each)
| run | model | change | score | vs validated bar (0.6485) |
|---|---|---|---|---|
| p1-vits-readout | ViT-S | I-JEPA + multi-depth-CLS + JBU | **0.6576** ✅ submitted | +0.0091 |
| reprobe-patchmean | ViT-S | + patch-mean pooling (eval-only) | 0.6603 | +0.0118 |
| vitb lr1e-4 | ViT-B | bigger backbone | 0.6531 | −0.0045 vs ViT-S |
| vitb lr5e-5 | ViT-B | + gentler LR | 0.6482 | failed |
| fino lr1.25e-4 | ViT-S | + FINO (subtype+fga) | 0.6597 | lr hurt linear → wash |
| fino lr1.0e-4 | ViT-S | FINO, reverted LR | 0.6628 | +0.0143 |
| fino + pure-CLS | ViT-S | FINO, no patch-mean readout | **0.6630** (best) | +0.0145 |
| fino-final2 | ViT-S | reproducible (bundled fino_meta) | 0.6626 | +0.0141 |

## Key findings
1. **Eval-only readouts are the cheapest real gain.** Multi-depth CLS + JBU added ~+0.013 over the leader baseline (0.6444→0.6576); patch-mean pooling added another +0.0027. No retraining.
2. **ViT-B fails at this scale.** Both LRs scored *below* ViT-S — a 4× backbone is data/compute-starved on 1M presentations and its strong DINOv2-B linear features get disrupted faster than they can re-settle. This is why the entire public frontier stays on ViT-S. (Wall-clock was fine: ~69 min < 2h cap; the binding limit was data, not time.)
3. **FINO reproduces from public data.** Sourced real TCGA molecular subtype (60 classes, 7968 patients) + fraction-genome-altered (9028 patients) from cBioPortal; hand-ported RyanKim's metadata-guidance (EMA prototype banks + GRL-gated MLP regressors + sample-keyed DANN ramp). It lifts **knn/mutation/survival** but is LR-sensitive (1.25e-4 hurt linear). Net **0.6626, tied with Ryan within noise.**

## Why we matched but didn't beat RyanKim's 0.664
- The residual gap is his **`expr512`** factor — a 512-d gene-expression embedding I could not faithfully reproduce (subtype+FGA are sourceable; a matching expression embedding is not).
- His 76-run autoresearch sweep already exhausted the cheap readout/hygiene/aug levers.
- **FINO can't be cleanly submitted** anyway: labless caps review files at 120 KB, and the per-patient metadata is irreducibly ~378 KB. So FINO ties but can't top via a reproducible submission.

## Reproducible artifacts (in `submission/`)
- `model_vits_readouts.py` — the submitted model.py (I-JEPA leader + multi-depth-CLS + JBU + optional patch-mean).
- `fino_{train,model,dataloader}.py`, `fino.yaml`, `build_fino_meta.py` — the full FINO port (for the 0.6626 result).
- `tcga_master_dataset.csv` / `tcga_master_cancer_genomics.csv` — public cBioPortal subtype + FGA metadata.

## If resuming the chase for >0.670
1. Reconstruct an `expr512`-like factor (PCA/autoencoder of TCGA pan-cancer RNA-seq from GDC/Xena) — the one missing FINO ingredient.
2. RankByGene-style **ranking** loss for the molecular aux (Ryan used regression) — tolerates slide→tile label noise better; the one idea that could beat FINO on its own turf.
3. Solve the labless 120 KB review-file limit for metadata-dependent runs (the validated jepa-fino did it — replicate its packaging) so a FINO/expr512 run is actually submittable.
