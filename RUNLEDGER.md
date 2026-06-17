# nanopath RunPod ledger

Account: colinson@fastmail.com — start balance **$92.50** (cap: spend < $92.50).
Pod: `5xf9a97tlm55lc` H100 80GB, EUR-IS-3, **$3.29/hr** (secure). Volume `ilw9h5pkgd` (**500GB** after expand, EUR-IS-3).
SSH: `root@213.181.122.133 -p 19481` (port changed after restart). Use tmux on pod for long jobs; `uv run python` (not source activate).
Note: volume expand to 500GB required a pod stop/start to remount; SSH port reassigned on resume.

Rule: terminate pod between idle stretches; volume persists data/venv. Bar to top = beat highest *validated* (0.6485) by ≥0.006 → **≥0.6545**; aim ≥0.675 (frontier 0.664 unvalidated will raise the bar).

| phase | run | model | key change | started | wall | mean_probe | vs bar | $est |
|---|---|---|---|---|---|---|---|---|
| 0 | setup+download | — | infra, volume, venv, 120GB data | 01:42Z | ~1h | — | — | ~$3 |
| 1 | p1-vits-readout | ViT-S | leader I-JEPA + multi-depth-CLS + JBU readouts | done | 43.5min train | **0.6576** | +0.0091 vs 0.6485 ✅ | ~$3.5 |

**Phase 1 cols:** linear 0.813 knn 0.733 fewshot 0.672 seg 0.328 prog 0.647 mut 0.601 surv 0.576 robust 0.891.
**Beats current validated bar (0.6485) by +0.0091.** Frontier unvalidated 0.664 (gap = FINO + lr1.25e-4/hed0.07). Durable top needs ≥0.670.
**Wall:** ViT-S train 43.5min.
| 2 | vitb-readout | ViT-B | dinov2_vitb14_reg + readouts, lr1.0e-4 | 05:13Z | 69min train | **0.6531** | -0.0045 vs ViT-S ❌ | ~$9 |

**ViT-B lr1e-4 cols:** linear 0.787(↓ from 0.813) knn 0.739 fewshot 0.679 seg 0.312(↓) prog 0.634 mut 0.602 surv 0.599(↑) robust 0.873(↓). Diagnosis: LR too high for bigger backbone → disrupts DINOv2-B linear features. Fix = lower LR.
| 3 | vitb-lr5e5 | ViT-B | dinov2_vitb14_reg + readouts, lr 5e-5 | done | 69min | **0.6482** | -0.0094 vs ViT-S ❌ | ~$9 |

**ViT-B bet FAILED at both LRs (1e-4: 0.6531, 5e-5: 0.6482), both < ViT-S 0.6576.** Conclusion: at the 1M-sample horizon a bigger backbone is data/compute-starved; ViT-S is the better-conditioned trunk. Consistent with the entire frontier (RyanKim's 76 runs) staying on ViT-S.

**ViT-S + readouts (0.6576) SUBMITTED** (run_sub_c57b14975f, txmed82) — tops validated bar (0.6485) by +0.0091.
| 4 | reprobe-patchmean | ViT-S | + final-block patch-mean pooling in probe_features (eval-only, re-probe of p1 ckpt) | done | probe only | **0.6603** | +0.0118 vs bar ✅ | ~$3 |
| 5 | fino-vits | ViT-S | + FINO (subtype+fga) + patch-mean + lr1.25e-4/hed0.07 | done | 42min | **0.6597** | wash vs 0.6603 | ~$4 |
| 6 | fino-lr1e4 | ViT-S | FINO + patch-mean, lr1.0e-4/hed0.06 | done | 42min | **0.6628** | +0.0143 vs bar ✅ NEW BEST | ~$4 |

**FINO@lr1e-4 = 0.6628** (patch-mean readout). FINO ckpt re-probed with **pure multi-depth CLS (no patch-mean) = 0.6630** (linear recovered 0.809, fewshot 0.687) — but re-probe has resume= set (not cleanly maintainer-reproducible).
| 7 | fino-final | ViT-S | FINO + pure-CLS readout, from scratch (resume=null) | running | | TBD | submit this | ~$4 |

Both FINO readouts ~0.663, ~0.001 below RyanKim 0.664 (noise-tied), +0.0145 over validated bar.
| 7 | fino-final / fino-final2 | ViT-S | FINO + pure-CLS, from scratch (final2 bundles fino_meta) | done | ~42min train | **0.6626** | +0.0141 vs bar | ~$11 |

**BLOCKER for FINO submission:** labless caps review files at 120KB; bundling fino_meta.json (378KB irreducible) exceeds it, and the metadata can't be cleanly built within the limit. FINO matches Ryan (0.6626) but can't be cleanly submitted AND doesn't beat 0.664. 

## FINAL STATE
- **SUBMITTED & LIVE: 0.6576** (run_sub_c57b14975f) — tops validated bar 0.6485 by +0.0091. Clean, reproducible.
- Best clean reproducible achievable: **~0.6603** (patch-mean readout, no FINO) — would need 1 run + re-submit for +0.0027 (within noise).
- FINO 0.6626 = matched Ryan within noise; submission blocked by review-size limit; doesn't beat 0.664.
- ViT-B failed (data-starved). Durable >0.670 (beat Ryan by validation margin) unreachable: gap = his unreproducible expr512 factor.
- Pod 5xf9a97tlm55lc STOPPED. Volume ilw9h5pkgd (500GB) alive. Balance $41.45 (~$51 spent).

**FINO@lr1.25e-4 cols:** linear 0.795(↓0.011) knn 0.752(↑0.014!) fewshot 0.682 seg 0.335 prog 0.635(↓) mut 0.611 surv 0.583 robust 0.886. Metadata helps knn/seg/mut but lr1.25e-4 hurt linear/slide → net wash. Testing FINO@lr1.0e-4 to keep knn gain without linear loss. BEST so far = **0.6603** (patch-mean re-probe).

**patch-mean re-probe = 0.6603** (knn/fewshot/auc/survival all up). NEW BEST, eval-only. FINO data ready (subtype 60-class/7968 pts, fga/9028 pts, 9389 barcodes matched). FINO code hand-ported from RyanKim patch (compiles, readouts preserved). Balance ~$60.

**ViT-B probe (KEY):** s/step ~0.47s (only ~2× ViT-S, H100 runs big matmuls efficiently), 97.8e12 flops/step → 7.64e17 total (<1e18 ✓), peak mem 63.8/80GB (NO OOM at batch 128). Full ViT-B fits ~85-90min < 2h cap — no view reduction needed. Let the probe run = the real Phase-3 run.

Frontier recipe base = origin/leader (I-JEPA, 0.6444) + eval-only readouts (expected ~0.659). FINO skipped (expr512 unreproducible). ViT-B = the leapfrog bet.
