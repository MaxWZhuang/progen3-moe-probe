[Back to README](README.md)

# Methods and reproduction

**Contents** [Scoring and replay](#scoring-and-replay) · [Numerical controls](#numerical-controls) · [Position and selection](#position-and-selection) · [Saved inputs](#saved-inputs)

## Scoring and replay

### Scores and contextual replay

Each causal score averages the forward and reverse log-likelihood (LL), `s = (LL_fwd + LL_rev) / 2`. Each LL reduces its targets in float64 with `torch.sum`, which promises no sequential order. The single-site [GLM] score is distinct. It is target-blind, hides the observed residue and centers its log probability on wild type (WT) at the same site. Code is in [scoring.py](src/progen3_moe/scoring.py).

For one-based mutated position `m`, the first target the contextual intervention can affect is `m+2` forward and `m-2` reverse. The intervention need not change any score.

- Native scores use each variant's own routes.
- Contextual replay (`C_ctx`) keeps the variant input fixed and reuses donor expert choices outside the edited token.
- The main comparison uses WT routes and recomputes the mixture weights.
- Same-site and WT donor controls check the donor structure.
- Self-replay in a fixed bucket is an identity.

See [replay.py](src/progen3_moe/replay.py).

### Concordance and resampling

Within a position, `W` is the mean credit over variant pairs with distinct assay values. A pair earns 1 for matching order, 0.5 for a model tie and 0 otherwise. `U` is the equal-site mean of `W_native - W_replay` over positions with at least 10 variants.

For KRAS4B AbundancePCA, `U = -0.000817` with a 95% interval of [-0.004944, 0.003074] at 1,000 draws ([utility.csv](results/utility.csv), with pooled flip counts in [transitions.csv](results/transitions.csv)). This interval lies within ±0.005, an informative null for `U`. The companion within-site Spearman difference has interval [-0.011844, +0.009312], which extends below -0.01. The joint equivalence decision is therefore inconclusive.

The shared 167-site draws cover eligible AbundancePCA positions and are sampled before SNR filtering. Other statistics use their own site sets. Draws are paired within each comparison.

- `utility.csv` has 1,000-draw and 5,000-draw rows for both `U` and the within-site Spearman difference.
- The 1,000-draw rows use the prefix of the 5,000 paired draws where both exist.
- The contextual command verifies the 5,000-draw interval for equal-site `U` only.

Position multiplicity enters as integer weights on each site's pairs. Intervals use linear Type-7 quantiles at 2.5% and 97.5%. The standard error is the sample SD (ddof 1). Utility means accumulate left to right in draw order. See [resampling.py](src/progen3_moe/resampling.py).

High-SNR pairs have positive finite uncertainties and `|assay difference| > 2 sqrt(sigma_i^2 + sigma_j^2)`. Three SNR definitions use the shared draws.

- Equal weight on the 166 defined sites.
- Pooling of the 9,200 eligible pairs.
- Equal weight on the 147 sites with at least 10 eligible pairs.

Their estimates are in [utility.csv](results/utility.csv). The linked [run_contextual_routing.py](scripts/run_contextual_routing.py) checks the counts, which are absent from `utility.csv`.

### Fold preference

The GA/GB panel has 60 sequence records that collapse to 58 unique sequences. The two 45Y controls stay separate. `GA98_L45X` uses 2LHC and `GB98_T25X` uses 2LHD.

Stratum assignment is separate from stability. At both duplicate bridges, stability is the first nonmissing value among `GB98_T25X`, `GB98_T25I_L20X` and `GA98_L45X`, in that order.

Raw unfolding V_U is kept apart from preference conditional on a folded fraction of at least 0.25. T25X with n=13 has 17,160 distinct labelings and 715 binary assignments. Pooled multi-parent comparisons use raw LL across parents. The 56-residue GB1 construct is the initiator M plus inclusive positions 228-282 (55 residues) of a 448-residue precursor.

The GA/GB panel is the exploratory precision panel, and the factorial cells `B_num` and `C_num` are absent for it.

## Numerical controls

### Arms and router arithmetic

The checkpoint is stored as BF16. FP32 runs cast those rounded values to FP32 with TF32 disabled, so FP32 arithmetic never recovers higher-precision weights. The router applies an 8-way softmax in the active dtype, selects the top 2 expert indices and renormalizes by L1. Probability and logit margins are reported separately. Bidirectional sums run in float64. Reduced precision here is BF16.

The `B_num` and `C_num` arms borrow expert selections from the source pass and recompute weights on the receiving path. The `*_donorW` arms take both selections and weights from the source pass.

| Arm | Meaning |
| --- | --- |
| `A_32` | native FP32 |
| `B_num` | FP32 arithmetic with expert selections from the reduced-precision pass |
| `C_num` | reduced-precision arithmetic with expert selections from the FP32 pass |
| `D_16` | native BF16 with fixed dispatch |
| `D_16_dyn` | native BF16 with dynamic expert grouping |
| `E_fix` | FP32 router before downcast |
| `B_num_donorW` | FP32 arithmetic with selections and weights from the BF16 source pass |
| `C_num_fp32w` | BF16 path with FP32 pass indices and selected weights recomputed by the FP32 gate before downcast |
| `C_num_donorW` | BF16 path with selections and weights from the FP32 source pass |
| `C_ctx` | contextual replay, kept separate from the numerical arms |

[factorial.csv](results/factorial.csv) summarizes route effects across arithmetic precision and donor versus recomputed weights. `progen3_moe.metrics.FACTORIAL_COLUMNS` names its five per-row NLL columns.

The six cached gate cells cross two activation sources (the `A_32` and `D_16` paths) with three router calculations.

- `G_F` applies an FP32 gate to pre-downcast FP32 states.
- `G_Fq` applies an FP32 gate to BF16-rounded states re-expanded to FP32.
- `G_Bq` applies a BF16 gate to the BF16-rounded states.

Fixed dispatch evaluates each expert on the same row set, which isolates the arithmetic of untouched tokens. Dynamic grouping can change rounding even on untouched rows.

[target_terms.csv](results/target_terms.csv) is in natural-log units (nats) and uses two sign conventions.

- Its first five rows are negative LL (NLL) factorial differences.
- Its last three rows are LL contrasts `t1 = D_16 - E_fix`, `t2 = E_fix - C_num` and `t3 = C_num - A_32`, which sum to `-excess_total`.
- The `t2` term combines drift and the weighting gap.
- All eight signs change from raw to WT-centered, in both the full and post columns.

The values in `target_terms.csv` are bidirectional means across 3,453 variants, with NLL and LL rows keeping the signs given above and the LL terms measuring target LL arithmetic apart from the concordance contrasts below.

- The post columns use targets `t = s-1` through 190 inclusive, where `s` is the zero-based edited slot. This retains the direct target and gives 193 post targets per variant over the two directions and 666,429 in total.
- The routing queries counted in `route_support.csv` run from `q = s` through 190 inclusive. This gives 191 per variant over the two directions and 659,523 in total, and layer decisions are not counted as queries.

Default versus math scaled dot-product attention differs by 7.8201e-5. The FP32 versus FP64 summation difference is a separate 1.6691e-5 (synthetic magnitude 8.6e-5). Details are in [numerics.csv](results/numerics.csv).

### Scope, capture and comparison

`progen3_moe.model.precision_scope()` sets the precision flags for a block and restores the caller's state on exit, even after an exception. `load_model()` and `precision_controls()` set process-wide flags that persist after they return. Run loading and inference together inside one `with precision_scope():` block. The scope is not thread-local. Direct forwards preserve gradients, so use `torch.inference_mode()` for memory-sensitive inference.

Capture is opt-in. `score`, `contextual`, `precision_paths` and `prefix_control` omit stored activations by default. A default `Score` holds the CPU float64 target vector `ll` with `output` set to `None`. Only `precision_paths(..., capture=True)` returns cached cells and full eight-arm traces. `prefix_control` needs a reference `Score` computed with `capture=True`.

```python
from progen3_moe.scoring import score

sequence = "ACDEFGHIKL"
compact = score(model, sequence, "fwd")
detailed = score(model, sequence, "fwd", capture=True)
full_output = detailed.require_output()
```

Here `model` is provided by the caller. `require_output()` raises `ValueError` on a score with no trace. `detailed.without_capture()` returns a compact `Score` that shares `ll`. On a `Paths` instance, `paths.for_arm("E_fix")` returns one `Score`. Tensor and array records compare by identity, so compare values with explicit array equality.

### Precision contrasts

Let `U16` and `U32` be `U` under reduced and FP32 arithmetic. The two precision contrasts are `U16 - U32` and the analogous within-site rho contrast. For AbundancePCA and MoCHI -ddG_f the 1,000-draw intervals lie inside ±0.005 for `U16 - U32` and inside ±0.01 for the rho contrast. For AbundancePCA the 5,000-draw intervals do as well. The table reports unadjusted 1,000-draw 95% intervals.

| Assay | U16 - U32 95% interval | Within-site rho contrast 95% interval |
| --- | --- | --- |
| AbundancePCA | [-0.003358, 0.003175] | [-0.008123, 0.007115] |
| MoCHI -ddG_f | [-0.001916, 0.003587] | [-0.008219, 0.004463] |
| RAF1 BindingPCA | [-0.005298, 0.001749] | [-0.011698, 0.003047] |
| RAF1 -ddG_b | [-0.005142, 0.001257] | [-0.011296, 0.003075] |

RAF1 intervals extend past these bounds and remain inconclusive. The contextual native versus replay result above is a separate quantity. Values are in [precision_utility.csv](results/precision_utility.csv), with companion estimates in [leverage.csv](results/leverage.csv).

### Dense controls and reference shifts

The dense controls are an intentionally enriched 16×10 subset with an excess of hypervariable region (HVR) sites. They add the fixed-weight replay `C_ctx_fixedW`, which freezes the WT mixture weights along with the WT expert identities outside the edit. `C_ctx` recomputes those weights.

The 40 unadjusted contrasts are `dW_weight` for each precision plus `delta_U_recomp`, `delta_U_fixed` and `delta_dW_weight`. That is five contrasts across four assays and the raw and SNR subsets (five × four × two). They are a subset of the 120 tabulated estimates in [dense_sites.csv](results/dense_sites.csv). All are exploratory and inconclusive for equivalence. See also [dense_snr.csv](results/dense_snr.csv) and [dense_regions.csv](results/dense_regions.csv).

Regional intervals reweight site draws to zone shares (HVR 10, other G-domain 107, switch 35, out of 152) without stratified resampling. RAF1 binding-energy SNR has support at only 13/16 sites.

The reference panel has 25 deliberately selected WT proteins screened against KRAS, summarized in [reference_shifts.csv](results/reference_shifts.csv). The bidirectional raw `E_fix-A_32` mean is -0.185 nats with 10 positive sequences, and -0.00061 nats per residue.

None of the six total excess-loss denominators (three directions by two units) passes the positivity criterion, which requires a positive estimate and a positive lower bound. Opposite directions and interactions preclude causal allocation percentages even for positive denominators.

The natural calibration uses 400 variant-direction records in total. Zero-flip support is present in 0 of the 400. The RMS and ratio are therefore undefined for the unsupported zero-flip subset and are never reported as zero. On the full panel, for `D_16` and `E_fix` separately, none of the 659,523 post-edit routing queries had a flip-free prefix through that query ([route_support.csv](results/route_support.csv)). The group with 0/400 records is a separate count.

The pinned-prefix control is constructed separately. In it, 383 of 400 directions show an event for each pinned arm. The `D_prefix` first-event cancellation of 0.996237 exceeds its percentile upper bound of 0.995992 and is kept as reported ([prefix.csv](results/prefix.csv)). The first event is the first observed post-edit flip. It is not shown to be newly caused by the edit.

## Position and selection

### Masking, fitting and corrections

Assay masking, regression fitting and resampling use separate sets. Suffix regressions and corrections use all 3,453 variants at 187 positions (2 through 188). Paired rank differences restrict to 3,066 finite AbundancePCA measurements at 184 positions.

The suffix covariate is `188 - s`.

- `s_fwd = pos_real + 1` for forward scores.
- `s_rev = 190 - pos_real` for reverse scores.
- Bidirectional scores use only `s_fwd`.

At position 188, `s_fwd = 189` and the forward suffix covariate is -1. The covariate is an offset predictor, one less than the count of downstream residues, so the intercept should not be read as the last residue.

The point fit needs a full-rank design with a unique slope. Bootstrap intervals count only draws with an identifiable slope. Draws are shared per comparison and sampled by position. Rank intervals hold the fitted corrections fixed across draws. Total and suffix corrections are frozen. Corrected scores are rounded once before ties are detected.

The direct standardized solver (`solver="direct"`) works in raw length units and converts to per 100 residues afterwards, as in `Slope.per_100_residues`. Archived fits use the historical moments (`solver="moments"`).

### Correlations and discrimination

Two kinds of comparison appear here. Rank differences compare each arm with AbundancePCA outcomes. The AUROCs have endpoints that are model quantities, namely score drift, harm and flip events. The AUROC tables label drift and harm separately.

[site_ranks.csv](results/site_ranks.csv) reports three entries for each arm and minimum site size. Each entry is the Spearman correlation of the arm with the assay minus that of `A_32` with the assay.

- The global entry pools all variants.
- The mean-position entry ranks site means.
- The pooled-centered entry ranks scores and outcomes after centering both by site.

For `C_num`, the sign and size of each quoted difference is as follows.

- Global, +0.006607 on 3,066 variants.
- Pooled-centered, +0.000237 on the same 3,066 variants.
- Equal-site within-position, -0.003255 on 2,967 variants at 167 eligible positions ([fidelity.csv](results/fidelity.csv)). This is a separate quantity.
- Global under leave-one-variant-out site-total correction, +0.000354 [-0.000300, +0.001054] ([drift.csv](results/drift.csv)). This is a separate sensitivity analysis.

[position_auc.csv](results/position_auc.csv) gives the top-decile AUROC for score drift `|S_D16 - S_A32|`. Each feature has four estimates. The first pools all 3,453 variants (346 positives). The other three restrict to 2,228 variants at the 119 sites with both labels. The pooled estimate at sites with both labels is the `matched` column in the CSV.

| Pooling | Denominator | `neg_p05` | `count_le` | `flip_count` |
| --- | --- | --- | --- | --- |
| All variants | 3,453 variants | 0.577 | 0.516 | 0.581 |
| Pooled variants at sites with both labels | 2,228 variants at 119 sites | 0.528 | 0.491 | 0.568 |
| Pooled within-site pairs | 4,981 positive-negative pairs at 119 sites | 0.525 | 0.507 | 0.578 |
| Equal weight per site | 119 sites | 0.509 | 0.493 | 0.583 |

The same CSV reports variant-level harm separately from the token-level harm described below. The model-loss label is positive if the sum over directions and targets `t >= s` of `LL(C_num) - LL(D_16)` is strictly above zero. It is a loss comparison only. There are 3,423 variants at 185 sites with matched support, which give 13,752 within-site pairs. The four `neg_p05` AUROCs follow the table order. They are 0.4616 overall, 0.4600 matched, 0.5113 pair-pooled and 0.5117 equal-site. These values are descriptive only.

Here `neg_p05` is the negative 5th percentile of the runtime logit margin. The `flip_count` feature is a two-pass count of queries per layer whose unordered top-two expert sets differ between `D_16` and `A_32`, summed over `q = s..190`, layers and both directions. It has no small-margin threshold. The `count_le` feature is a separate one-pass per-variant count of runtime logit margins at most `tau` from the same window, pooled over layers and directions.

Calibration sets `tau = 0.015625` as the first percentile of pooled runtime margins on a 200-variant panel of extreme AbundancePCA pairs at 100 signal-to-noise-filtered sites. Selection did not use the model-derived drift or harm labels (see [controls.csv](results/controls.csv) and the caller [slots.py](src/progen3_moe/analysis/slots.py)). No statistical independence, out-of-sample performance or held-out panel is claimed.

The overlap analysis in [overlap.csv](results/overlap.csv) differs from `flip_count`. At each layer and query, a change means an unordered top-two expert set change. Overlap compares mutant against WT in FP32 with BF16 against FP32 on the same mutant, for 739 variants. Its mask `q > s` through 190 excludes the edited slot, whereas `flip_count` uses `q >= s` through 190. Mantel-Haenszel odds ratios are stratified by layer, domain and within-layer FP32 logit margin quantiles for the adjusted WT and mutant examples. The unadjusted odds pool all slots in this mask.

[token_auc.csv](results/token_auc.csv) gives AUROCs for the first and all post-edit flip events. Harm means target `LL(C_num) - LL(D_16) > 0`. The score negates the minimum margin over flipped layers, conditional on `D_16` flips even when the margins are FP32. The AUROCs range from 0.4816 to 0.5056 after rounding. They are descriptive and are not stratified by position. `A_32` margins are available only on the 739-variant subset.

### Candidate pools and shortlists

Candidates are ranked by descending score then ascending variant ID. The common pool has 2,934 variants at 183 sites and is reported in [selection.csv](results/selection.csv). Assay-specific finite pools are in [selection_support.csv](results/selection_support.csv).

- AbundancePCA has 3,066 variants at 184 sites.
- RAF1 BindingPCA has 3,079 variants at 186 sites.
- MoCHI -ddG_f has 3,453 variants at 187 sites.

Each contrast is the mean outcome for an arm minus the mean for `A_32`, with original denominators.

The primary weighted Top-50 uses total sampled multiplicity `T`, with one weight per site draw per variant. It takes mass `T × 50 / N` in rank order, where `N` is the candidate pool size (for example 2,934 for the common pool). The last weight is fractional. The weighted outcome sum is divided by that mass.

The distinct-variant estimand takes the first 50 distinct variants after collapsing repeated sampled sites. Jaccard uses these sets. Fewer than 50 distinct variants leave both diagnostics undefined. See [selection.py](src/progen3_moe/analysis/selection.py).

For mean-outcome contrasts, the observed point lies outside 6 of 15 common-set `dedup_delta` intervals and 3 of 6 assay-specific `dedup` intervals. For RAF1 BindingPCA `D_16` the common-set difference is +0.003686 and the finite-pool selection difference is -0.009699. These two values come from different pools and support no inference of discovery.

## Saved inputs

Raw data are excluded from the release. Unshipped inputs include original captures, which upstream downloads alone do not provide. Each input is verified by SHA-256, and logical names are rooted at `data/`. The panel and controls files are supplied together.

```
python scripts/verify_baselines.py --weights data/weights --kras data/kras_scores.csv --gb1 data/gb1_scores.csv --fold data/fold_scores.csv --panel data/fold_panel.csv --controls data/fold_controls.csv
python scripts/run_contextual_routing.py --variants data/context_scores.csv --donors data/donor_scores.csv
python scripts/run_precision_study.py --variants data/precision_scores.csv --captures data/references.json data/calibration_panel.json data/reference_arrays.npz data/calibration_arrays.npz data/prefix_arrays.npz data/dense_arrays.npz --margins data/runtime_margins.pt data/paired_margins.pt --routes data/wild.pt data/baseline.bin data/runtime.bin --targets data/baseline_targets.pt data/precision_targets.pt data/router_routes.bin
```

Use `--captures` with `--variants`, `--routes` with `--margins`, `--targets` with `--routes`, and `--margins` with `--variants`. Routes are hash-pinned in [slots.py](src/progen3_moe/analysis/slots.py). The `E_fix` route file holds router indices and no weights. Each row below beyond the contextual default lists additional checks that run where its flag is provided.

| Input | Recomputed output |
| --- | --- |
| `--weights` | weight hashes only |
| `--kras --gb1 --fold --panel --controls` | 13 baseline rows and 2 pooled panel endpoints |
| contextual default | U and SNR from frozen site summaries and shared draws, the 5,000-draw check for equal-site U only, and 9 exact T25X permutation comparisons |
| `--variants` (contextual) | pair summaries rebuilt from the scores and checked exactly against the frozen site arrays |
| `--donors` | donor structure |
| `--variants` (precision) | 45 regression rows, 50 drift rows, 15 common-set selections, 67 paired endpoints, 4 site-rank rows and 6 assay-specific selections |
| `--captures` | 18 factorials, 117 shifts, 8 prefix groups and 8 dense groups with 120 dense estimates |
| `--margins` | 20 margin specs, 20 overlap specs and 5 spline specs |
| `--routes` | route tables from the pinned files |
| `--targets` | 22 target rows |

The library entry point is [verify_variants](src/progen3_moe/analysis/variant_replay.py), called as `verify_variants(inv, variants)`. Archived `selection_support` flags stay separate from recomputed contrasts. The `--self-check` flags use small synthetic FP32 CPU examples.

### Environment and tolerances

The pinned environment is CPython 3.11.9 on Windows x64, PyTorch 2.11.0+cu126 run on CPU, and NumPy 2.4.4. Bitwise results need `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` all set to 1.

Counts and offline numerical comparisons of verified archive replays with fixed draw order are exact. Alternate direct and archived moment-based fits can differ by floating-point roundoff. Registered closures are below 1e-12 for FP64 telescoping, below 1e-5 for the max fixed-RMS hidden state difference, below 5e-5 for max absolute logit difference and below 1e-5 for max relative logit difference. Anything needing unavailable hardware is labelled `pending_hardware_verification`. Hardware and scientific status are recorded in [README.md](README.md#status) and [manifest.json](results/manifest.json).
