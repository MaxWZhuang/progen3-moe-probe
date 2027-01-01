# Expert routing and numerical precision in ProGen3-339M

**Author** Max Zhuang

Does native routing rank substitutions at the same position better than replaying wild-type expert choices? On KRAS4B AbundancePCA the data show no clear ranking gain. Definitions and derivations are in [METHODS.md](METHODS.md#scoring-and-replay).

![Three panels. Native minus replay concordance intervals span zero, site-drift correction shrinks the BF16 rank shift toward zero, and margin adjustment lowers the odds ratio of routing-change overlap.](results/evidence.svg)

## Main result

Native scores use each variant's own expert choices. Replay scores the same variant with wild-type (WT) expert choices outside the edited token and recomputes the mixture weights. Within a site, W is the mean concordance credit over assay-untied variant pairs, and score ties earn half credit. U is the mean of W for native minus W for replay over the 167 sites with at least 10 variants, weighted equally.

| Quantity | Estimate | 95% paired interval | Bootstrap draws |
| --- | --- | --- | --- |
| U | -0.000817 | [-0.004944, +0.003074] | 1,000 |
| U | -0.000817 | [-0.004686, +0.002964] | 5,000 |
| Within-site Spearman difference | -0.000934 | [-0.011844, +0.009312] | 1,000 |

Both paired 95% intervals for U meet the ±0.005 equivalence criterion on this panel, while the companion 1,000-draw Spearman interval crosses the lower bound of its ±0.01 band, so joint equivalence is inconclusive. Inference is limited to this assay. In a pooled diagnostic over 25,406 pairs, native routing fixes 548 pairs and breaks 575 relative to replay. Estimates are in [utility.csv](results/utility.csv) and [transitions.csv](results/transitions.csv).

## Precision and routing panels

The checkpoint is stored in BF16. `A_32` is native FP32. `C_num` uses BF16 arithmetic with the expert choices of an FP32 pass and weights recomputed on the BF16 path.

- On AbundancePCA, the Spearman change in assay agreement, `C_num` minus `A_32`, is +0.006607 across 3,066 variants. It becomes +0.000354 after leave-one-variant-out site-total correction. The within-site change is -0.003255 across 2,967 variants. No mechanism is proven. See [drift.csv](results/drift.csv) and [fidelity.csv](results/fidelity.csv).
- The odds ratio for overlap of context-induced and precision-induced routing changes is 16.881 unadjusted. It is 2.411 with WT margin stratification at 100 bins, 1.184 and 1.141 with mutant margin at 100 and 500 bins, and 1.204 under a joint reduced spline. The mutant margin may mediate the association and the full mutant spline is quasi-separated. Each single-margin adjustment also stratifies by layer and domain, and the overlap is descriptive. This diagnostic uses the 739-variant cohort. See [overlap.csv](results/overlap.csv) and [splines.csv](results/splines.csv).

BF16 rounding leaves little variation in two diagnostics. A margin is the gap between the second- and third-largest router logits and differs from a mixture weight. The minimum logit margin is exactly zero for 3,447 of 3,453 variants, and the largest second weight is exactly 0.5 for all 3,453 variants. See [controls.csv](results/controls.csv).

Fold preference on GA/GB, GB1 baselines and 25 WT reference controls are summarized in [scoring and replay](METHODS.md#scoring-and-replay) and [numerical controls](METHODS.md#numerical-controls). Position and shortlist analyses are in [position and selection](METHODS.md#position-and-selection).

## Reproduce on CPU

Run from a fresh source checkout or source distribution root in a clean CPython 3.11 environment. Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before running the commands. No GPU is needed.

```
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -m mypy --strict
python scripts/verify_baselines.py
python scripts/run_contextual_routing.py --self-check
python scripts/run_precision_study.py --self-check
python scripts/build_figures.py --out figures
```

Use a fresh output folder to avoid overwriting `evidence.svg` and `estimates.csv`. The wheel contains the library only. With the bundled files the commands check the following.

- `verify_baselines.py` and `run_precision_study.py` verify archived values by default.
- `run_contextual_routing.py` replays frozen site summaries and shared draws and runs 9 exact permutation comparisons.
- The optional `--self-check` flags use synthetic FP32 CPU examples.
- `build_figures.py` regenerates the SVG and estimates from aggregates and runs no model.

Raw captures are absent and cannot be recovered from public downloads alone. Optional checks on local copies are listed in [saved inputs](METHODS.md#saved-inputs).

## Code map

[model.py](src/progen3_moe/model.py) holds the model and precision scope, [replay.py](src/progen3_moe/replay.py) the contextual replay, [scoring.py](src/progen3_moe/scoring.py) the bidirectional scores and [resampling.py](src/progen3_moe/resampling.py) the paired draws. Tables are built in [analysis](src/progen3_moe/analysis). Trace capture is opt-in through `capture=True`.

## Status

The [inventory](results/manifest.json) and [provenance record](results/provenance.json) list 15 claim groups, 46 tables with 1,252 rows and six sources. Archived numerical capture is complete. Baseline, contextual and fold reports retain their historical review. The precision report passed a retrospective review and confounds passed as diagnostics only. Controls passed within the recovered capture scope after an interruption and a separate authorized retry. The original launch has no retroactive approval. These decisions do not extend to every hypothesis or to new hardware.

The [historical hardware record](results/hardware_verification.json) covers a comparison on 2026-12-17 on an NVIDIA L4 at revision `06bcc91d52dd`. It spans 15 sequences in both directions with 372 observations, and all 1,424 hash comparisons matched.

The [current record](results/verification.json) is separate. On 2026-12-20 no allocation was recorded during the current check, the model never ran and hardware verification remains `pending_hardware_verification`. The provider cause is unknown. No equivalence is claimed for the compact path on hardware.

## Licenses and sources

[MIT](LICENSE) applies to original code only. No weights or raw datasets are included.

- [ProGen3-339M weights](https://huggingface.co/Profluent-Bio/progen3-339m) are CC BY-NC-SA 4.0 and the [upstream code](https://github.com/Profluent-AI/progen3) is Apache-2.0.
- The [Weng et al.](https://doi.org/10.1038/s41586-023-06954-0) license statement (CC BY 4.0) applies to the article, and the [Felbinger et al. v2](https://www.biorxiv.org/content/10.64898/2026.08.02.742283v2) statement applies to the v2 preprint. See [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [MegaScale data](https://doi.org/10.5281/zenodo.7844779) follow the record terms.
- [ProteinGym software](https://github.com/OATML-Markslab/ProteinGym/blob/main/LICENSE) is MIT. The underlying GB1 data from [Olson et al.](https://doi.org/10.1016/j.cub.2014.09.072) carry separate publisher terms.
- [UniProt](https://www.uniprot.org/help/license) is CC BY 4.0 on copyrightable database material.
