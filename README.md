# Reproducibility archive for ESM score validity

This archive accompanies *Validity Evidence for Person-Level Interpretation of Experience-Sampling Summaries*, prepared for Assessment. `REPRODUCIBILITY_STATUS.md` and `RUN_AUDIT_20261124.md` describe the six-dataset rerun audit. `results/` contains aggregate machine-readable outputs.

## Reproduce the analyses and figures

1. Install Python 3, R with `lme4`, and `rsvg-convert` (librsvg). Install the Python dependencies with `python -m pip install -r requirements-python.txt`.
2. Obtain the public inputs listed in `data_raw/DATASET_MANIFEST.csv`, using the stated releases and filenames. Save each file at the expected path and compare its SHA-256 checksum. The catalogue may list newer releases. Use the checksums to identify the exact analysis inputs.
3. From the repository root run `bash run_all.sh`. To rebuild the figures from the archived results alone, run `python scripts/create_v12_figures.py` from the same directory. Figure 3 is edited in the SVG source and exported with the Arial font family.

Only the manifest and readme in `data_raw/` are tracked. The original data providers distribute the participant-level inputs. Supplementary Table S3 maps datasets to analysis scripts and outputs. The main figure sources are in `figures/`.

## Prospective prediction sensitivity

Supplementary Table S5 can be rebuilt from the repository root by running the original Fried script, then `Rscript analysis/07_fried_foldwise_inertia_sensitivity.R`. The second script recreates the original 500 partitions and, when the original CSV is present, checks that all three original model R² series agree within 10⁻¹⁰. The additional mean-plus-SD comparison and two training-fold pooled estimates use those same partitions. A rerun from a temporary copy of this package with public Fried inputs reproduced the three outputs byte for byte.

- `results/fried_2022_foldwise_inertia_cv_summary.csv`
- `results/fried_2022_foldwise_inertia_cv_draws.csv`
- `results/fried_2022_foldwise_inertia_cv_diagnostics.csv`
