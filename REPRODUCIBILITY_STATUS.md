# Reproducibility status

## Coverage

This archive provides executable pipelines, source-data provenance, machine-readable outputs, and a completed rerun audit for all six public datasets reported in the manuscript: Sicorello, Blanke, Dejonckheere, Kuczynski, Fried, and Geschwind. The audit was completed on 24 November 2026.

## Scope and use

The archive does not redistribute participant-level source data. Download the public inputs under their original terms, stage them at the documented paths, verify checksums, and run `run_all.sh`. The manuscript's intended use is research-oriented person-level inference; the archive does not validate clinical screening, treatment allocation, or a universal sampling threshold.

## Contents

- `analysis/`: R analyses for Fried and Geschwind.
- `analysis_python/`: Python analyses for Sicorello, Blanke, Dejonckheere, and Kuczynski, plus their shared helper.
- `data_raw/DATASET_MANIFEST.csv`: source locations, expected paths, and audited checksums.
- `results/`: machine-readable rerun outputs.
- `RUN_AUDIT_20261124.md`: audit scope and boundaries.
