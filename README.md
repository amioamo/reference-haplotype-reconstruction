# reference-haplotype-reconstruction

Code for reconstructing anonymous participant-level carrier matrices from aggregate Beacon carrier-count responses using public reference haplotypes.

Associated manuscript: *Public reference haplotypes reveal individual-level privacy risks in genomic data-sharing Beacons*.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11+ recommended. PyTorch is required only for the LD/AF optimization baseline (Saleem et al.).

## Data

Preprocessed 1000 Genomes panels and manifests live under `data/`. See [data/README.md](data/README.md) for file layout, sample partitions, and instructions to rebuild panels from IGSR downloads.

## Experiment entry points

Run from the repository root. All paper-facing analyses use the shared R=100 reference panel unless noted.

Main-text figures follow the Results section order in the manuscript. Note that figure **asset filenames** (`fig3_…`, `fig4_…`, `fig5_…`) do not match those numbers: e.g. Results Fig. 3 uses `fig5_release_policy.png`, Fig. 4 uses `fig3_reference_matching.png`, and Fig. 5 uses `fig4_mechanism_controls.png`.

| Script | Results section | Manuscript figure(s) | Figure asset(s) | Default results directory |
|--------|-------------------|----------------------|-----------------|---------------------------|
| `scripts/experiments/run_cohort_scaling.py` | Cohort-size sensitivity; mechanism controls | Fig. 1; Fig. 5 | `fig1_cohort_scaling`, `fig4_mechanism_controls`; Supp. Table S2 & `supp_runtime_scaling` | `results/experiments/n_sensitivity_shared_panel/` |
| `scripts/experiments/run_participant_privacy.py` | Participant-level similarity | Fig. 2 | `fig2_participant_privacy` | `results/experiments/row_privacy_template_count_shared_panel/` |
| `scripts/experiments/run_release_policies.py` | Release policies | Fig. 3 | `fig5_release_policy`; Supp. Table S1, `supp_fig_policy_by_method` (count-perturbation $\Delta$F1), & `supp_fig_query_limitation` (query limits) | `results/experiments/defended_beacon_extended_shared_panel/` |
| `scripts/experiments/run_reference_matching.py` | Reference-population matching | Fig. 4 | `fig3_reference_matching` | `results/experiments/multiancestry_reference_matching_all_wrong_shared_panel/` |

Example (full cohort-size grid):

```bash
python3 scripts/experiments/run_cohort_scaling.py \
  --beacon-sizes 25,50,100,250
```

Smaller smoke run:

```bash
python3 scripts/experiments/run_cohort_scaling.py \
  --beacon-sizes 25 --max-windows 1 --max-replicates 1
```

Pass `--help` to any script for full options.

## Core library

The proposed method is `reference_haplotype_reconstruction` in `src/beacon_reconstruction/reconstruction.py`. Baselines and evaluation utilities are in the same package:

- `src/beacon_reconstruction/baselines.py` — count-only and local LD refinement
- `src/beacon_reconstruction/ld_af_baseline.py` — LD/AF optimization baseline
- `src/beacon_reconstruction/evaluation.py` — row alignment and privacy metrics

## Citation

If you use this code, please cite the associated article and archive DOI (to be added upon Zenodo deposit).

## License

MIT License. See [LICENSE](LICENSE).
