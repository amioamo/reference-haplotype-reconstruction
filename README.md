# Structure-Guided Reconstruction Attacks on Genomic Data Sharing Beacons

Reference implementation of a structure-guided attack that reconstructs anonymous participant-level carrier matrices from aggregate Beacon carrier-count responses using public reference haplotypes.

Associated manuscript: *Structure-Guided Reconstruction Attacks on Genomic Data Sharing Beacons*.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11+ recommended. PyTorch is required only for the LD/AF optimization baseline (Saleem et al.).

## Data

Preprocessed 1000 Genomes panels and manifests live under `data/`. See [data/README.md](data/README.md) for file layout, sample partitions, and instructions to rebuild panels from IGSR downloads.

## Core library

The structure-guided reconstruction attack is implemented by `reference_haplotype_reconstruction` in `src/beacon_reconstruction/reconstruction.py`. It greedily selects reference-derived multi-locus templates while tracking the released carrier-frequency profile, permits template reuse, and then projects the selected template onto the released count constraints exactly.

Baselines and evaluation utilities are in the same package:

- `src/beacon_reconstruction/baselines.py` — count-only and local LD refinement
- `src/beacon_reconstruction/ld_af_baseline.py` — LD/AF optimization baseline
- `src/beacon_reconstruction/evaluation.py` — row alignment and privacy metrics

## Citation

If you use this code, please cite the associated article and archive DOI (to be added upon Zenodo deposit).

## License

MIT License. See [LICENSE](LICENSE).
