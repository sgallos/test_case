# `data/`

This directory holds raw input data for the real-data figure (Fig. 2 of the
paper). It is empty by default.

## Provenance and reproducibility

Any dataset added here must be accompanied by:

1. A line in this README describing the source (URL, DOI, accession code) and
   licence.
2. A fetch / preprocessing script in [scripts/](../scripts/) that downloads
   the data deterministically from a public archive (DANDI, PhysioNet, OSF,
   Zenodo) so the figure can be regenerated from a clean checkout.
3. A `.npz` or `.h5` cache of the post-fetch state if the upstream is large
   or slow, with the cache committed via Git LFS (or excluded from the repo
   and regenerated on demand).

## Currently included

_None._ The dataset for the real-data figure has not yet been selected.
