# lyaps

[![tests](https://github.com/igmhub/lyaps/actions/workflows/tests.yml/badge.svg)](https://github.com/igmhub/lyaps/actions/workflows/tests.yml)
[![docs](https://github.com/igmhub/lyaps/actions/workflows/docs.yml/badge.svg)](https://igmhub.github.io/lyaps/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Python package for power spectrum calculation with Lyman-alpha forests.

## What it does

lyaps measures the one-dimensional Lyman-alpha forest flux power spectrum
(P1D) with an FFT estimator. It reads delta files (picca format), cuts,
fills masked pixels and splits or zero-pads each forest into chunks, then
Fourier transforms each chunk with its noise power and resolution
correction, and writes the Fourier-space chunks grouped by file or redshift.
`lyaps.fft1d` averages the chunks in redshift and wavenumber bins into a mean
P1D with its covariance.

```
delta files ─► lyaps.io ─► lyaps.deltas ─► lyaps.fourier ─► fourier-delta-*.fits.gz
                (read)     (cut, fill,      (FFT, noise,
                            split / pad)     resolution)

fourier-delta-*.fits.gz ─► lyaps.fft1d ─► mean_Pk1d_*.fits.gz
                           (mean P1D, covariance)
```

## Features

Fourier step (`lyaps`):

- Chunking: split each forest into parts (picca rule: number of parts
  capped by the measured pixels), split it in redshift bins, or zero-pad it
  on the full telescope wavelength grid (one chunk per redshift bin).
- Masked pixels filled after chunking; linear and logarithmic (eBOSS)
  wavelength grids.
- Pixel weights `file`, `ivar`, `flat` or `mask`, with two power
  normalisations: `picca` (number of pixels, as DR1) or `mask` (sum of squared
  weights, resolution averaged over the mask window).
- Noise power from pipeline noise realisations, seeded per chunk (default) or
  globally per file as picca, or from the exposure difference.
- Resolution correction from the resolution matrix (`mean_kernel` as picca,
  or `mean_window`) or from a Gaussian of the mean resolution, with the pixel
  window.
- Common exposure mask for single-exposure deltas, for the cross-exposure
  estimator.
- Processing modes `separated`, `file` and `slurm` (one task per file subset).

Mean P1D (`lyaps.fft1d`):

- Mean, and optionally median, P1D per (z, k) bin, in Angstrom or velocity
  units; weights `no_weights` or `fit_snr` (variance fitted against SNR by
  non-negative least squares); optional redshift interpolation weights, SNR
  cuts and sky-line mask correction.
- Covariance between k bins from the sub-forests (centred estimator,
  normalisation `neff` as DR1 or `cochran`), bootstrap covariance (one
  resample at a time) and bootstrap average; NaN where a bin is not measured.
- Noise estimator `pipeline` or `diff`.
- Cross-exposure estimator: pairs of exposures of the same forest and chunk.
- Window matrix of the mean P1D (zero padding with `mask` normalisation),
  including cross-exposure chunks.
- Vectorised averaging and covariance (binned sums instead of per-chunk loops).

## Validation on DESI DR1

With `lyaps/example/desi_dr1_*.ini` (global noise seed 4, flat weights,
`picca` normalisation) and DR1's six hand-removed forests dropped as in DR1,
lyaps reproduces the DR1 picca measurement: the same 443,148 chunks, and
`K`, `PK_RAW` and `COR_RESO` to 1.6e-10. The mean P1D differs from DR1 only
through the noise realisations: with DR1's noise power substituted, it agrees
to a median relative difference of 1e-11 (one bin above 1e-4: z = 5.0, 8
chunks, 2 %, 0.05σ, from the SNR fit). The comparison is with DR1's raw
picca mean, not the published post-processed P1D.

## Install

```bash
git clone https://github.com/igmhub/lyaps
cd lyaps
pip install -e .
```

## Quick start

One configuration file per run; `lyaps/example/` holds the DESI DR1 ones
(`explanatory.ini` explains every option). Set `in dir` and `out dir`, then:

```bash
lyaps lyaps/example/desi_dr1_full.ini         # Fourier step + mean P1D

# with Slurm: Fourier step in slurm mode, then the mean P1D alone
srun -n 128 lyaps lyaps/example/desi_dr1_lyaps_fourier.ini
lyaps-fft1d lyaps/example/desi_dr1_fft1d_averaging.ini
```

From Python: `lyaps.main.process_all(config)`, with a file path or a dict.

Documentation: <https://igmhub.github.io/lyaps/>

## Tests

```bash
pip install -e ".[dev]"
pytest
```

One end-to-end test on two small DESI DR1 delta files (`test/data`).

## Release

Every push to `main` bumps the patch version (workflow `bumpversion.yml`). Put
`[bump minor]` or `[bump major]` in the commit message (for a pull request, the
merge commit message) to bump that part, tag `v<version>` and create the GitHub
release; `[no bump]` skips the bump.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

GPL-3.0 — see [`LICENSE`](LICENSE).
