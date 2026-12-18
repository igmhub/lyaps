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
`lyaps.fft1d` averages per-chunk P1D files into a mean P1D with covariance.

```
delta files ─► lyaps.io ─► lyaps.deltas ─► lyaps.fourier ─► fourier-delta-*.fits.gz
                (read)     (cut, fill,      (FFT, noise,
                            split / pad)     resolution)
```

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
