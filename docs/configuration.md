# Configuration

A configuration is an `.ini` file (or a Python dictionary) with four sections:

| Section | Step |
|---|---|
| `[general]` | input and output folders, processing mode, processes, logging |
| `[delta]` | forest cuts, pixel weights, masked pixels, chunks (split or zero padding) |
| `[fourier]` | noise power, resolution correction, power normalisation |
| `[fft1d]` | mean P1D: redshift and wavenumber bins, weights, covariance, window |

`in dir`, `out dir` and `overwrite` (`[general]`) and `fill masked pixels`,
`split forest`, `zero padding`, `split in redshift` (`[delta]`) are
mandatory; every other option takes its default below. A path may start with
an environment variable (`$SCRATCH/...`). `None` sets an option to no value.

All values and their combinations are checked before any file is read: an
unknown option, a value out of its list or an incompatible combination raises
`ConfigError` and nothing is written. The configuration actually used is
written to `out dir/.config.ini`.

`lyaps-fft1d` (fft1d alone) reads `[general]` with `in dir` (the
fourier-delta folder), `out dir`, `overwrite`, `num processors`, `log` and the
logging levels, then `[fft1d]` with the same options as below.

## Examples

| File | Run |
|---|---|
| `desi_dr1_full.ini` | Fourier step and mean P1D, `processing mode = file` |
| `desi_dr1_lyaps_fourier.ini` | Fourier step only, `processing mode = slurm` |
| `desi_dr1_fft1d_averaging.ini` | mean P1D alone (`lyaps-fft1d`) |
| `desi_dr1_bookkeeping.ini` | picca deltas and lyaps run of the DR1 variant (`lyaps-bookkeeping`, [Bookkeeping](bookkeeping.md)) |
| `explanatory.ini` | every option explained (below) |

## All options

Active lines: the values of `desi_dr1_full.ini`. Lines starting with `;`:
options not set in the DR1 examples, with their default.

```ini
--8<-- "lyaps/example/explanatory.ini"
```

## Defaults

The defaults of the options not set in a configuration
(`lyaps.config.default_config`):

::: lyaps.config.default_config
    options:
      show_root_heading: true
      show_attribute_values: true
