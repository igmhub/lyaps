# Output files

A run writes in `out dir`:

```
out dir/
├── .config.ini                       configuration used
├── Log/run.log                       log (slurm mode: run-task<i>.log)
├── FourierDelta/fourier-delta-*.fits.gz
└── mean_Pk1d_*.fits.gz               with run fft1d, or lyaps-fft1d
```

## Fourier-delta files

One file per input delta file (`grouping output method = file`, named after
it: `delta-91.fits.gz` → `fourier-delta-91.fits.gz`) or per chunk redshift
(`redshift`). One HDU per chunk.

Header: the header of the forest in the delta file (`LOS_ID`, `TARGETID`,
`RA`, `DEC`, `Z`, `MEANSNR`, `MEANRESO`, `MEANRESO_PIX`, `DELTA_LAMBDA`, ...),
plus `CHUNK_ID` (index of the chunk in the forest, numbered as picca) and
`MEANZ` (mean redshift of the chunk).

Columns, one row per Fourier mode:

| Column | Content |
|---|---|
| `DELTA` | Fourier transform of the chunk's delta (complex) |
| `WAVENUMBER` | wavenumber: 1/Å for a linear grid, s/km for a logarithmic grid (the unit is not written in the file) |
| `WAVENUMBER_WEIGHTS` | 1 for every mode (not used by fft1d) |
| `DELTA_NOISE` | Fourier transform of one noise realisation (complex; cross-exposure estimator) |
| `POWER_SPECTRUM_NOISE` | noise power, mean over the `number noise realization` realisations |
| `DELTA_DIFF` | Fourier transform of the exposure difference `DIFF` (complex) |
| `RESOLUTION_CORRECTION` | resolution correction R²(k) |
| `RESOLUTION_CORRECTION_RAW` | R²(k) before its average over the mask window (`power normalisation = mask` only; window matrix) |
| `DELTA_WEIGHT` | Fourier transform of the pixel weights (complex) |
| `POWER_SPECTRUM_WEIGHT` | squared modulus of `DELTA_WEIGHT` (window matrix) |

## Mean P1D file

Name: `output file`, or by default
`mean_Pk1d_<weight method>[_medians][_snr_cut][_vel][_rebin<n>].fits.gz`.

| HDU | Content |
|---|---|
| 1 | one row per (redshift bin, wavenumber bin): `zbin`, `index_zbin`, `N` (number of chunk modes in the bin), then for each quantity `mean<q>`, `error<q>`, `min<q>`, `max<q>`, `median<q>` |
| 2 | one row per redshift bin: `z_min`, `z_max`, `k_min`, `k_max`, `N_chunks`; header `VELUNITS`, `NQSO` |
| 3 | with `covariance` or `bootstrap`: `zbin`, `index_zbin`, `N`, `covariance`, `k1`, `k2`, one row per pair of wavenumber bins |
| `WINDOW`, `WINDOW_K` | with `window`: window matrix (redshift bin, wavenumber bin, fine mode) and its fine wavenumbers |

Quantities of HDU 1: `k`, `Pk_raw`, `Pk_noise`, `Pk_diff`, `cor_reso`, `Pk`
(the P1D: (`Pk_raw` − `Pk_noise`) / `cor_reso`), `forest_z`, `forest_snr`,
`Delta2` (k P / π), `Pk_norescor`, `Pk_nonoise`, `Pk_noraw`.
In velocity units (`velocity units = True`) k is in s/km and P in km/s.
