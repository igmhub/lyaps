# lyaps

**lyaps** measures the one-dimensional Lyman-alpha forest flux power spectrum
(P1D) with an FFT estimator.

It reads delta files (picca format), cuts the forests, fills the masked pixels,
then splits each forest into chunks or zero-pads it on a fixed wavelength grid.
Each chunk is Fourier transformed with its noise power and resolution
correction, and the Fourier-space chunks are written to `fourier-delta` files.
`lyaps.fft1d` then averages the chunks in redshift and wavenumber bins into a
mean P1D with its covariance.

```
delta files ─► lyaps.io ─► lyaps.deltas ─► lyaps.fourier ─► fourier-delta-*.fits.gz
                (read)     (cut, fill,      (FFT, noise,
                            split / pad)     resolution)

fourier-delta-*.fits.gz ─► lyaps.fft1d ─► mean_Pk1d_*.fits.gz
                           (mean P1D, covariance)
```

With the DESI DR1 configuration (`lyaps/example/`), lyaps reproduces the DR1
picca P1D chunks (`PK_RAW`, `COR_RESO` and `K` to 1.6e-10).

- [Getting started](getting-started.md): install, run the examples, run the tests.
- [Configuration](configuration.md): every option, with its default.
- [Processing modes and formats](modes.md): how the files are read and processed.
- [Output files](outputs.md): the fourier-delta and mean P1D files.
- [API reference](api/index.md): generated from the docstrings.
