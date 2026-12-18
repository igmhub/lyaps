# Getting started

## Install

```bash
git clone https://github.com/igmhub/lyaps
cd lyaps
pip install -e .
```

Python 3.10 or later. This installs two commands, `lyaps` and `lyaps-fft1d`.

## Run

A run is described by one configuration file (see
[Configuration](configuration.md)). The folder `lyaps/example/` holds the
DESI DR1 configurations; set `in dir` and `out dir` before using them.

**Fourier step and mean P1D in one run** (`run fft1d = True`):

```bash
lyaps lyaps/example/desi_dr1_full.ini
```

**On a cluster with Slurm**: the Fourier step in `slurm` processing mode, one
task per process, then the mean P1D alone on the fourier-delta files:

```bash
srun -n 128 lyaps lyaps/example/desi_dr1_lyaps_fourier.ini
lyaps-fft1d lyaps/example/desi_dr1_fft1d_averaging.ini
```

**From Python**, with a file path or a dictionary of sections:

```python
from lyaps.main import process_all

process_all("lyaps/example/desi_dr1_full.ini")
```

`lyaps.fft1d.main.process_all` is the Python equivalent of `lyaps-fft1d`.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The test runs `lyaps` on two small DESI DR1 delta files (`test/data/Delta`,
5 forests) with the DR1 example configuration, and compares the fourier-delta
and mean P1D files with `test/data/reference`. After an intended change of the
outputs, rewrite the reference with:

```bash
pytest --basetemp=/tmp/lyaps_test
rm -r test/data/reference && mkdir test/data/reference
cp -r /tmp/lyaps_test/test_lyaps_dr1_files0/output/{FourierDelta,mean_*.fits.gz} test/data/reference/
```
