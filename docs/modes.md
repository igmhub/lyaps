# Processing modes and formats

## Processing modes

`[general] processing mode`:

| Mode | What runs |
|---|---|
| `file` (default) | each of the `num processors` processes reads, treats and writes one delta file at a time |
| `separated` | all the files are read, then all the deltas are treated, then the Fourier chunks are grouped and written; `reading mode` sets how the files are read |
| `slurm` | as `file`, in each task of an `srun` launch: task *i* of *n* takes the files *i*, *i + n*, *i + 2n*, ... of the sorted list |

In `slurm` mode the task index and count come from `SLURM_PROCID` and
`SLURM_NTASKS` (a `ConfigError` is raised outside `srun`); each task writes its
own log, `run-task<i>.log`. `run fft1d` cannot be used in `slurm` mode, since a
task only sees its own files: run `lyaps-fft1d` afterwards.

`grouping output method = redshift` (one fourier-delta file per chunk redshift)
mixes the files: in `file` mode the chunks go back to the main process to be
grouped; it cannot be used in `slurm` mode with more than one task.

## Reading modes

`[general] reading mode`, used by the `separated` processing mode:

| Mode | Reading |
|---|---|
| `file` (default) | each process reads whole files |
| `hdu` | the raw HDUs are read, then turned into delta objects in parallel |
| `hdu_thread` | as `hdu`, with threads |

## Random noise generator

`[fourier] noise random generator`:

- `chunk` (default): one generator per chunk, seeded with
  (`random seed`, `LOS_ID`, `CHUNK_ID`, and the `EXPID` of single exposures).
  The noise draws do not depend on the number of processes or the mode.
- `global`: numpy's global generator, seeded with `random seed` at the start of
  each file, as picca; needs `num processors = 1` (one process per Slurm task
  in `slurm` mode).

## Delta formats

`[general] delta format`, the picca `save format` names:

| Format | Content |
|---|---|
| `BinTableHDU` (default) | one HDU per forest: `LAMBDA` (or `LOGLAM`), `DELTA` (or `DELTA_BLIND`), `WEIGHT`, `CONT`, `IVAR`, `DIFF`, `RESO`, `RESOMAT`, ... |
| `ImageHDU` | picca image format: one image per column, a `METADATA` table; `reading mode = file` only |

The Fourier step needs `IVAR` for the noise power; picca's `ImageHDU` files
have none, so they can be read but not transformed.

Linear (`LAMBDA`) and logarithmic (`LOGLAM`, eBOSS) wavelength grids are
supported; zero padding needs a linear grid.
