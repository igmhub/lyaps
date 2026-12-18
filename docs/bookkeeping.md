# Bookkeeping

`lyaps-bookkeeping <configuration file>` runs one analysis variant from the
spectra: it writes and runs the picca delta extraction, then lyaps on its
deltas, in folders named after the variant.

## Folders

```text
<base dir>/<delta folder name>/
├── Delta/                       picca deltas
├── Log/                         picca logs and lyaps_<run name>.log
├── picca_delta_extraction.ini   picca configuration
└── p1d_<run name>/              lyaps out dir (FourierDelta/, .config.ini, mean P1D)
```

The delta folder name is
`<region>-<spectra>[-lines_<lines name>]-cat_<catalog name>[-dla_<dla name>][-bal_<bal>][-<suffix>]`;
masks not set are left out. Fields are joined by `-`, so the labels cannot
contain `-`. Several lyaps runs (`run name`) can use the same deltas.

`spectra` follows from the noise options:

| `noise estimate` | `cross exposure` | `spectra` | picca |
|---|---|---|---|
| pipeline | False | `coadd` | pipeline coadds |
| diff | False | `picca_coadd` | `use non-coadded spectra = True` |
| pipeline | True | `exposures` | also `keep single exposures = True`, `delta extraction single exposure = indiv` |

The same options set `noise estimator` and `cross exposure` of `[fft1d]`.

## Configuration

`[bookkeeping]`:

| Option | |
|---|---|
| `base dir` | folder of the variants (mandatory) |
| `region` | `lya` (1050–1180 Å), `SB1` (1270–1380 Å), `SB2` (1410–1520 Å) rest frame; default `lya` |
| `noise estimate`, `cross exposure` | see above; default `pipeline`, `False` |
| `spectra dir` | picca input directory (with `run deltas`) |
| `catalog name`, `catalog file` | quasar catalogue label (mandatory) and file (with `run deltas`) |
| `lines name`, `lines file` | sky-line mask, set together |
| `dla name`, `dla file` | DLA mask, set together |
| `bal` | BAL mask with the catalogue, `bal index type` (`ai` or `bi`) |
| `suffix` | free label at the end of the folder name |
| `run name` | lyaps output folder `p1d_<run name>` (mandatory) |
| `run deltas`, `run lyaps` | run picca, run lyaps; default `True` |

Paths may contain environment variables. picca (`picca_delta_extraction.py`)
must be installed for `run deltas`.

`[picca <section>]` (optional) change or add picca options, e.g.
`[picca data]` with `uniquify night targetid = True`. The defaults are the
options of the DESI DR1 measurement; the folders, the rest-frame window, the
spectra options and the masks come from `[bookkeeping]` and cannot be set here.

`[general]`, `[delta]`, `[fourier]`, `[fft1d]`: as for `lyaps`
([Configuration](configuration.md)), without `in dir`, `out dir`, `log dir`,
`log` (`[general]`) and `noise estimator`, `cross exposure` (`[fft1d]`), set
by the bookkeeping. `run deltas` cannot be used with `processing mode = slurm`.

Example: `lyaps/example/desi_dr1_bookkeeping.ini`, the DESI DR1 variant
(`lya-coadd-lines_DESIEDR-cat_iron_highz_20240305_nobal_BI-dla_iron_highz_CNN_GP_naimcuts-bal_ai`);
its picca configuration is the DR1 one.
