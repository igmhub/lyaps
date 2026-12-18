"""Reading of the fourier-delta files and writing of the mean P1D file."""

import logging

import fitsio
import numpy as np
from astropy.table import Table, vstack

from lyaps.fft1d.cross_exposure import cross_exposure_chunks
from lyaps.fft1d.window import add_window_columns, window_columns
from lyaps.fourier import FourierSpaceDelta

# Columns of a fourier-delta file used by fourier_delta_to_pk1d_table.
_fourier_columns_for_averaging = [
    "DELTA",
    "WAVENUMBER",
    "POWER_SPECTRUM_NOISE",
    "DELTA_DIFF",
    "RESOLUTION_CORRECTION",
]
# Columns of a fourier-delta file used by cross_exposure_chunks.
_fourier_columns_for_cross_exposure = [
    "DELTA",
    "WAVENUMBER",
    "DELTA_NOISE",
    "RESOLUTION_CORRECTION",
]


def fourier_delta_to_pk1d_table(fourier_delta, noise_estimator="pipeline"):
    """Columns of a picca Pk1D chunk, from a lyaps Fourier chunk.

    Pk = (Pk_raw - noise) / cor_reso, with noise the pipeline noise power
    (noise_estimator "pipeline", as picca's PK) or the power of DELTA_DIFF
    ("diff").
    """
    power_spectrum_diff = fourier_delta.power_spectrum_diff
    if power_spectrum_diff is None:
        power_spectrum_diff = np.zeros_like(fourier_delta.wavenumber)
    return Table(
        {
            "k": fourier_delta.wavenumber,
            "Pk_raw": fourier_delta.power_spectrum_raw,
            "Pk_noise": fourier_delta.power_spectrum_noise,
            "Pk_diff": power_spectrum_diff,
            "cor_reso": fourier_delta.resolution_correction,
            "Pk": fourier_delta.compute_power_spectrum(noise_estimator=noise_estimator),
        }
    )


def read_pk1d(
    filename,
    kbin_edges,
    snrcut=None,
    zbins_snrcut=None,
    skymask_matrices=None,
    cross_exposure=False,
    window=False,
    noise_estimator="pipeline",
):
    """Read Pk1D data from a single file.

    Arguments
    ---------
    filename: string
    Fits file, containing individual "P1D" for each chunk

    kbin_edges: array of floats
    Edges of the wavenumber bins to be later used, in Angstrom^-1

    snrcut: array of floats or None
    Chunks with mean SNR > snrcut are discarded. If len(snrcut)>1,
    zbins_snrcut must be set, so that the cut is made redshift dependent.

    zbins_snrcut: array of floats or None
    Required if len(snrcut)>1. List of redshifts
    associated to the list of snr cuts.

    skymask_matrices: list or None
    if not None, computes a correction associated to skyline masking, for the Pk_raw
    and Pk_noise vectors. This correction makes use of a matrix operation.
    The corrected powers are stored into "Pk_raw_skycorr" and "Pk_noise_skycorr".
    Note that this correction makes sense only after the Pks have been averaged over sightlines.

    cross_exposure: bool
    If True, the chunks are single exposures, replaced by the cross-exposure
    estimator of each (LOS_ID, CHUNK_ID) group (see cross_exposure.py).

    window: bool
    If True, also reads the window matrix ingredients of each chunk (columns
    window_weight, cor_reso_raw and n_fft, the FFT grid size).
    noise_estimator: str
    Noise subtracted in Pk: 'pipeline' (pipeline noise power) or 'diff'
    (power of DELTA_DIFF). Not used with cross_exposure, where the
    cross-exposure estimator has no noise term.

    Return
    ------
    p1d_table: Table
    One entry per mode(k) per chunk

    z_array: array of floats
    Nchunks entry.
    If no chunk is selected, None will be returned instead
    """
    p1d_table = []
    z_array = []
    if skymask_matrices is not None:
        meanz_skymatrices = np.array([x[0] for x in skymask_matrices])
    if cross_exposure and noise_estimator != "pipeline":
        raise ValueError("noise_estimator 'diff' is not available with cross_exposure")
    with fitsio.FITS(filename, "r") as hdus:
        if cross_exposure:
            chunks = cross_exposure_chunks(
                [
                    FourierSpaceDelta.from_fitsio(
                        hdu,
                        columns=_fourier_columns_for_cross_exposure
                        + (window_columns(hdu, filename) if window else []),
                    )
                    for hdu in hdus[1:]
                ],
                window=window,
            )
        else:
            chunks = []
            for hdu in hdus[1:]:
                # DELTA_DIFF is optional
                columns = [
                    c for c in _fourier_columns_for_averaging if c in hdu.get_colnames()
                ]
                if window:
                    columns = columns + window_columns(hdu, filename)
                fourier_delta = FourierSpaceDelta.from_fitsio(hdu, columns=columns)
                chunk_table = fourier_delta_to_pk1d_table(fourier_delta, noise_estimator)
                chunk_header = hdu.read_header()
                if window:
                    add_window_columns(chunk_table, fourier_delta, chunk_header)
                chunks.append((chunk_table, chunk_header))
        for i, (chunk_table, chunk_header) in enumerate(chunks):
            if skymask_matrices is not None:
                chunk_table["Pk_raw_skycorr"] = chunk_table["Pk_raw"]
                chunk_table["Pk_noise_skycorr"] = chunk_table["Pk_noise"]
                (w,) = np.where(
                    np.isclose(meanz_skymatrices, chunk_header["MEANZ"], atol=1.0e-2)
                )
                if len(w) == 1:
                    correction_matrix = skymask_matrices[w[0]][1]
                    ll = len(chunk_table["Pk_raw"])
                    correction_matrix = np.copy(correction_matrix[0:ll, 0:ll])
                    if len(chunk_table["Pk_raw"]) != correction_matrix.shape[0]:
                        logging.getLogger("log").warning(
                            f"""file {filename} hdu {i+1}:"""
                            """Pk_raw doesnt match shape of skymatrix."""
                        )
                    else:
                        chunk_table["Pk_raw_skycorr"] = (
                            correction_matrix @ chunk_table["Pk_raw"]
                        )
                        chunk_table["Pk_noise_skycorr"] = (
                            correction_matrix @ chunk_table["Pk_noise"]
                        )
                chunk_table["Pk_skycorr"] = (
                    chunk_table["Pk_raw_skycorr"] - chunk_table["Pk_noise_skycorr"]
                ) / chunk_table["cor_reso"]

            chunk_table["forest_z"] = float(chunk_header["MEANZ"])
            chunk_table["forest_snr"] = float(chunk_header["MEANSNR"])
            chunk_table["forest_id"] = int(chunk_header["LOS_ID"])
            if "CHUNK_ID" in chunk_header:
                chunk_table["sub_forest_id"] = (
                    f"{chunk_header['LOS_ID']}_{chunk_header['CHUNK_ID']}"
                )

            if snrcut is not None:
                if len(snrcut) > 1:
                    if (zbins_snrcut is None) or (len(zbins_snrcut) != len(snrcut)):
                        raise ValueError(
                            "Please provide same size for zbins_snrcut and snrcut arrays"
                        )
                    zbin_index = np.argmin(np.abs(zbins_snrcut - chunk_header["MEANZ"]))
                    snrcut_chunk = snrcut[zbin_index]
                else:
                    snrcut_chunk = snrcut[0]
                if chunk_header["MEANSNR"] < snrcut_chunk:
                    continue

            # Empirically remove very noisy chunks
            (wk,) = np.where(chunk_table["k"] < kbin_edges[-1])
            if (
                np.abs(chunk_table["Pk_noise"][wk])
                > 1000000 * np.abs(chunk_table["Pk_raw"][wk])
            ).any():
                logging.getLogger("log").warning(
                    f"file {filename} hdu {i+1} has very high noise power: discarded"
                )
                continue

            p1d_table.append(chunk_table)
            z_array.append(float(chunk_header["MEANZ"]))

    if len(p1d_table) == 0:  # No chunk was selected
        return None

    p1d_table = vstack(p1d_table)
    p1d_table["Delta2"] = p1d_table["k"] * p1d_table["Pk"] / np.pi
    p1d_table["Pk_norescor"] = p1d_table["Pk_raw"] - p1d_table["Pk_noise"]
    p1d_table["Pk_nonoise"] = p1d_table["Pk_raw"] / p1d_table["cor_reso"]
    p1d_table["Pk_noraw"] = p1d_table["Pk_noise"] / p1d_table["cor_reso"]
    if skymask_matrices is not None:
        p1d_table["Delta2_skycorr"] = p1d_table["k"] * p1d_table["Pk_skycorr"] / np.pi

    z_array = np.array(z_array)

    return p1d_table, z_array


def write_mean_pk1d(
    output_file,
    mean_p1d_table,
    metadata_table,
    metadata_header,
    cov_table,
    window_arrays=None,
):
    """
    Write a mean p1d file

    Arguments
    ---------
    output_file: string
    Output file name

    mean_p1d_table: Table
    Table containing the mean p1d properties

    metadata_table: Table
    Table containing the metadata

    metadata_header: Table
    Table containing the metadata header to write

    cov_table: Table
    Table containing the covariance of the mean p1d

    window_arrays: tuple or None
    (window, wavenumber) of compute_mean_pk1d, written in the HDUs WINDOW
    (nbins_z, nbins_k, n) and WINDOW_K (nbins_z, n)
    """
    result = fitsio.FITS(output_file, "rw", clobber=True)
    result.write(mean_p1d_table.as_array())
    result.write(
        metadata_table.as_array(),
        header=metadata_header,
    )
    if cov_table is not None:
        result.write(cov_table.as_array())
    if window_arrays is not None:
        write_window(result, window_arrays)
    result.close()


def write_window(fits_file, window_arrays):
    """Write (window, wavenumber) of compute_window in the HDUs WINDOW and WINDOW_K."""
    fits_file.write(window_arrays[0], extname="WINDOW")
    fits_file.write(window_arrays[1], extname="WINDOW_K")
