"""Module defining a set of functions to postprocess files produced by fourier.py.

This module provides 3 main functions:
    - read_pk1d:
        Read all HDUs in an individual "P1D" FITS file and stacks
        all data in one table
    - compute_mean_pk1d:
        Compute the mean P1D in a given (z,k) grid of bins, from individual
        "P1Ds" of individual chunks
    - parallelize_p1d_comp:
        Main function, runs read_pk1d in parallel, then runs compute_mean_pk1d
See the respective documentation for details
"""

import glob
import os
from functools import partial
from multiprocessing import Pool

import fitsio
import numpy as np
from astropy.stats import bootstrap
from astropy.table import Table, vstack
from scipy.optimize import nnls
from scipy.stats import binned_statistic

from lyaps.constants import ABSORBER_IGM, SPEED_LIGHT
from lyaps.fft1d.cross_exposure import cross_exposure_chunks
from lyaps.fft1d.utils import MEANPK_FITRANGE_SNR, fitfunc_variance_pk1d
from lyaps.fft1d.window import (
    _window_table_columns,
    add_window_columns,
    compute_window,
    window_columns,
    write_window,
)
from lyaps.fourier import FourierSpaceDelta
from lyaps.utils import userprint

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
                        userprint(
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
                userprint(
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


def mean_p1d_table_regular_slice(izbin, nbins_k):
    """Return the arguments of a slice of mean P1D table for a given redshift.

    Arguments
    ---------
    izbin (int):
    Current redshift bin being considered.

    nbins_k (int):
    Number of k bins.

    Return
    ------
    Arguments of a slice of mean P1D table.
    """
    return izbin * nbins_k, (izbin + 1) * nbins_k


def cov_table_regular_slice(izbin, nbins_k):
    """Return the arguments of a slice of covariance table for a given redshift.

    Arguments
    ---------
    izbin (int):
    Current redshift bin being considered.

    nbins_k (int):
    Number of k bins.

    Return
    ------
    Arguments of a slice of covariance table.
    """
    return izbin * nbins_k * nbins_k, (izbin + 1) * nbins_k * nbins_k


def compute_mean_pk1d(
    p1d_table,
    z_array,
    zbin_edges,
    kbin_edges,
    weight_method,
    apply_z_weights=False,
    nomedians=False,
    velunits=False,
    output_snrfit=None,
    compute_covariance=False,
    compute_bootstrap=False,
    number_bootstrap=50,
    compute_bootstrap_average=False,
    number_bootstrap_average=1000,
    number_worker=8,
    covariance_normalization="neff",
    window=False,
):
    """Compute mean P1D in a set of given (z,k) bins, from individual chunks P1Ds.

    Arguments
    ---------
    p1d_table: astropy.table.Table
    Individual Pk1Ds of the contributing forest chunks, stacked in one table using "read_pk1d",
    Contains 'k', 'Pk_raw', 'Pk_noise', 'Pk_diff', 'cor_reso', 'Pk', 'forest_z', 'forest_snr',
            'Delta2', 'Pk_norescor', 'Pk_nonoise', 'Pk_noraw'

    z_array: Array of float
    Mean z of each contributing chunk, stacked in one array using "read_pk1d"

    zbin_edges: Array of float
    Edges of the redshift bins we want to use

    kbin_edges: Array of float
    Edges of the wavenumber bins we want to use, either in (Angstrom)-1 or s/km

    weight_method: string
    2 possible options:
        'fit_snr': Compute mean P1D with weights estimated by fitting dispersion vs SNR
        'no_weights': Compute mean P1D without weights

    apply_z_weights: Bool
    If True, each chunk contributes to two nearest redshift bins with a linear weighting scheme.

    nomedians: Bool
    Skip computation of median quantities

    velunits: Bool
    Compute P1D in velocity units by converting k on-the-fly from AA-1 to s/km

    output_snrfit: string
    If weight_method='fit_snr', the results of the fit can be saved to an ASCII file.
    The file contains (z k a b standard_dev_points) for the "Pk" variable, for each (z,k) point

    compute_covariance: Bool
    If True, compute statistical covariance matrix of the mean P1D.
    Requires  p1d_table to contain 'sub_forest_id', since correlations are computed
    within individual forests.

    compute_bootstrap: Bool
    If True, compute statistical covariance using a simple bootstrap method.

    compute_bootstrap_average: Bool
    If True, compute covariance using the bootstrap of P1D averages.

    number_bootstrap: int
    Number of bootstrap samples used if compute_bootstrap is True.

    number_bootstrap: int
    Number of bootstrap samples used if compute_bootstrap_average is True.

    number_worker: int
    Calculations of mean P1Ds and covariances are run parallel over redshift bins.

    covariance_normalization: str
    Prefactor of the covariance and bootstrap covariance, 'neff' (default)
    or 'cochran' (see compute_cov).

    Return
    ------
    meanP1d_table: astropy.table.Table
    One row per (z,k) bin; one column per statistics (eg. meanPk, errorPk_noise...)
    Other columns: 'N' (nb of chunks used), 'index_zbin' (index of associated
    row in metadata_table), 'zbin'

    metadata_table: astropy.table.Table
    One row per z bin; column values z_min/max, k_min/max, N_chunks
    """
    # Initializing stats we want to compute on data
    stats_array = ["mean", "error", "min", "max"]
    if not nomedians:
        stats_array += ["median"]

    p1d_table_cols = p1d_table.colnames
    p1d_table_cols.remove("forest_id")
    if "sub_forest_id" in p1d_table_cols:
        p1d_table_cols.remove("sub_forest_id")

    p1d_table_cols = [col for col in p1d_table_cols if "Delta_" not in col]
    p1d_table_cols = [col for col in p1d_table_cols if col not in _window_table_columns]

    # Convert data into velocity units
    if velunits:
        conversion_factor = (
            ABSORBER_IGM["LYA"] * (1.0 + p1d_table["forest_z"])
        ) / SPEED_LIGHT
        p1d_table["k"] *= conversion_factor
        for col in p1d_table_cols:
            if "Pk" in col:
                p1d_table[col] /= conversion_factor

    # Initialize mean_p1d_table of len = (nzbins * nkbins) corresponding to hdu[1] in final ouput
    mean_p1d_table = Table()
    nbins_z, nbins_k = len(zbin_edges) - 1, len(kbin_edges) - 1
    mean_p1d_table["zbin"] = np.zeros(nbins_z * nbins_k)
    mean_p1d_table["index_zbin"] = np.zeros(nbins_z * nbins_k, dtype=int)
    mean_p1d_table["N"] = np.zeros(nbins_z * nbins_k, dtype=int)
    for col in p1d_table_cols:
        for stats in stats_array:
            mean_p1d_table[stats + col] = np.ones(nbins_z * nbins_k) * np.nan

    # Initialize metadata_table of len = nbins_z corresponding to hdu[2] in final output
    metadata_table = Table()
    metadata_table["z_min"] = zbin_edges[:-1]
    metadata_table["z_max"] = zbin_edges[1:]
    metadata_table["k_min"] = kbin_edges[0] * np.ones(nbins_z)
    metadata_table["k_max"] = kbin_edges[-1] * np.ones(nbins_z)

    if compute_covariance or compute_bootstrap:
        if "sub_forest_id" not in p1d_table.columns:
            userprint(
                """sub_forest_id cannot be computed from individual pk files,
                necessary to compute covariance. Skipping calculation"""
            )
            compute_covariance, compute_bootstrap = False, False
            cov_table = None

        elif apply_z_weights:
            userprint(
                """Covariance calculations are not compatible redshift weighting yes.
                Skipping calculation"""
            )
            compute_covariance, compute_bootstrap = False, False
            cov_table = None

        else:
            # Initialize cov_table of len = (nzbins * nkbins * nkbins)
            # corresponding to hdu[3] in final ouput
            cov_table = Table()
            cov_table["zbin"] = np.zeros(nbins_z * nbins_k * nbins_k)
            cov_table["index_zbin"] = np.zeros(nbins_z * nbins_k * nbins_k, dtype=int)
            cov_table["N"] = np.zeros(nbins_z * nbins_k * nbins_k, dtype=int)
            cov_table["covariance"] = np.zeros(nbins_z * nbins_k * nbins_k)
            cov_table["k1"] = np.zeros(nbins_z * nbins_k * nbins_k)
            cov_table["k2"] = np.zeros(nbins_z * nbins_k * nbins_k)

            if compute_bootstrap:
                cov_table["boot_covariance"] = np.zeros(nbins_z * nbins_k * nbins_k)
                cov_table["error_boot_covariance"] = np.zeros(
                    nbins_z * nbins_k * nbins_k
                )
            if compute_bootstrap_average:
                cov_table["boot_average_covariance"] = np.zeros(
                    nbins_z * nbins_k * nbins_k
                )

            k_index = np.full(len(p1d_table["k"]), -1, dtype=int)
            for ikbin, _ in enumerate(kbin_edges[:-1]):  # First loop 1) k bins
                select = (p1d_table["k"] < kbin_edges[ikbin + 1]) & (
                    p1d_table["k"] > kbin_edges[ikbin]
                )  # select a specific k bin
                k_index[select] = ikbin
    else:
        cov_table = None

    # Number of chunks in each redshift bin
    n_chunks, _, _ = binned_statistic(
        z_array, z_array, statistic="count", bins=zbin_edges
    )
    metadata_table["N_chunks"] = n_chunks

    zbin_centers = np.around((zbin_edges[1:] + zbin_edges[:-1]) / 2, 5)
    if weight_method == "fit_snr":
        snrfit_table = np.zeros(
            (nbins_z * nbins_k, 13)
        )  # 13 entries: z k a b + 9 SNR bins used for the fit
    else:
        snrfit_table = None

    userprint("Computing average p1d")
    # Main loop 1) z bins
    params_pool = [[izbin] for izbin, _ in enumerate(zbin_edges[:-1])]

    func = partial(
        compute_average_pk_redshift,
        p1d_table,
        p1d_table_cols,
        weight_method,
        apply_z_weights,
        nomedians,
        nbins_z,
        zbin_centers,
        zbin_edges,
        n_chunks,
        nbins_k,
        kbin_edges,
    )
    if number_worker == 1:
        output_mean = [func(p[0]) for p in params_pool]
    else:
        with Pool(number_worker) as pool:
            output_mean = pool.starmap(func, params_pool)

    fill_average_pk(
        nbins_z,
        nbins_k,
        output_mean,
        mean_p1d_table,
        p1d_table_cols,
        weight_method,
        snrfit_table,
        nomedians,
    )

    if compute_covariance or compute_bootstrap:
        userprint("Computation of p1d groups for covariance matrix calculation")

        p1d_groups = []
        for izbin in range(nbins_z):

            zbin_array = np.full(nbins_k * nbins_k, zbin_centers[izbin])
            index_zbin_array = np.full(nbins_k * nbins_k, izbin, dtype=int)
            kbin_centers = (kbin_edges[1:] + kbin_edges[:-1]) / 2
            k1_array, k2_array = np.meshgrid(kbin_centers, kbin_centers, indexing="ij")
            k1_array = np.ravel(k1_array)
            k2_array = np.ravel(k2_array)
            select = mean_p1d_table["index_zbin"] == izbin
            n_array = np.ravel(
                np.outer(mean_p1d_table["N"][select], mean_p1d_table["N"][select])
            )
            index_cov = cov_table_regular_slice(izbin, nbins_k)
            cov_table["zbin"][index_cov[0] : index_cov[1]] = zbin_array
            cov_table["index_zbin"][index_cov[0] : index_cov[1]] = index_zbin_array
            cov_table["k1"][index_cov[0] : index_cov[1]] = k1_array
            cov_table["k2"][index_cov[0] : index_cov[1]] = k2_array
            cov_table["N"][index_cov[0] : index_cov[1]] = n_array

            if n_chunks[izbin] == 0:
                p1d_weights_z, p1d_groups_z = [], []
            else:
                p1d_weights_z, p1d_groups_z = compute_p1d_groups(
                    weight_method,
                    nbins_k,
                    zbin_edges,
                    izbin,
                    p1d_table,
                    k_index,
                    snrfit_table,
                )

            p1d_groups.append(
                [
                    p1d_weights_z,
                    p1d_groups_z,
                ]
            )

        compute_and_fill_covariance(
            compute_covariance,
            compute_bootstrap,
            compute_bootstrap_average,
            nbins_k,
            nbins_z,
            p1d_groups,
            number_worker,
            number_bootstrap,
            number_bootstrap_average,
            cov_table,
            covariance_normalization=covariance_normalization,
        )

    window_arrays = None
    if window:
        if apply_z_weights:
            raise ValueError("The window matrix is not implemented with redshift weights.")
        userprint("Computing window matrices")
        window_arrays = compute_window(
            p1d_table, weight_method, zbin_edges, kbin_edges, snrfit_table
        )

    if output_snrfit is not None:
        np.savetxt(
            output_snrfit,
            snrfit_table,
            fmt="%.5e",
            header="Result of fit: Variance(Pks) vs SNR\n"
            "SNR bin edges used: 1,  2,  3,  4,  5,  6,  7,  8,  9, 10\n"
            "z k a b standard_dev_points",
        )

    return mean_p1d_table, metadata_table, cov_table, window_arrays


def fill_average_pk(
    nbins_z,
    nbins_k,
    output_mean,
    mean_p1d_table,
    p1d_table_cols,
    weight_method,
    snrfit_table,
    nomedians,
):
    """Fill the average P1D table for all redshift and k bins.

    Arguments
    ---------
    nbins_z: int,
    Number of redshift bins.

    nbins_k: int,
    Number of k bins.

    output_mean: tuple of numpy ndarray,
    Result of the mean calculation

    mean_p1d_table: numpy ndarray,
    Table to fill.

    p1d_table_cols: List of str,
    Column names in the input table to be averaged.

    weight_method: string
    2 possible options:
        'fit_snr': Compute mean P1D with weights estimated by fitting dispersion vs SNR
        'no_weights': Compute mean P1D without weights

    snrfit_table: numpy ndarray,
    Table containing SNR fit infos

    nomedians: bool,
    If True, do not use median values in the fit to the SNR.

    Return
    ------
    None

    """
    for izbin in range(nbins_z):  # Main loop 1) z bins
        (
            zbin_array,
            index_zbin_array,
            n_array,
            mean_array,
            variance_array,
            min_array,
            max_array,
            median_array,
            snrfit_array,
        ) = (*output_mean[izbin],)
        index_mean = mean_p1d_table_regular_slice(izbin, nbins_k)

        mean_p1d_table["zbin"][index_mean[0] : index_mean[1]] = zbin_array
        mean_p1d_table["index_zbin"][index_mean[0] : index_mean[1]] = index_zbin_array
        mean_p1d_table["N"][index_mean[0] : index_mean[1]] = n_array
        for icol, col in enumerate(p1d_table_cols):
            mean_p1d_table["mean" + col][index_mean[0] : index_mean[1]] = mean_array[
                icol
            ]
            mean_p1d_table["error" + col][index_mean[0] : index_mean[1]] = np.sqrt(
                variance_array[icol]
            )
            mean_p1d_table["min" + col][index_mean[0] : index_mean[1]] = min_array[icol]
            mean_p1d_table["max" + col][index_mean[0] : index_mean[1]] = max_array[icol]
            if not nomedians:
                mean_p1d_table["median" + col][index_mean[0] : index_mean[1]] = (
                    median_array[icol]
                )
        if weight_method == "fit_snr":
            snrfit_table[index_mean[0] : index_mean[1], :] = snrfit_array


def fit_variance_snr(snr_bins, standard_dev):
    """Fit fitfunc_variance_pk1d to the variance measured in SNR bins.

    The model amp / (snr - 1)**2 + zero_point is linear in its two
    non-negative coefficients: NNLS gives the exact least-squares solution.

    Arguments
    ---------
    snr_bins (array-like):
    Centers of the SNR bins.

    standard_dev (array-like):
    Standard deviation of the values in each SNR bin.

    Return
    ------
    coef (array-like):
    Fitted coefficients (amp, zero_point).
    """
    design = np.column_stack([1 / (snr_bins - 1) ** 2, np.ones(len(snr_bins))])
    coef, _ = nnls(design, standard_dev**2)
    return coef


def inverse_variance_snr(snr, amp, zero_point):
    """Inverse of the variance fitted as a function of SNR (fitfunc_variance_pk1d).

    A zero fitted variance (no dispersion in the bin, e.g. one mode per SNR bin)
    gives a weight of one, i.e. equal weights in the bin.

    Arguments
    ---------
    snr (array-like):
    Signal-to-noise ratio of the chunks.

    amp, zero_point (float or array-like):
    Fitted coefficients.

    Return
    ------
    weights (array-like):
    Inverse variance, one where the fitted variance is zero.
    """
    variance = np.asarray(fitfunc_variance_pk1d(snr, amp, zero_point), dtype=float)
    return np.divide(1.0, variance, out=np.ones_like(variance), where=variance != 0)


def binned_mean_std(index, values, nbins):
    """Mean and standard deviation (ddof=0, as np.std) of values in each bin.

    Arguments
    ---------
    index (array-like):
    Bin index of each value.

    values (array-like):
    Values.

    nbins (int):
    Number of bins.

    Return
    ------
    mean, standard_dev (array-like):
    Mean and standard deviation per bin, NaN for empty bins.
    """
    count = np.bincount(index, minlength=nbins)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(index, weights=values, minlength=nbins) / count
        standard_dev = np.sqrt(
            np.bincount(index, weights=(values - mean[index]) ** 2, minlength=nbins)
            / count
        )
    return mean, standard_dev


def compute_average_pk_redshift(
    p1d_table,
    p1d_table_cols,
    weight_method,
    apply_z_weights,
    nomedians,
    nbins_z,
    zbin_centers,
    zbin_edges,
    n_chunks,
    nbins_k,
    kbin_edges,
    izbin,
):
    """Compute the average P1D table for the given redshift and k bins.

    The function computes the mean P1D table for each redshift and k bin.
    If there are no chunks in a given bin, the rows in the
    table for that bin will be filled with NaNs.
    The mean value for each bin is calculated using a weighting method,
    either a fit to the SNR or using weights based on the redshift.

    Arguments
    ---------
    p1d_table: numpy ndarray,
    Table containing the data to be averaged.

    p1d_table_cols: List of str,
    Column names in the input table to be averaged.

    weight_method: str,
    Method to weight the data.

    apply_z_weights: bool,
    If True, apply redshift weights.

    nomedians: bool,
    If True, do not use median values in the fit to the SNR.

    nbins_z: int,
    Number of redshift bins.

    zbin_centers: numpy ndarray,
    Centers of the redshift bins.

    zbin_edges: numpy ndarray,
    Edges of the redshift bins.

    n_chunks: numpy ndarray,
    Number of chunks in each redshift bin.

    nbins_k: int,
    Number of k bins.

    kbin_edges: numpy ndarray,
    Edges of the k bins.

    izbin: int,
    Index of the current redshift bin.

    Return
    ------
    zbin_array
    index_zbin_array
    n_array
    mean_array
    variance_array
    min_array
    max_array
    median_array
    snrfit_array
    """
    n_array = np.zeros(nbins_k, dtype=int)
    zbin_array = np.zeros(nbins_k)
    index_zbin_array = np.zeros(nbins_k, dtype=int)
    mean_array = []
    variance_array = []
    min_array = []
    max_array = []
    if not nomedians:
        median_array = []
    else:
        median_array = None
    if weight_method == "fit_snr":
        snrfit_array = np.zeros((nbins_k, 13))
    else:
        snrfit_array = None

    for col in p1d_table_cols:
        mean_array.append(np.zeros(nbins_k))
        variance_array.append(np.zeros(nbins_k))
        min_array.append(np.zeros(nbins_k))
        max_array.append(np.zeros(nbins_k))
        if not nomedians:
            median_array.append(np.zeros(nbins_k))

    if n_chunks[izbin] == 0:  # Fill rows with NaNs
        zbin_array[:] = zbin_centers[izbin]
        index_zbin_array[:] = izbin
        n_array[:] = 0
        for icol, col in enumerate(p1d_table_cols):
            mean_array[icol][:] = np.nan
            variance_array[icol][:] = np.nan
            min_array[icol][:] = np.nan
            max_array[icol][:] = np.nan
            if not nomedians:
                median_array[icol][:] = np.nan
        if weight_method == "fit_snr":
            snrfit_array[:] = np.nan

        return (
            zbin_array,
            index_zbin_array,
            n_array,
            mean_array,
            variance_array,
            min_array,
            max_array,
            median_array,
            snrfit_array,
        )

    if apply_z_weights:  # special chunk selection in that case
        delta_z = zbin_centers[1:] - zbin_centers[:-1]
        if not np.allclose(delta_z, delta_z[0], atol=1.0e-3):
            raise ValueError("z bins should have equal widths with apply_z_weights.")
        delta_z = delta_z[0]
        if izbin in (0, nbins_z - 1):
            # First and last bin: in order to avoid edge effects,
            #    use only chunks within the bin
            z_low, z_high = zbin_edges[izbin], zbin_edges[izbin + 1]
        else:
            z_low, z_high = zbin_centers[izbin - 1], zbin_centers[izbin + 1]
    else:
        z_low, z_high = zbin_edges[izbin], zbin_edges[izbin + 1]
    forest_z = np.asarray(p1d_table["forest_z"])
    select_z = (forest_z > z_low) & (forest_z < z_high)

    # Modes of the redshift bin and index of their k bin. Strict inequalities
    # at both k edges: a mode on an edge belongs to no bin.
    k = np.asarray(p1d_table["k"])[select_z]
    k_index = np.searchsorted(kbin_edges, k, side="right") - 1
    in_bins = (k_index >= 0) & (k_index < nbins_k)
    in_bins[in_bins] &= k[in_bins] > kbin_edges[k_index[in_bins]]
    modes = np.flatnonzero(select_z)[in_bins]
    k_index = k_index[in_bins]

    zbin_array[:] = zbin_centers[izbin]
    index_zbin_array[:] = izbin
    # Counts the number of chunks in each (z,k) bin
    n_array[:] = np.bincount(k_index, minlength=nbins_k)
    for ikbin in np.flatnonzero(n_array == 0):
        userprint(
            "Warning: 0 chunks found in bin "
            + str(zbin_edges[izbin])
            + "<z<"
            + str(zbin_edges[izbin + 1])
            + ", "
            + str(kbin_edges[ikbin])
            + "<k<"
            + str(kbin_edges[ikbin + 1])
        )
    if apply_z_weights:
        redshift_weights = 1.0 - np.abs(forest_z[modes] - zbin_centers[izbin]) / delta_z

    # Bins left at zero (as initialized) when not computed
    if weight_method == "no_weights":
        computed = n_array > 0
        for icol, col in enumerate(p1d_table_cols):
            values = np.asarray(p1d_table[col])[modes]
            if apply_z_weights:
                sum_redshift_weights = np.bincount(
                    k_index, weights=redshift_weights, minlength=nbins_k
                )
                mean = (
                    np.bincount(
                        k_index, weights=values * redshift_weights, minlength=nbins_k
                    )
                    / sum_redshift_weights
                )
                _, standard_dev = binned_mean_std(k_index, values, nbins_k)
                # simple analytic expression:
                variance = (
                    standard_dev
                    * (
                        np.sqrt(
                            np.bincount(
                                k_index, weights=redshift_weights**2, minlength=nbins_k
                            )
                        )
                        / sum_redshift_weights
                    )
                ) ** 2
            else:
                mean, standard_dev = binned_mean_std(k_index, values, nbins_k)
                # unbiased estimate: num_chunks-1
                with np.errstate(divide="ignore", invalid="ignore"):
                    variance = (standard_dev / np.sqrt(n_array - 1)) ** 2
            mean_array[icol][computed] = mean[computed]
            variance_array[icol][computed] = variance[computed]

    elif weight_method == "fit_snr":
        snr_bin_edges = np.arange(MEANPK_FITRANGE_SNR[0], MEANPK_FITRANGE_SNR[1] + 1, 1)
        snr_bins = (snr_bin_edges[:-1] + snr_bin_edges[1:]) / 2
        nbins_snr = len(snr_bins)

        data_snr = np.asarray(p1d_table["forest_snr"])[modes]
        mask_nan_p1d_values = (~np.isnan(np.asarray(p1d_table["Pk"])[modes])) & (
            ~np.isnan(data_snr)
        )
        k_index_valid = k_index[mask_nan_p1d_values]
        data_snr = data_snr[mask_nan_p1d_values]
        if apply_z_weights:
            redshift_weights = redshift_weights[mask_nan_p1d_values]

        # Index of the (k bin, SNR bin) of the modes in the SNR fit range,
        # SNR bins assigned as binned_statistic does
        if len(data_snr) > 0:
            snr_index = (
                binned_statistic(
                    data_snr, data_snr, statistic="count", bins=snr_bin_edges
                ).binnumber
                - 1
            )
        else:
            snr_index = np.zeros(0, dtype=int)
        in_snr_range = (snr_index >= 0) & (snr_index < nbins_snr)
        k_snr_index = k_index_valid[in_snr_range] * nbins_snr + snr_index[in_snr_range]
        count_snr = np.bincount(k_snr_index, minlength=nbins_k * nbins_snr).reshape(
            nbins_k, nbins_snr
        )

        def standard_dev_snr(values):
            """Standard deviation of values in each (k bin, SNR bin)."""
            _, standard_dev = binned_mean_std(
                k_snr_index, values[in_snr_range], nbins_k * nbins_snr
            )
            return standard_dev.reshape(nbins_k, nbins_snr)

        def fit_snr_all_kbins(standard_dev):
            """Fit of the variance vs SNR in each computed k bin."""
            coef = np.zeros((nbins_k, 2))
            for ikbin in np.flatnonzero(computed):
                fitted = ~np.isnan(standard_dev[ikbin])
                coef[ikbin] = fit_variance_snr(
                    snr_bins[fitted], standard_dev[ikbin, fitted]
                )
            return coef

        standard_dev_full = standard_dev_snr(
            np.asarray(p1d_table["Pk"])[modes][mask_nan_p1d_values]
        )
        computed = (
            (n_array > 0)
            & (np.bincount(k_index_valid, minlength=nbins_k) > 0)
            & np.any(~np.isnan(standard_dev_full), axis=1)
        )
        coef = fit_snr_all_kbins(standard_dev_full)
        data_snr[data_snr > MEANPK_FITRANGE_SNR[1]] = MEANPK_FITRANGE_SNR[1]
        data_snr[data_snr < 1.01] = 1.01
        weights = inverse_variance_snr(
            data_snr, coef[k_index_valid, 0], coef[k_index_valid, 1]
        )
        snrfit_array[computed, 0] = zbin_centers[izbin]
        snrfit_array[computed, 1] = (kbin_edges[:-1] + kbin_edges[1:])[computed] / 2.0
        snrfit_array[computed, 2:4] = coef[computed]
        snrfit_array[computed, 4:] = standard_dev_full[computed]

        for icol, col in enumerate(p1d_table_cols):
            data_values = np.asarray(p1d_table[col])[modes][mask_nan_p1d_values]
            # Fit function to observed dispersion in col:
            standard_dev_col = standard_dev_snr(data_values)
            coef_col = fit_snr_all_kbins(standard_dev_col)
            # Model variance from fit function
            weights_col = inverse_variance_snr(
                data_snr, coef_col[k_index_valid, 0], coef_col[k_index_valid, 1]
            )
            if apply_z_weights:
                sum_weights = np.bincount(
                    k_index_valid, weights=weights * redshift_weights, minlength=nbins_k
                )
                mean = (
                    np.bincount(
                        k_index_valid,
                        weights=data_values * (weights * redshift_weights),
                        minlength=nbins_k,
                    )
                    / sum_weights
                )
                # Variance of this mean, weighted by the Pk and redshift
                # weights, with 1 / weights_col the variance of each mode of col
                variance = (
                    np.bincount(
                        k_index_valid,
                        weights=(weights * redshift_weights) ** 2 / weights_col,
                        minlength=nbins_k,
                    )
                    / sum_weights**2
                )
            else:
                sum_weights = np.bincount(k_index_valid, weights=weights, minlength=nbins_k)
                mean = (
                    np.bincount(
                        k_index_valid, weights=data_values * weights, minlength=nbins_k
                    )
                    / sum_weights
                )
                # Variance of this mean, weighted by the Pk weights, with
                # 1 / weights_col the variance of each mode of col
                variance = (
                    np.bincount(
                        k_index_valid,
                        weights=weights**2 / weights_col,
                        minlength=nbins_k,
                    )
                    / sum_weights**2
                )
            # No dispersion in col: zero error. Dispersion not measured
            # (no SNR bin with two modes): NaN
            variance[~np.any(coef_col, axis=1)] = 0.0
            measured = np.any((count_snr >= 2) & ~np.isnan(standard_dev_col), axis=1)
            variance[~measured] = np.nan
            mean_array[icol][computed] = mean[computed]
            variance_array[icol][computed] = variance[computed]

    else:
        raise ValueError("Option for 'weight_method' argument not found")

    # Minimum, maximum and median over all the modes of each bin
    if not nomedians:
        order = np.argsort(k_index, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(n_array)])
    for icol, col in enumerate(p1d_table_cols):
        values = np.asarray(p1d_table[col])[modes]
        minimum = np.full(nbins_k, np.inf)
        maximum = np.full(nbins_k, -np.inf)
        np.minimum.at(minimum, k_index, values)
        np.maximum.at(maximum, k_index, values)
        min_array[icol][computed] = minimum[computed]
        max_array[icol][computed] = maximum[computed]
        if not nomedians:
            values = values[order]
            for ikbin in np.flatnonzero(computed):
                median_array[icol][ikbin] = np.median(
                    values[bounds[ikbin] : bounds[ikbin + 1]]
                )
    return (
        zbin_array,
        index_zbin_array,
        n_array,
        mean_array,
        variance_array,
        min_array,
        max_array,
        median_array,
        snrfit_array,
    )


def compute_and_fill_covariance(
    compute_covariance,
    compute_bootstrap,
    compute_bootstrap_average,
    nbins_k,
    nbins_z,
    p1d_groups,
    number_worker,
    number_bootstrap,
    number_bootstrap_average,
    cov_table,
    covariance_normalization="neff",
):
    """Compute the covariance and bootstrap covariance and fill the corresponding
    cov_table variable

    compute_covariance: Bool
    If True, compute statistical covariance matrix of the mean P1D.
    Requires  p1d_table to contain 'sub_forest_id', since correlations are computed
    within individual forests.

    compute_bootstrap: Bool
    If True, compute statistical covariance using a simple bootstrap method.

    compute_bootstrap_average: Bool
    If True, compute covariance using the bootstrap of P1D averages.

    nbins_k (int):
    Number of k bins.

    nbins_z (int):
    Number of z bins.

    p1d_groups (array-like):
    Individual p1d pixels grouped in the same wavenumber binning for all subforest

    number_worker: int
    Calculations of mean P1Ds and covariances are run parallel over redshift bins.

    number_bootstrap: int
    Number of bootstrap samples used if compute_bootstrap is True.

    number_bootstrap: int
    Number of bootstrap samples used if compute_bootstrap_average is True.

    cov_table (array-like):
    Covariance table to fill.

    covariance_normalization: str
    Prefactor of the covariance, 'neff' or 'cochran' (see compute_cov).

    Return
    ------
    None
    """

    if compute_covariance:
        userprint("Computation of covariance matrix")

        func = partial(
            compute_cov,
            nbins_k,
            normalization=covariance_normalization,
        )
        if number_worker == 1:
            output_cov = [func(*p1d_group) for p1d_group in p1d_groups]
        else:
            with Pool(number_worker) as pool:
                output_cov = pool.starmap(func, p1d_groups)

        for izbin in range(nbins_z):
            covariance_array = output_cov[izbin]
            index_cov = cov_table_regular_slice(izbin, nbins_k)
            cov_table["covariance"][index_cov[0] : index_cov[1]] = covariance_array

    if compute_bootstrap:
        userprint("Computing covariance matrix with bootstrap method")
        # Resampled sub-forest indices only: the resampled groups are built
        # one at a time in compute_bootstrap_cov_z.
        params_bootstrap = []
        for izbin in range(nbins_z):
            number_sub_forests = len(p1d_groups[izbin][0])
            if number_sub_forests > 0:
                bootid = np.array(
                    bootstrap(np.arange(number_sub_forests), number_bootstrap)
                ).astype(int)
            else:
                bootid = np.full(number_bootstrap, None)
            params_bootstrap.append([p1d_groups[izbin][0], p1d_groups[izbin][1], bootid])

        func = partial(compute_bootstrap_cov_z, nbins_k, covariance_normalization)
        if number_worker == 1:
            output_boot = [func(*p) for p in params_bootstrap]
        else:
            with Pool(number_worker) as pool:
                output_boot = pool.starmap(func, params_bootstrap)

        for izbin in range(nbins_z):
            index_cov = cov_table_regular_slice(izbin, nbins_k)
            cov_table["boot_covariance"][index_cov[0] : index_cov[1]] = output_boot[
                izbin
            ][0]
            cov_table["error_boot_covariance"][index_cov[0] : index_cov[1]] = (
                output_boot[izbin][1]
            )

    if compute_bootstrap_average:
        userprint("Computing covariance matrix with bootstrap on the average P1D")
        for izbin in range(nbins_z):
            p1d_groups_z = p1d_groups[izbin]

            if len(p1d_groups_z[0]) == 0:
                boot_average_cov = np.full(nbins_k * nbins_k, np.nan)
            else:
                boot_id_average = np.array(
                    bootstrap(np.arange(len(p1d_groups_z[0])), number_bootstrap_average)
                ).astype(int)

                func = partial(
                    compute_average_bootstrap_z,
                    p1d_groups[izbin][0],
                    p1d_groups[izbin][1],
                )
                if number_worker == 1:
                    boot_average_pk = [func(boot_id) for boot_id in boot_id_average]
                else:
                    with Pool(number_worker) as pool:
                        boot_average_pk = pool.map(func, boot_id_average)

                boot_average_cov = np.cov(np.transpose(np.array(boot_average_pk)))
                boot_average_cov = np.ravel(boot_average_cov)

            index_cov = cov_table_regular_slice(izbin, nbins_k)
            cov_table["boot_average_covariance"][
                index_cov[0] : index_cov[1]
            ] = boot_average_cov


def compute_bootstrap_cov_z(
    nbins_k,
    normalization,
    p1d_weights,
    p1d_groups,
    bootid,
):
    """Mean and standard deviation of the covariance over bootstrap resamples
    of the sub-forests of one redshift bin, one resample at a time.

    Arguments
    ---------
    nbins_k (int):
    Number of k bins.

    normalization (str):
    Prefactor of the covariance (see compute_cov).

    p1d_weights  (array-like):
    Weights associated with p1d pixels for all subforest, used in the calculation of covariance.

    p1d_groups (array-like):
    Individual p1d pixels grouped in the same wavenumber binning for all subforest

    bootid (array-like):
    Sub-forest indices of each resample, None for an empty redshift bin.

    Return
    ------
    mean_cov, std_cov (array-like):
    Mean and standard deviation over resamples of the covariance coefficients.
    """
    boot_cov = []
    for boot_id in bootid:
        if boot_id is None:
            weights_boot, groups_boot = [], []
        else:
            weights_boot, groups_boot = p1d_weights[boot_id], p1d_groups[boot_id]
        boot_cov.append(
            compute_cov(nbins_k, weights_boot, groups_boot, normalization=normalization)
        )
    return np.nanmean(boot_cov, axis=0), np.nanstd(boot_cov, axis=0)


def compute_average_bootstrap_z(
    p1d_weights,
    p1d_groups,
    boot_id,
):
    """Compute the average P1D using bootstrap method.

    Arguments
    ---------
    p1d_weights  (array-like):
    Weights associated with p1d pixels for all subforest, used in the calculation of covariance.

    p1d_groups (array-like):
    Individual p1d pixels grouped in the same wavenumber binning for all subforest

    Return
    ------
    (array-like):
    Array of average P1D.
    """
    weights_id = p1d_weights[boot_id, :]
    group_id = p1d_groups[boot_id, :]
    if np.nansum(weights_id) == 0.0:
        return np.full(group_id.shape[-1], np.nan)
    return np.nansum(weights_id * group_id, axis=0) / np.nansum(weights_id, axis=0)


def compute_p1d_groups(
    weight_method,
    nbins_k,
    zbin_edges,
    izbin,
    p1d_table,
    k_index,
    snrfit_table,
):
    """Compute the P1D groups before covariance matrix calculation.
    Put all the P1D in the same k grid.

    Arguments
    ---------
    weight_method: str,
    Method to weight the data.

    nbins_k (int):
    Number of k bins.

    zbin_edges (array-like):
    All redshift bins.

    izbin (int):
    Current redshift bin being considered.

    p1d_table (array-like):
    Table of 1D power spectra, with columns 'Pk' and 'sub_forest_id'.

    k_index (array-like):
    Array of indices for k-values, with -1 indicating values outside of the k bins.

    snrfit_table: numpy ndarray,
    Table containing SNR fit infos

    Return
    ------
    p1d_weights  (array-like):
    Weights associated with p1d pixels for all subforest, used in the calculation of covariance.

    p1d_groups (array-like):
    Individual p1d pixels grouped in the same wavenumber binning for all subforest
    """

    select_z = (p1d_table["forest_z"] < zbin_edges[izbin + 1]) & (
        p1d_table["forest_z"] > zbin_edges[izbin]
    )
    # Remove modes that are not associated with any wavenumber bin.
    k_index_z = k_index[select_z]
    in_bins = k_index_z >= 0
    k_index_z = k_index_z[in_bins]
    pk = np.asarray(p1d_table["Pk"])[select_z][in_bins]
    if weight_method == "fit_snr":
        index_slice = mean_p1d_table_regular_slice(izbin, nbins_k)
        snrfit_z = snrfit_table[index_slice[0] : index_slice[1], :]
        weights = inverse_variance_snr(
            np.asarray(p1d_table["forest_snr"])[select_z][in_bins],
            snrfit_z[k_index_z, 2],
            snrfit_z[k_index_z, 3],
        )
    else:
        weights = np.ones(len(pk))

    # One group per sub-forest, in sorted sub_forest_id order (as astropy group_by)
    _, group_index = np.unique(
        np.asarray(p1d_table["sub_forest_id"])[select_z][in_bins],
        return_inverse=True,
    )
    group_index = group_index.ravel()
    number_groups = group_index.max() + 1 if len(group_index) > 0 else 0

    # Weighted mean of the finite P1D values of each (sub-forest, k bin),
    # NaN weights left out (as np.nansum). Empty bins: zero weight and value.
    finite = np.isfinite(pk)
    weights = np.where(np.isnan(weights), 0.0, weights)
    bin_index = (group_index * nbins_k + k_index_z)[finite]
    size = number_groups * nbins_k
    count = np.bincount(bin_index, minlength=size)
    p1d_weights = np.bincount(bin_index, weights=weights[finite], minlength=size)
    weighted_sum = np.bincount(
        bin_index, weights=(weights * pk)[finite], minlength=size
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        p1d_groups = np.where(count > 0, weighted_sum / p1d_weights, 0.0)

    return (
        p1d_weights.reshape(number_groups, nbins_k),
        p1d_groups.reshape(number_groups, nbins_k),
    )


def compute_cov(
    nbins_k,
    p1d_weights,
    p1d_groups,
    normalization="neff",
):
    """Compute the covariance of a set of 1D power spectra.
    This is a new version of the covariance calculation.
    It needs that the input data are expressed on the same
    wavenumber grid. The calculation is then performed in
    an entire vectorized way.

    The groups are centred on their weighted mean before the outer
    products: differences between the mean P1D of the sub-forests then
    enter only at second order, and the variance is never negative.

    Arguments
    ---------

    nbins_k (int):
    Number of k bins.

    p1d_weights  (array-like):
    Weights associated with p1d pixels for all subforest, used in the calculation of covariance.

    p1d_groups (array-like):
    Individual p1d pixels grouped in the same wavenumber binning for all subforest

    normalization (str):
    Prefactor of the centred sum C_mn = sum_s w_sm w_sn (P_sm - P_m)(P_sn - P_n):
        'neff': 1 / (W_m W_n - sum_s w_sm w_sn), with W_m = sum_s w_sm:
            on the diagonal, the scatter divided by n_eff - 1, with
            n_eff = W_m^2 / sum_s w_sm^2. Estimator of DESI DR1
            (arXiv:2505.09493, appendix A).
        'cochran': n / (n - 1) / (W_m W_n), with n the number of sub-forests:
            linearised variance of a ratio estimator (Cochran 1977;
            Gatz & Smith 1995, Atmos. Environ. 29, 1185).
        Both reduce to C_mn / (n (n - 1)) for unit weights and
        sub-forests that all have modes in both bins.

    Return
    ------
    covariance_array (array-like):
    Array of covariance coefficients.
    """

    if len(p1d_groups) == 0:
        return np.full(nbins_k * nbins_k, np.nan)

    mean_pk_from_groups = np.nansum(p1d_weights * p1d_groups, axis=0) / np.nansum(
        p1d_weights, axis=0
    )

    sum_p1d_weights = np.nansum(p1d_weights, axis=0)
    weights_sum_product = np.outer(sum_p1d_weights, sum_p1d_weights)

    # Sums over sub-forests of the outer products, as matrix products.
    # NaN entries are set to zero so that they are left out of the sums,
    # as np.nansum does.
    weighted_groups = p1d_weights * (p1d_groups - mean_pk_from_groups)
    weighted_groups = np.where(np.isnan(weighted_groups), 0.0, weighted_groups)
    p1d_groups_product_sum = weighted_groups.T @ weighted_groups
    finite_weights = np.where(np.isnan(p1d_weights), 0.0, p1d_weights)
    weights_product_sum = finite_weights.T @ finite_weights

    del p1d_groups, p1d_weights

    if normalization == "neff":
        prefactor = ((weights_sum_product / weights_product_sum) - 1) ** (-1)
        covariance_matrix = prefactor * (p1d_groups_product_sum / weights_product_sum)
    elif normalization == "cochran":
        number_groups = len(finite_weights)
        prefactor = np.divide(number_groups, number_groups - 1)
        covariance_matrix = prefactor * (p1d_groups_product_sum / weights_sum_product)
    else:
        raise ValueError(
            f"Unknown covariance normalization {normalization}: use 'neff' or 'cochran'"
        )

    covariance_array = np.ravel(covariance_matrix)

    return covariance_array


def compute_cov_not_vectorized(
    p1d_table,
    mean_p1d_table,
    n_chunks,
    k_index,
    nbins_k,
    weight_method,
    snrfit_table,
    izbin,
    select_z,
    sub_forest_ids,
):
    """Compute the covariance of a set of 1D power spectra.
    This is an old implementation which is summing up each individual mode every time.
    This is very slow for large data samples.

    Arguments
    ---------
    p1d_table (array-like):
    Table of 1D power spectra, with columns 'Pk' and 'sub_forest_id'.

    mean_p1d_table (array-like):
    Table of mean 1D power spectra, with column 'meanPk'.

    n_chunks (array-like):
    Array of the number of chunks in each redshift bin.

    k_index (array-like):
    Array of indices for k-values, with -1 indicating values outside of the k bins.

    nbins_k (int):
    Number of k bins.

    weight_method: str,
    Method to weight the data.

    snrfit_table: numpy ndarray,
    Table containing SNR fit infos

    izbin (int):
    Current redshift bin being considered.

    select_z (array-like):
    Boolean array for selecting data points based on redshift.

    sub_forest_ids (array-like):
    Array of chunk ids.

    Return
    ------
    covariance_array (array-like):
    Array of covariance coefficients.
    """
    n_array = np.zeros(nbins_k * nbins_k)
    covariance_array = np.zeros(nbins_k * nbins_k)
    if weight_method == "fit_snr":
        weight_array = np.zeros(nbins_k * nbins_k)

    if n_chunks[izbin] == 0:  # Fill rows with NaNs
        covariance_array[:] = np.nan
        return covariance_array

    # First loop 1) id sub-forest bins
    for sub_forest_id in sub_forest_ids:
        select_id = select_z & (p1d_table["sub_forest_id"] == sub_forest_id)
        selected_pk = p1d_table["Pk"][select_id]
        selected_ikbin = k_index[select_id]

        if weight_method == "fit_snr":
            # Definition of weighted unbiased sample covariance taken from
            # "George R. Price, Ann. Hum. Genet., Lond, pp485-490,
            # Extension of covariance selection mathematics, 1972"
            # adapted with weights w_i = np.sqrt(w_ipk * w_ipk2) for covariance
            # to obtain the right definition of variance on the diagonal
            selected_snr = p1d_table["forest_snr"][select_id]
            index_slice = mean_p1d_table_regular_slice(izbin, nbins_k)
            snrfit_z = snrfit_table[index_slice[0] : index_slice[1], :]
            selected_variance_estimated = fitfunc_variance_pk1d(
                selected_snr, snrfit_z[selected_ikbin, 2], snrfit_z[selected_ikbin, 3]
            )
            # First loop 2) selected pk
            for ipk, _ in enumerate(selected_pk):
                ikbin = selected_ikbin[ipk]
                # First loop 3) selected pk
                for ipk2 in range(ipk, len(selected_pk)):
                    ikbin2 = selected_ikbin[ipk2]
                    if (ikbin2 != -1) & (ikbin != -1):
                        # index of the (ikbin,ikbin2) coefficient on the top of the matrix
                        index = (nbins_k * ikbin) + ikbin2
                        weight = 1 / selected_variance_estimated[ipk]
                        weight2 = 1 / selected_variance_estimated[ipk2]
                        covariance_array[index] = covariance_array[index] + selected_pk[
                            ipk
                        ] * selected_pk[ipk2] * np.sqrt(weight * weight2)
                        n_array[index] = n_array[index] + 1
                        weight_array[index] = weight_array[index] + np.sqrt(
                            weight * weight2
                        )
        else:
            # First loop 2) selected pk
            for ipk, _ in enumerate(selected_pk):
                ikbin = selected_ikbin[ipk]
                # First loop 3) selected pk
                for ipk2 in range(ipk, len(selected_pk)):
                    ikbin2 = selected_ikbin[ipk2]
                    if (ikbin2 != -1) & (ikbin != -1):
                        # index of the (ikbin,ikbin2) coefficient on the top of the matrix
                        index = (nbins_k * ikbin) + ikbin2
                        covariance_array[index] = (
                            covariance_array[index]
                            + selected_pk[ipk] * selected_pk[ipk2]
                        )
                        n_array[index] = n_array[index] + 1
    # Second loop 1) k bins
    for ikbin in range(nbins_k):
        mean_ikbin = mean_p1d_table["meanPk"][(nbins_k * izbin) + ikbin]

        # Second loop 2) k bins
        for ikbin2 in range(ikbin, nbins_k):
            mean_ikbin2 = mean_p1d_table["meanPk"][(nbins_k * izbin) + ikbin2]

            # index of the (ikbin,ikbin2) coefficient on the top of the matrix
            index = (nbins_k * ikbin) + ikbin2
            if weight_method == "fit_snr":
                covariance_array[index] = (
                    covariance_array[index] / weight_array[index]
                ) - mean_ikbin * mean_ikbin2
            else:
                covariance_array[index] = (
                    covariance_array[index] / n_array[index]
                ) - mean_ikbin * mean_ikbin2

            # Same normalization for fit_snr, equivalent to dividing to
            # weight_array[index] if weights are normalized to give
            # sum(weight_array[index]) = n_array[index]
            covariance_array[index] = covariance_array[index] / n_array[index]

            if ikbin2 != ikbin:
                # index of the (ikbin,ikbin2) coefficient on the bottom of the matrix
                index_2 = (nbins_k * ikbin2) + ikbin
                covariance_array[index_2] = covariance_array[index]
                n_array[index_2] = n_array[index]

    # For fit_snr method, due to the SNR fitting scheme used for weighting,
    # the diagonal of the weigthed sample covariance matrix is not equal
    # to the error in mean P1D. This is tested on Ohio mocks.
    # We choose to renormalize the whole covariance matrix.
    if weight_method == "fit_snr":
        # Third loop 1) k bins
        for ikbin in range(nbins_k):
            std_ikbin = mean_p1d_table["errorPk"][(nbins_k * izbin) + ikbin]
            # Third loop 2) k bins
            for ikbin2 in range(ikbin, nbins_k):
                std_ikbin2 = mean_p1d_table["errorPk"][(nbins_k * izbin) + ikbin2]

                # index of the (ikbin,ikbin2) coefficient on the top of the matrix
                index = (nbins_k * ikbin) + ikbin2
                covariance_array[index] = (
                    covariance_array[index]
                    * (std_ikbin * std_ikbin2)
                    / np.sqrt(
                        covariance_array[(nbins_k * ikbin) + ikbin]
                        * covariance_array[(nbins_k * ikbin2) + ikbin2]
                    )
                )

                if ikbin2 != ikbin:
                    # index of the (ikbin,ikbin2) coefficient on the bottom of the matrix
                    index_2 = (nbins_k * ikbin2) + ikbin
                    covariance_array[index_2] = (
                        covariance_array[index_2]
                        * (std_ikbin * std_ikbin2)
                        / np.sqrt(
                            covariance_array[(nbins_k * ikbin) + ikbin]
                            * covariance_array[(nbins_k * ikbin2) + ikbin2]
                        )
                    )

    return covariance_array


def run_averaging(
    data_dir,
    output_file,
    zbin_edges,
    kbin_edges,
    weight_method="no_weights",
    apply_z_weights=False,
    snrcut=None,
    skymask_matrices=None,
    zbins_snrcut=None,
    output_snrfit=None,
    nomedians=False,
    velunits=False,
    overwrite=False,
    ncpu=8,
    compute_covariance=False,
    compute_bootstrap=False,
    number_bootstrap=50,
    compute_bootstrap_average=False,
    number_bootstrap_average=1000,
    cross_exposure=False,
    covariance_normalization="neff",
    window=False,
    noise_estimator="pipeline",
):
    """
    Read individual P1Ds from a set of fourier-delta files and compute P1D statistics.

    Arguments
    ---------
    data_dir: string
    Directory where the fourier-delta-*.fits.gz files are located

    output_file: string
    Output file name

    overwrite: Bool
    Overwrite output file if existing

    ncpu: int
    The I/O function read_pk1d() is run parallel

    Other arguments are as defined
    in compute_mean_pk1d() or read_pk1d()
    """
    if window and apply_z_weights:
        raise ValueError("The window matrix is not implemented with redshift weights.")
    if os.path.exists(output_file) and not overwrite:
        raise RuntimeError("Output file already exists: " + output_file)

    files = glob.glob(os.path.join(data_dir, "fourier-delta*.fits.gz"))
    if len(files) == 0:
        raise FileNotFoundError(f"No fourier-delta*.fits.gz file found in {data_dir}")

    with Pool(ncpu) as pool:
        output_readpk1d = pool.starmap(
            read_pk1d,
            [
                [
                    f,
                    kbin_edges,
                    snrcut,
                    zbins_snrcut,
                    skymask_matrices,
                    cross_exposure,
                    window,
                    noise_estimator,
                ]
                for f in files
            ],
        )

    output_readpk1d = [x for x in output_readpk1d if x is not None]
    p1d_table = vstack([output_readpk1d[i][0] for i in range(len(output_readpk1d))])
    z_array = np.concatenate(
        tuple(output_readpk1d[i][1] for i in range(len(output_readpk1d)))
    )

    userprint("Individual P1Ds read, now computing statistics.")

    mean_p1d_table, metadata_table, cov_table, window_arrays = compute_mean_pk1d(
        p1d_table,
        z_array,
        zbin_edges,
        kbin_edges,
        weight_method,
        apply_z_weights,
        nomedians=nomedians,
        velunits=velunits,
        output_snrfit=output_snrfit,
        compute_covariance=compute_covariance,
        compute_bootstrap=compute_bootstrap,
        number_bootstrap=number_bootstrap,
        compute_bootstrap_average=compute_bootstrap_average,
        number_bootstrap_average=number_bootstrap_average,
        number_worker=ncpu,
        covariance_normalization=covariance_normalization,
        window=window,
    )

    metadata_header = {
        "VELUNITS": velunits,
        "NQSO": len(np.unique(p1d_table["forest_id"])),
    }

    write_mean_pk1d(
        output_file,
        mean_p1d_table,
        metadata_table,
        metadata_header,
        cov_table,
        window_arrays=window_arrays,
    )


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
