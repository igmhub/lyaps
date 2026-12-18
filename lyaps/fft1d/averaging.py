"""Mean P1D in (z, k) bins from the P1D of the individual chunks.

compute_mean_pk1d computes the mean P1D table and the metadata table, and
calls covariance.py for the covariance table and window.py for the window
matrix. The chunks are read with io.read_pk1d; main.run_averaging runs it all.
"""

import logging
from functools import partial

import numpy as np
from astropy.table import Table
from scipy.stats import binned_statistic

from lyaps.constants import ABSORBER_IGM, SPEED_LIGHT
from lyaps.fft1d.covariance import (
    compute_covariance_table,
    initialize_covariance_table,
)
from lyaps.fft1d.parallel import run_per_redshift_bin
from lyaps.fft1d.utils import (
    MEANPK_FITRANGE_SNR,
    fit_variance_snr,
    inverse_variance_snr,
    mean_p1d_table_regular_slice,
)
from lyaps.fft1d.window import _window_table_columns, compute_window

_available_weight_methods = ["no_weights", "fit_snr"]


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

    cov_table, k_index, compute_covariance, compute_bootstrap = (
        initialize_covariance_table(
            p1d_table=p1d_table,
            kbin_edges=kbin_edges,
            nbins_z=nbins_z,
            nbins_k=nbins_k,
            apply_z_weights=apply_z_weights,
            compute_covariance=compute_covariance,
            compute_bootstrap=compute_bootstrap,
            compute_bootstrap_average=compute_bootstrap_average,
        )
    )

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

    logging.getLogger("log").info("Computing average p1d")
    # Main loop 1) z bins
    func = partial(
        compute_average_pk_redshift,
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
    output_mean = run_per_redshift_bin(number_worker, func, p1d_table, nbins_z)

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

    compute_covariance_table(
        p1d_table=p1d_table,
        mean_p1d_table=mean_p1d_table,
        cov_table=cov_table,
        k_index=k_index,
        snrfit_table=snrfit_table,
        weight_method=weight_method,
        zbin_edges=zbin_edges,
        zbin_centers=zbin_centers,
        n_chunks=n_chunks,
        nbins_z=nbins_z,
        nbins_k=nbins_k,
        kbin_edges=kbin_edges,
        compute_covariance=compute_covariance,
        compute_bootstrap=compute_bootstrap,
        compute_bootstrap_average=compute_bootstrap_average,
        number_worker=number_worker,
        number_bootstrap=number_bootstrap,
        number_bootstrap_average=number_bootstrap_average,
        covariance_normalization=covariance_normalization,
    )

    window_arrays = None
    if window:
        if apply_z_weights:
            raise ValueError("The window matrix is not implemented with redshift weights.")
        logging.getLogger("log").info("Computing window matrices")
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


def redshift_range(izbin, apply_z_weights, nbins_z, zbin_edges, zbin_centers):
    """Redshift range (exclusive bounds) of the chunks of redshift bin izbin."""
    if apply_z_weights and izbin not in (0, nbins_z - 1):
        # Chunks contribute to their two nearest bins. First and last bin:
        # in order to avoid edge effects, use only chunks within the bin
        return zbin_centers[izbin - 1], zbin_centers[izbin + 1]
    return zbin_edges[izbin], zbin_edges[izbin + 1]


def compute_average_pk_redshift(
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
    p1d_table,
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

    p1d_table: astropy Table,
    Table containing the data to be averaged.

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
    z_low, z_high = redshift_range(
        izbin, apply_z_weights, nbins_z, zbin_edges, zbin_centers
    )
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
        logging.getLogger("log").warning(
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

    # Minimum, maximum and median over all the modes of each bin: modes
    # sorted by k bin (stable, so in their order within a bin), bin ikbin
    # = values[bounds[ikbin] : bounds[ikbin + 1]]
    order = np.argsort(k_index, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(n_array)])
    nonempty = n_array > 0
    for icol, col in enumerate(p1d_table_cols):
        values = np.asarray(p1d_table[col])[modes][order]
        minimum = np.full(nbins_k, np.inf)
        maximum = np.full(nbins_k, -np.inf)
        if np.any(nonempty):
            minimum[nonempty] = np.minimum.reduceat(values, bounds[:-1][nonempty])
            maximum[nonempty] = np.maximum.reduceat(values, bounds[:-1][nonempty])
        min_array[icol][computed] = minimum[computed]
        max_array[icol][computed] = maximum[computed]
        if not nomedians:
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
