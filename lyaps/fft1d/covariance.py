"""Covariance of the mean P1D: sub-forest groups, covariance, bootstrap of the
covariance and bootstrap of the average P1D."""

import logging
from functools import partial

import numpy as np
from astropy.stats import bootstrap
from astropy.table import Table

from lyaps.fft1d.parallel import run_covariances, run_in_blocks
from lyaps.fft1d.utils import (
    cov_table_regular_slice,
    inverse_variance_snr,
    mean_p1d_table_regular_slice,
)

_available_covariance_normalizations = ["neff", "cochran"]


def initialize_covariance_table(
    p1d_table,
    kbin_edges,
    nbins_z,
    nbins_k,
    apply_z_weights,
    compute_covariance,
    compute_bootstrap,
    compute_bootstrap_average,
):
    """Covariance table (hdu[3] of the output) and k-bin index of the modes.

    The covariance and bootstrap are skipped without sub_forest_id or with
    redshift weights.

    Return
    ------
    cov_table, k_index, compute_covariance, compute_bootstrap
    """
    k_index = None
    if compute_covariance or compute_bootstrap:
        if "sub_forest_id" not in p1d_table.columns:
            logging.getLogger("log").warning(
                """sub_forest_id cannot be computed from individual pk files,
                necessary to compute covariance. Skipping calculation"""
            )
            compute_covariance, compute_bootstrap = False, False
            cov_table = None

        elif apply_z_weights:
            logging.getLogger("log").warning(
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

            # k bin of each mode, -1 outside the bins. Strict inequalities
            # at both k edges: a mode on an edge belongs to no bin.
            k = np.asarray(p1d_table["k"])
            k_index = np.searchsorted(kbin_edges, k, side="right") - 1
            in_bins = (k_index >= 0) & (k_index < nbins_k)
            in_bins[in_bins] &= k[in_bins] > kbin_edges[k_index[in_bins]]
            k_index[~in_bins] = -1
    else:
        cov_table = None
    return cov_table, k_index, compute_covariance, compute_bootstrap


def compute_covariance_table(
    p1d_table,
    mean_p1d_table,
    cov_table,
    k_index,
    snrfit_table,
    weight_method,
    zbin_edges,
    zbin_centers,
    n_chunks,
    nbins_z,
    nbins_k,
    kbin_edges,
    compute_covariance,
    compute_bootstrap,
    compute_bootstrap_average,
    number_worker,
    number_bootstrap,
    number_bootstrap_average,
    covariance_normalization,
):
    """Groups the P1D of each sub-forest in each redshift bin, then fills
    cov_table with the covariance and the bootstrap covariances."""
    if compute_covariance or compute_bootstrap:
        logging.getLogger("log").info("Computation of p1d groups for covariance matrix calculation")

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

    if compute_bootstrap:
        # Sub-forest indices of each resample, None for an empty redshift bin
        boot_ids = []
        for izbin in range(nbins_z):
            number_sub_forests = len(p1d_groups[izbin][0])
            if number_sub_forests > 0:
                boot_ids.append(
                    np.array(
                        bootstrap(np.arange(number_sub_forests), number_bootstrap)
                    ).astype(int)
                )
            else:
                boot_ids.append(np.full(number_bootstrap, None))

    if compute_covariance:
        logging.getLogger("log").info("Computation of covariance matrix")
    if compute_bootstrap:
        logging.getLogger("log").info("Computing covariance matrix with bootstrap method")
    output_cov, boot_cov = run_covariances(
        number_worker,
        p1d_groups,
        (
            partial(compute_cov, nbins_k, normalization=covariance_normalization)
            if compute_covariance
            else None
        ),
        (
            partial(
                compute_resample_cov,
                nbins_k=nbins_k,
                normalization=covariance_normalization,
            )
            if compute_bootstrap
            else None
        ),
        boot_ids if compute_bootstrap else None,
    )

    for izbin in range(nbins_z):
        index_cov = cov_table_regular_slice(izbin, nbins_k)
        if compute_covariance:
            cov_table["covariance"][index_cov[0] : index_cov[1]] = output_cov[izbin]
        if compute_bootstrap:
            cov_table["boot_covariance"][index_cov[0] : index_cov[1]] = np.nanmean(
                boot_cov[izbin], axis=0
            )
            cov_table["error_boot_covariance"][index_cov[0] : index_cov[1]] = (
                np.nanstd(boot_cov[izbin], axis=0)
            )

    if compute_bootstrap_average:
        logging.getLogger("log").info("Computing covariance matrix with bootstrap on the average P1D")
        for izbin in range(nbins_z):
            p1d_weights_z, p1d_groups_z = p1d_groups[izbin]
            if len(p1d_weights_z) == 0:
                boot_average_cov = np.full(nbins_k * nbins_k, np.nan)
            else:
                boot_id_average = np.array(
                    bootstrap(np.arange(len(p1d_weights_z)), number_bootstrap_average)
                ).astype(int)
                boot_average_pk = compute_average_bootstrap_z(
                    p1d_weights_z, p1d_groups_z, boot_id_average
                )
                del boot_id_average
                boot_average_cov = np.cov(np.transpose(boot_average_pk))
                boot_average_cov = np.ravel(boot_average_cov)

            index_cov = cov_table_regular_slice(izbin, nbins_k)
            cov_table["boot_average_covariance"][
                index_cov[0] : index_cov[1]
            ] = boot_average_cov


def compute_resample_cov(p1d_weights, p1d_groups, boot_id, nbins_k, normalization):
    """Covariance of one bootstrap resample of the sub-forests of a redshift bin.

    Arguments
    ---------
    p1d_weights, p1d_groups (array-like):
    Weights and grouped P1D of the sub-forests (see compute_p1d_groups).

    boot_id (array-like or None):
    Sub-forest indices of the resample, None for an empty redshift bin.

    nbins_k (int), normalization (str):
    See compute_cov.

    Return
    ------
    covariance (array-like):
    Covariance coefficients of the resample (compute_cov).
    """
    if boot_id is None:
        weights_boot, groups_boot = [], []
    else:
        weights_boot, groups_boot = p1d_weights[boot_id], p1d_groups[boot_id]
    return compute_cov(nbins_k, weights_boot, groups_boot, normalization=normalization)


def compute_average_bootstrap_z(p1d_weights, p1d_groups, boot_ids):
    """Average P1D of each bootstrap resample of the sub-forests of a redshift bin.

    NaN weights or products are left out (as np.nansum). The resamples are
    computed by blocks (run_in_blocks), see average_pk_resamples.

    Arguments
    ---------
    p1d_weights  (array-like):
    Weights of the grouped P1D of each sub-forest (number of sub-forests x k bins).

    p1d_groups (array-like):
    P1D of each sub-forest grouped in the wavenumber bins.

    boot_ids (array-like):
    Sub-forest indices of each resample (number of resamples x number of sub-forests).

    Return
    ------
    boot_average_pk (array-like):
    Average P1D of each resample (number of resamples x k bins).
    """
    weighted_groups = p1d_weights * p1d_groups
    weighted_groups[np.isnan(weighted_groups)] = 0.0
    weights = np.where(np.isnan(p1d_weights), 0.0, p1d_weights)
    return run_in_blocks(
        partial(average_pk_resamples, weights, weighted_groups), boot_ids, len(weights)
    )


def average_pk_resamples(weights, weighted_groups, boot_ids):
    """Average P1D of bootstrap resamples of the sub-forests.

    The average of resample r is sum_i c_ri w_i P_i / sum_i c_ri w_i, with
    c_ri the number of times sub-forest i is drawn in resample r (a matrix
    product). Equal to the weighted mean of the drawn sub-forests up to
    rounding (the terms are summed in another order). The weights are
    non-negative: a resample whose weights are all zero gets NaN.

    Arguments
    ---------
    weights, weighted_groups (array-like):
    w_i and w_i P_i of each sub-forest (number of sub-forests x k bins), no NaN.

    boot_ids (array-like):
    Sub-forest indices of each resample (number of resamples x number of sub-forests).

    Return
    ------
    average_pk (array-like):
    Average P1D of each resample (number of resamples x k bins).
    """
    number_sub_forests = len(weights)
    # Draw counts c_ri: resample r's indices shifted to row r of the matrix
    shifted_ids = boot_ids + number_sub_forests * np.arange(len(boot_ids))[:, None]
    counts = np.bincount(
        shifted_ids.ravel(), minlength=len(boot_ids) * number_sub_forests
    ).reshape(len(boot_ids), number_sub_forests)
    counts = counts.astype(float)
    sum_weights = counts @ weights
    sum_weighted_groups = counts @ weighted_groups
    measured = ~np.all(sum_weights == 0.0, axis=1)
    average_pk = np.full(sum_weights.shape, np.nan)
    average_pk[measured] = sum_weighted_groups[measured] / sum_weights[measured]
    return average_pk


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
