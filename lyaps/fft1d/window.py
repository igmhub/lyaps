"""Window matrix of the mean P1D (arXiv:2505.02904, Lokken et al. 2025, Eq. 2.27).

For zero-padded chunks with the power normalisation mask, the mean P1D of a
(z, k) bin A is predicted by sum_n WINDOW[z, A, n] P(WINDOW_K[z, n]), with P the
undistorted P1D. The window is built in the averaging from two columns of each
chunk: POWER_SPECTRUM_WEIGHT (|FFT(w)|^2) and RESOLUTION_CORRECTION_RAW (R^2).
"""

import numpy as np

from lyaps.fft1d.utils import MEANPK_FITRANGE_SNR

# Columns of a fourier-delta file used by the window matrix (written with the
# power normalisation mask).
_fourier_columns_for_window = [
    "POWER_SPECTRUM_WEIGHT",
    "RESOLUTION_CORRECTION_RAW",
]
# Columns of the P1D table used only by the window matrix (not averaged).
_window_table_columns = ["window_weight", "cor_reso_raw", "n_fft"]


def window_columns(hdu, filename):
    """Fourier-delta columns to read for the window matrix, checked in the HDU."""
    missing = [c for c in _fourier_columns_for_window if c not in hdu.get_colnames()]
    if missing:
        raise ValueError(
            f"The window matrix needs the columns {missing} in {filename} "
            "(Fourier step with 'power normalisation' mask)."
        )
    return list(_fourier_columns_for_window)


def add_window_columns(chunk_table, fourier_delta, chunk_header):
    """Window ingredients of one chunk in its P1D table (one row per mode)."""
    chunk_table["window_weight"] = fourier_delta.power_spectrum_weight
    chunk_table["cor_reso_raw"] = fourier_delta.resolution_correction_raw
    # Linear grid: k_1 = 2 pi / (N dlambda)
    chunk_table["n_fft"] = int(
        np.rint(2 * np.pi / (fourier_delta.wavenumber[1] * chunk_header["DELTA_LAMBDA"]))
    )


def compute_window(p1d_table, weight_method, zbin_edges, kbin_edges, snrfit_table):
    """Window matrices of all the redshift bins.

    Return
    ------
    (window, wavenumber): arrays (nbins_z, nbins_k, n) and (nbins_z, n), NaN
    padded to the largest number of columns n
    """
    nbins_z, nbins_k = len(zbin_edges) - 1, len(kbin_edges) - 1
    window_list = [
        compute_window_redshift(
            p1d_table, weight_method, zbin_edges, kbin_edges, izbin, snrfit_table
        )
        for izbin in range(nbins_z)
    ]
    number_columns = max([w.shape[1] for w, _ in window_list if w is not None], default=0)
    window_matrix = np.full((nbins_z, nbins_k, number_columns), np.nan)
    window_wavenumber = np.full((nbins_z, number_columns), np.nan)
    for izbin, (window_z, wavenumber_z) in enumerate(window_list):
        if window_z is not None:
            window_matrix[izbin, :, : window_z.shape[1]] = window_z
            window_wavenumber[izbin, : wavenumber_z.size] = wavenumber_z
    return window_matrix, window_wavenumber


def compute_window_redshift(
    p1d_table,
    weight_method,
    zbin_edges,
    kbin_edges,
    izbin,
    snrfit_table,
    batch_size=1000,
):
    """Window matrix of the mean P1D in one redshift bin (arXiv:2505.02904, Eq. 2.27).

    Row A is the mean, with the weights of the mean P1D (compute_average_pk_redshift
    without redshift weights), over the modes m of the k bin A of all chunks s, of
    M^s_mn = W^s_{m-n} R2^s_n / sum_o W^s_{m-o} R2^s_o, where W^s is the chunk
    column POWER_SPECTRUM_WEIGHT and R2^s RESOLUTION_CORRECTION_RAW. The chunks
    must share their FFT grid (zero padding). Columns n are folded on k_n >= 0:
    the mean P1D of bin A is predicted by sum_n window[A, n] P(wavenumber[n]).

    Return
    ------
    window: array (nbins_k, N // 2 + 1), NaN rows for bins without modes

    wavenumber: array (N // 2 + 1), k_n of the columns
    """
    # Imported here: averaging imports this module.
    from lyaps.fft1d.averaging import (
        inverse_variance_snr,
        mean_p1d_table_regular_slice,
    )

    nbins_k = len(kbin_edges) - 1
    forest_z = np.asarray(p1d_table["forest_z"])
    rows = np.flatnonzero(
        (forest_z > zbin_edges[izbin]) & (forest_z < zbin_edges[izbin + 1])
    )
    if rows.size == 0:
        return None, None
    n_fft = np.asarray(p1d_table["n_fft"])[rows]
    number_pixels = int(n_fft[0])
    number_modes = number_pixels // 2 + 1
    if np.any(n_fft != number_pixels) or rows.size % number_modes != 0:
        raise ValueError(
            "The window matrix needs chunks with a common FFT grid in each "
            "redshift bin (zero padding)."
        )
    number_chunks = rows.size // number_modes
    wavenumber = np.asarray(p1d_table["k"])[rows].reshape(number_chunks, number_modes)
    if not np.allclose(wavenumber, wavenumber[0], rtol=1e-8, atol=0.0):
        raise ValueError(
            "The window matrix needs chunks with a common FFT grid in each "
            "redshift bin (zero padding)."
        )
    wavenumber = wavenumber[0]

    # Modes and weights of the mean, as compute_average_pk_redshift
    k_index = np.searchsorted(kbin_edges, wavenumber, side="right") - 1
    in_bins = (k_index >= 0) & (k_index < nbins_k)
    in_bins[in_bins] &= wavenumber[in_bins] > kbin_edges[k_index[in_bins]]
    mode_weights = np.zeros((number_chunks, number_modes))
    mode_weights[:, in_bins] = 1.0
    if weight_method == "fit_snr":
        pk = np.asarray(p1d_table["Pk"])[rows].reshape(number_chunks, number_modes)
        snr = np.asarray(p1d_table["forest_snr"])[rows].reshape(
            number_chunks, number_modes
        )
        valid = ~np.isnan(pk) & ~np.isnan(snr) & in_bins[None, :]
        snr = np.clip(snr, 1.01, MEANPK_FITRANGE_SNR[1])
        index_slice = mean_p1d_table_regular_slice(izbin, nbins_k)
        coef = snrfit_table[index_slice[0] : index_slice[1], 2:4]
        k_index_modes = np.broadcast_to(np.where(in_bins, k_index, 0), snr.shape)
        mode_weights = np.where(
            valid,
            inverse_variance_snr(
                snr, coef[k_index_modes, 0], coef[k_index_modes, 1]
            ),
            0.0,
        )

    def full_spectrum(half):
        """Even spectrum on the N FFT modes from its rfft half (last axis)."""
        return np.concatenate(
            [half, half[:, 1 : (number_pixels + 1) // 2][:, ::-1]], axis=1
        )

    weight_power = np.asarray(p1d_table["window_weight"])[rows].reshape(
        number_chunks, number_modes
    )
    resolution = np.asarray(p1d_table["cor_reso_raw"])[rows].reshape(
        number_chunks, number_modes
    )
    # Chunks without weight in the mean (e.g. NaN resolution) left out: NaN x 0
    # would spread NaN over the whole window.
    used = np.any(mode_weights > 0, axis=1)
    mode_weights, weight_power, resolution = (
        mode_weights[used],
        weight_power[used],
        resolution[used],
    )
    number_chunks = mode_weights.shape[0]
    window = np.zeros((nbins_k, number_pixels))
    sum_weights = np.zeros(nbins_k)
    for start in range(0, number_chunks, batch_size):
        batch = slice(start, start + batch_size)
        fft_weight_power = np.fft.fft(full_spectrum(weight_power[batch]), axis=1)
        resolution_full = full_spectrum(resolution[batch])
        # sum_o W_{m-o} R2_o, the normalisation of each mode m
        denominator = np.real(
            np.fft.ifft(fft_weight_power * np.fft.fft(resolution_full, axis=1), axis=1)
        )[:, :number_modes]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                mode_weights[batch] > 0, mode_weights[batch] / denominator, 0.0
            )
        for ikbin in range(nbins_k):
            modes = in_bins & (k_index == ikbin)
            if not np.any(modes):
                continue
            # sum_{m in A} c_m / D_m W_{m-n} (W even: a circular convolution)
            ratio_bin = np.zeros((ratio.shape[0], number_pixels))
            ratio_bin[:, :number_modes][:, modes] = ratio[:, modes]
            convolution = np.real(
                np.fft.ifft(np.fft.fft(ratio_bin, axis=1) * fft_weight_power, axis=1)
            )
            window[ikbin] += np.sum(resolution_full * convolution, axis=0)
            sum_weights[ikbin] += np.sum(mode_weights[batch][:, modes])

    # Fold the negative modes n -> N - n onto k_n >= 0
    folded = window[:, :number_modes].copy()
    folded[:, 1 : (number_pixels + 1) // 2] += window[
        :, number_pixels - 1 : number_pixels // 2 : -1
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        folded /= sum_weights[:, None]
    folded[sum_weights == 0] = np.nan
    if weight_method == "fit_snr":
        # k bins where the mean is not computed (no SNR fit)
        folded[snrfit_table[index_slice[0] : index_slice[1], 0] == 0] = np.nan
    return folded, wavenumber


def write_window(fits_file, window_arrays):
    """Write (window, wavenumber) of compute_window in the HDUs WINDOW and WINDOW_K."""
    fits_file.write(window_arrays[0], extname="WINDOW")
    fits_file.write(window_arrays[1], extname="WINDOW_K")
