"""This module define several functions and variables used throughout the
pk1d package"""

import logging

import numpy as np
from scipy.optimize import nnls

from lyaps.constants import ABSORBER_IGM

DEFAULT_K_MIN_VEL = 0.000813
DEFAULT_K_BIN_VEL = 0.0005
# Default k_min in AA: assumed average redshift of 3.4,
#  and a forest defined between 1050 and 1200 Angstrom:
DEFAULT_K_MIN_LIN = 2 * np.pi / ((1200 - 1050) * (1 + 3.4))
# Default k bin is tuned to be close to k_min*DEFAULT_K_BINNING_FACTOR:
DEFAULT_K_BINNING_FACTOR = 4

# Fit dispersion vs SNR,
# used in mean Pk computation when weight_method=='fit_snr':
MEANPK_FITRANGE_SNR = [1, 10]

# Wavelength grid to estimate skyline masks:
# default values from eg. desispec/scripts/proc.py
DEFAULT_MINWAVE_SKYMASK = 3600.0
DEFAULT_MAXWAVE_SKYMASK = 9824.0
DEFAULT_DWAVE_SKYMASK = 0.8

# SNR cut of eBOSS DR14 ('snr cut scheme' eboss), one value per redshift
EBOSS_SNR_CUT = np.array(
    [
        4.1,
        3.9,
        3.6,
        3.2,
        2.9,
        2.6,
        2.2,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
    ]
)
EBOSS_SNR_CUT_REDSHIFTS = np.arange(2.2, 6.4, 0.2)

_available_snr_cut_schemes = ["eboss", "fixed"]


def fitfunc_variance_pk1d(snr, amp, zero_point):
    """Compute variance

    Arguments
    ---------
    snr (float):
    The signal-to-noise ratio of the signal. Must be greater than 1.

    amp (float):
    The amplitude of the signal.

    zero_point (float):
    The zero point offset of the signal.

    Return
    ------
    float: The variance of the signal.
    """
    return (amp / (snr - 1) ** 2) + zero_point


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


def skyline_mask_matrices_desi(
    z_parts,
    skyline_mask_file,
    minwave=DEFAULT_MINWAVE_SKYMASK,
    maxwave=DEFAULT_MAXWAVE_SKYMASK,
    dwave=DEFAULT_DWAVE_SKYMASK,
):
    """Compute matrices to correct for the masking effect on FFTs,
    when chunks are defined with the `--parts-in-redshift` option.
    Only implemented for DESI data, ie delta lambda = 0.8 and no rebinning in the deltas.

    Arguments
    ---------
    z_parts: list
    Edges of redshift chunks

    skyline_mask_file: str
    Name of file containing the list of skyline masks

    minwave, maxwave, dwave: float
    Parameter defining the wavelength grid used for the skymask. Should be consistent with
    arguments lambda min, lambda max, delta lambda used to compute deltas.

    Return
    ------
    A list with N items [meanz, matrix] where N = len(z_parts)-1 is the number of redshift chunks.
    Each matrix is the inverse of, symbolically, M_ij ~ |M_{i-j}|^2 where M_k is the
    Fourier transform of the mask function associated to skylines. Within the current
    implementation, the matrix sizes are dictated by the DESI wavelength binning.
    """
    skyline_list = np.genfromtxt(
        skyline_mask_file, names=("type", "wave_min", "wave_max", "frame")
    )
    ref_wavegrid = np.arange(minwave, maxwave, dwave)
    num_parts = len(z_parts) - 1
    out = []

    for iz in range(num_parts):
        lmin = ABSORBER_IGM["LYA"] * (1 + z_parts[iz])
        lmax = ABSORBER_IGM["LYA"] * (1 + z_parts[iz + 1])
        # - the following selection is identical to fourier.split_forest_in_z_parts:
        wave = ref_wavegrid[(ref_wavegrid >= lmin) & (ref_wavegrid < lmax)]
        npts = len(wave)
        skymask = np.ones(npts)
        selection = (
            (skyline_list["wave_min"] <= lmax) & (skyline_list["wave_min"] >= lmin)
        ) | ((skyline_list["wave_max"] <= lmax) & (skyline_list["wave_max"] >= lmin))
        for skyline in skyline_list[selection]:
            skymask[(wave >= skyline["wave_min"]) & (wave <= skyline["wave_max"])] = 0
        skymask_tilde = np.fft.fft(skymask) / npts
        mask_matrix = np.zeros((npts, npts))
        for j in range(npts):
            for l in range(npts):
                index_mask = j - l if j >= l else j - l + npts
                mask_matrix[j, l] = (
                    skymask_tilde[index_mask].real ** 2
                    + skymask_tilde[index_mask].imag ** 2
                )
        try:
            inv_matrix = np.linalg.inv(mask_matrix)
        except np.linalg.LinAlgError:
            logging.getLogger("log").warning(
                """Warning: cannot invert sky mask matrix """
                f"""for z bin {z_parts[iz]} - {z_parts[iz+1]}"""
            )
            logging.getLogger("log").warning("No correction will be applied for this bin")
            inv_matrix = np.eye(npts)
        meanz = (z_parts[iz] + z_parts[iz + 1]) / 2
        out.append([meanz, inv_matrix])

    return out
