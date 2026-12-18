import logging

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq

from lyaps.constants import SPEED_LIGHT
from lyaps.deltas import Delta, _available_binnings

_available_noise_estimators = [
    "pipeline",
    "diff",
]
_available_resolution_correction = [
    "mean",
    "matrix",
]
# Options of the matrix method:
# - "mean_kernel": Fourier transform of the kernel averaged over the pixels (picca).
# - "mean_window": average over the pixels of each kernel's squared window.
_available_resolution_correction_options = [
    "mean_kernel",
    "mean_window",
]
# Random generator of the noise realisations:
# - "chunk": independent generator per chunk, seeded with (seed, LOS_ID, CHUNK_ID,
#   EXPID values of the header if any).
# - "global": numpy's global generator, seeded at each file in main (picca, debug).
_available_noise_random_generators = [
    "chunk",
    "global",
]

_arguments_delta_to_report = [
    "mean_redshift",
]

# Normalisation of the power spectrum (arXiv:2505.02904, Eq. 2.26):
# - "mask": number of measured pixels (IVAR > 0) and R^2 averaged over the mask
#   window around each mode; always used with zero padding.
# - "picca": number of pixels of the chunk and R^2(k_m) (DR1).
_available_power_normalisations = [
    "mask",
    "picca",
]

_available_grouping_methods = {
    "file",
    "redshift",
}


class FourierSpaceDelta(Delta):
    def __init__(
        self,
        wavenumber=None,
        metadata=None,
        delta=None,
        **kwargs,
    ):
        self.wavenumber = wavenumber
        self.wavenumber_weights = np.ones_like(self.wavenumber)
        super(FourierSpaceDelta, self).__init__(
            delta=delta, metadata=metadata, **kwargs
        )

    @classmethod
    def from_fitsio_data(
        cls,
        data_table,
        metadata,
    ):
        """Build one chunk of a fourier-delta file (columns as in create_hdu)."""
        fourier_delta_object = super(FourierSpaceDelta, cls).from_fitsio_data(
            data_table, metadata
        )
        if "MEANZ" in metadata:
            fourier_delta_object.mean_redshift = metadata["MEANZ"]
        return fourier_delta_object

    @classmethod
    def from_real_space_delta(
        cls,
        real_space_delta,
        chunk_id=None,
        number_noise_realization=50,
        white_noise_asumption=False,
        rebin_diff_noise=False,
        resolution_correction_method="matrix",
        pixelization_correction=False,
        resolution_correction_option="mean_kernel",
        noise_random_generator="chunk",
        random_seed=None,
        zero_padding=False,
        power_normalisation="mask",
    ):

        if noise_random_generator == "chunk":
            if random_seed is None:
                random_generator = np.random.default_rng()
            else:
                # EXPID: single exposures of one chunk share LOS_ID and CHUNK_ID.
                expids = str(real_space_delta.metadata.get("EXPID", "")).split(",")
                random_generator = np.random.default_rng(
                    [random_seed, int(real_space_delta.metadata["LOS_ID"]), chunk_id or 0]
                    + [int(expid) for expid in expids if expid]
                )
        elif noise_random_generator == "global":
            random_generator = np.random
        else:
            raise ValueError(
                f"The available noise random generators are "
                f"{_available_noise_random_generators}, {noise_random_generator} was given"
            )

        delta_arguments = real_space_delta.__dict__.copy()
        delta_arguments.pop("wavelength", None)
        delta_arguments.pop("log_wavelength", None)
        delta_arguments.pop("binning", None)
        delta_arguments.pop("pixel_step", None)
        delta_arguments.pop("number_masked_pixels", None)

        if power_normalisation not in _available_power_normalisations:
            raise ValueError(
                f"The available power normalisations are "
                f"{_available_power_normalisations}, {power_normalisation} was given"
            )
        mask_normalisation = zero_padding or power_normalisation == "mask"

        if mask_normalisation:
            # Pixel weights w (0 for masked pixels): FFT of w * delta, normalised
            # by sum(w^2), the number of measured pixels for 0/1 weights (Eq. 2.26).
            pixel_weights = getattr(real_space_delta, "weight", None)
            if pixel_weights is None:
                pixel_weights = (real_space_delta.ivar > 0).astype(float)
            number_measured_pixels = np.sum(pixel_weights**2)
            delta_array = pixel_weights * real_space_delta.delta
        else:
            pixel_weights = None
            number_measured_pixels = None
            delta_array = real_space_delta.delta

        wavenumber, fourier_delta = transform(
            delta_array,
            real_space_delta.binning,
            real_space_delta.pixel_step,
            return_wavenumber=True,
            number_measured_pixels=number_measured_pixels,
        )

        if "diff" in delta_arguments and delta_arguments["diff"] is not None:
            exposures_diff = real_space_delta.diff
        else:
            exposures_diff = None

        if rebin_diff_noise and exposures_diff is not None:
            if real_space_delta.binning == "log10":
                wavelength_coordinate = np.log10(real_space_delta.wavelength)
            else:
                wavelength_coordinate = real_space_delta.wavelength
            exposures_diff = rebin_diff_noise_function(
                wavelength_coordinate,
                exposures_diff,
                real_space_delta.pixel_step,
                random_generator=random_generator,
            )
        if pixel_weights is not None and exposures_diff is not None:
            exposures_diff = pixel_weights * exposures_diff

        fourier_delta_noise, power_spectrum_noise, fourier_delta_diff = (
            compute_noise_power_spectra(
                real_space_delta.wavelength,
                real_space_delta.ivar,
                real_space_delta.binning,
                real_space_delta.pixel_step,
                exposures_diff=exposures_diff,
                number_noise_realization=number_noise_realization,
                white_noise_asumption=white_noise_asumption,
                random_generator=random_generator,
                number_measured_pixels=number_measured_pixels,
                pixel_weights=pixel_weights,
            )
        )

        if real_space_delta.binning == "linear":
            # MEANRESO is in km/s and k in 1/Angstrom: use the resolution in
            # pixels times the pixel size (as picca).
            mean_resolution = real_space_delta.metadata.get("MEANRESO_PIX")
            if mean_resolution is not None:
                mean_resolution *= real_space_delta.pixel_step
        else:
            mean_resolution = real_space_delta.metadata.get("MEANRESO")

        resolution_correction = compute_resolution_correction(
            resolution_correction_method,
            wavenumber,
            real_space_delta.pixel_step,
            real_space_delta.binning,
            resolution_matrix=getattr(real_space_delta, "resomat", None),
            mean_resolution=mean_resolution,
            pixelization_correction=pixelization_correction,
            correction_option=resolution_correction_option,
        )
        resolution_correction_raw = None
        if mask_normalisation:
            # R^2(k_m), kept for the window matrix of the averaging.
            resolution_correction_raw = resolution_correction
            # R^2 averaged over the weight window around each mode (Eq. 2.26).
            # Equal to R^2(k_m) without masked pixels and padding.
            resolution_correction = convolve_mask_window(
                pixel_weights, resolution_correction
            )

        if "weight" in delta_arguments:
            fourier_weight = real_space_delta.weight
            _, fourier_weight = transform(
                real_space_delta.weight,
                real_space_delta.binning,
                real_space_delta.pixel_step,
                return_wavenumber=False,
            )
            power_spectrum_weigth = fourier_weight.real**2 + fourier_weight.imag**2
        else:
            fourier_weight = None
            power_spectrum_weigth = None

        additional_fields = {
            "delta_noise": fourier_delta_noise,
            "power_spectrum_noise": power_spectrum_noise,
            "delta_diff": fourier_delta_diff,
            "resolution_correction": resolution_correction,
            "resolution_correction_raw": resolution_correction_raw,
            "delta_weight": fourier_weight,
            "power_spectrum_weight": power_spectrum_weigth,
        }

        metadata = real_space_delta.metadata

        if chunk_id is not None:
            metadata["CHUNK_ID"] = chunk_id

        fourier_delta_object = cls(
            wavenumber=wavenumber,
            delta=fourier_delta,
            metadata=metadata,
            **additional_fields,
        )

        for arg in _arguments_delta_to_report:
            if arg in delta_arguments.keys():
                setattr(fourier_delta_object, arg, delta_arguments[arg])

        return fourier_delta_object

    def create_hdu(self):
        other_arrays = self.return_editable_arrays_dict()
        other_matrices = self.return_editable_matrices_dict()

        hdu = {"DELTA": self.delta}
        for arg, arr in other_arrays.items():
            hdu[arg.upper()] = arr
        for arg, mat in other_matrices.items():
            hdu[arg.upper()] = mat

        header = self.metadata
        if hasattr(self, "mean_redshift"):
            header["MEANZ"] = self.mean_redshift

        return hdu, header

    def plot_power_spectrum(
        self,
        ax=None,
        plot_weight=False,
    ):

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(self.wavenumber, self.power_spectrum)
        legend = ["Power Spectrum"]
        if plot_weight:
            if hasattr(self, "power_spectrum_weight"):
                ax.plot(self.wavenumber, self.power_spectrum_weight)
                legend.append("Weight")
        ax.legend(legend)
        ax.set_xlabel("Wavenumer")
        return ax

    @property
    def power_spectrum_raw(self):
        return self.delta.real**2 + self.delta.imag**2

    @property
    def power_spectrum_diff(self):
        if getattr(self, "delta_diff", None) is not None:
            return self.delta_diff.real**2 + self.delta_diff.imag**2
        else:
            return None

    @property
    def power_spectrum(self):
        return self.compute_power_spectrum(noise_estimator="pipeline")

    def compute_power_spectrum(self, noise_estimator="pipeline"):
        if noise_estimator == "pipeline":
            return (
                self.power_spectrum_raw - self.power_spectrum_noise
            ) / self.resolution_correction
        elif noise_estimator == "diff":
            if getattr(self, "delta_diff", None) is not None:
                return (
                    self.power_spectrum_raw - self.power_spectrum_diff
                ) / self.resolution_correction
            else:
                raise ValueError(
                    "The delta_diff is not available, cannot compute power_spectrum with diff noise estimator"
                )
        else:
            raise ValueError(
                f"Unknown noise estimator {noise_estimator}, available are {_available_noise_estimators}"
            )


def transform(
    delta_array,
    binning,
    pixel_step,
    return_wavenumber=True,
    number_measured_pixels=None,
):
    # Last axis: also transforms each row of a 2D array.
    number_pixels = np.shape(delta_array)[-1]
    # Normalisation by the pixels carrying power: all of them by default, only
    # the measured ones with zero padding (arXiv:2505.02904, Eq. 2.26).
    if number_measured_pixels is None:
        number_measured_pixels = number_pixels
    if binning == "linear":
        length_lambda = pixel_step * number_measured_pixels
    elif binning == "log10":
        length_lambda = (
            pixel_step * SPEED_LIGHT * np.log(10.0) * number_measured_pixels
        )
    else:
        raise ValueError(f"Binning must be {_available_binnings}, got {binning}")

    fourier_delta = rfft(delta_array)
    fourier_delta = fourier_delta * np.sqrt(length_lambda) / number_measured_pixels
    if return_wavenumber:
        wavenumber = (
            2
            * np.pi
            * rfftfreq(
                number_pixels,
                length_lambda / number_measured_pixels,
            )
        )
    else:
        wavenumber = None

    return wavenumber, fourier_delta


def convolve_mask_window(mask, resolution_correction):
    # sum_o W_{m-o} R^2(k_o) / sum_o W_o, W = |FFT(mask)|^2 (mask: 0/1 or pixel
    # weights), circular over the grid modes; R^2 given on the rfft modes (even in k).
    number_pixels = mask.size
    window = np.abs(np.fft.fft(mask)) ** 2
    resolution_full = np.concatenate(
        [
            resolution_correction,
            resolution_correction[1 : (number_pixels + 1) // 2][::-1],
        ]
    )
    convolution = np.real(
        np.fft.ifft(np.fft.fft(window) * np.fft.fft(resolution_full))
    )
    return convolution[: resolution_correction.size] / np.sum(window)


def compute_noise_power_spectra(
    wavelength,
    inversed_variance,
    binning,
    pixel_step,
    exposures_diff=None,
    number_noise_realization=500,
    white_noise_asumption=False,
    random_generator=None,
    number_measured_pixels=None,
    pixel_weights=None,
):
    if random_generator is None:
        random_generator = np.random.default_rng()
    num_pixels = len(wavelength)

    mask = inversed_variance > 0
    pipeline_error = 1.0 / np.sqrt(inversed_variance[mask])

    # All realisations at once, one per row: same draws, in the same order,
    # as one normal() call per realisation.
    delta_noise = np.zeros((number_noise_realization, num_pixels))
    delta_noise[:, mask] = random_generator.normal(
        0.0, np.broadcast_to(pipeline_error, (number_noise_realization, mask.sum()))
    )
    if pixel_weights is not None:
        delta_noise *= pixel_weights
    _, fourier_delta_noise = transform(
        delta_noise,
        binning,
        pixel_step,
        return_wavenumber=False,
        number_measured_pixels=number_measured_pixels,
    )
    # Sum over axis 0 adds the rows in order, as the former running sum.
    average_power_spectrum_noise = np.sum(
        fourier_delta_noise.real**2 + fourier_delta_noise.imag**2, axis=0
    )
    # Fourier transform of the last noise realisation (as in picca).
    fourier_delta_noise = fourier_delta_noise[-1].copy()

    average_power_spectrum_noise /= float(number_noise_realization)
    if white_noise_asumption:
        white_noise_value = np.mean(average_power_spectrum_noise)
        average_power_spectrum_noise = np.full_like(
            average_power_spectrum_noise, white_noise_value
        )
    if exposures_diff is not None:
        _, fourier_delta_diff = transform(
            exposures_diff,
            binning,
            pixel_step,
            return_wavenumber=False,
            number_measured_pixels=number_measured_pixels,
        )
    else:
        fourier_delta_diff = None

    return fourier_delta_noise, average_power_spectrum_noise, fourier_delta_diff


def rebin_diff_noise_function(
    wavelength,
    exposures_diff,
    pixel_step,
    random_generator=None,
):
    if random_generator is None:
        random_generator = np.random.default_rng()
    rebin = 3
    if exposures_diff.size < rebin:
        logging.getLogger("log").warning("Warning: exposures_diff.size too small for rebin")
        return exposures_diff
    rebin_delta_lambda_or_log_lambda = rebin * pixel_step

    bins = np.floor(
        (wavelength - wavelength.min()) / rebin_delta_lambda_or_log_lambda + 0.5
    ).astype(int)

    rebin_exposure_diff = np.bincount(bins.astype(int), weights=exposures_diff)
    rebin_counts = np.bincount(bins.astype(int))
    w = rebin_counts > 0
    if len(rebin_counts) == 0:
        logging.getLogger("log").error(
            "Error: exposures_diff size = 0 %s", exposures_diff
        )
    rebin_exposure_diff = rebin_exposure_diff[w] / np.sqrt(rebin_counts[w])

    rebin_exposure_diff_out = np.zeros(exposures_diff.size)
    for index in range(len(exposures_diff) // len(rebin_exposure_diff) + 1):
        length_max = min(len(exposures_diff), (index + 1) * len(rebin_exposure_diff))
        rebin_exposure_diff_out[index * len(rebin_exposure_diff) : length_max] = (
            rebin_exposure_diff[: (length_max - index * len(rebin_exposure_diff))]
        )
        random_generator.shuffle(rebin_exposure_diff)

    return rebin_exposure_diff_out


def compute_resolution_correction_mean(
    wavenumber,
    pixel_step,
    mean_resolution,
):
    # As picca's Gaussian method: the pixel window is always applied
    # ('pixelization correction' only acts on the matrix method).
    num_bins_fourier = len(wavenumber)
    resolution_correction = np.ones(num_bins_fourier)
    resolution_correction *= np.exp(-((wavenumber * mean_resolution) ** 2))

    pixelization_factor = np.sinc(wavenumber * pixel_step / (2 * np.pi)) ** 2
    resolution_correction *= pixelization_factor
    return resolution_correction


def compute_resolution_correction_matrix(
    wavenumber,
    resolution_matrix,
    pixel_step,
    binning,
    pixelization_correction=False,
    correction_option="mean_kernel",
):

    resolution_matrix = np.atleast_2d(resolution_matrix)
    number_pixels = resolution_matrix.shape[0]
    # Filled pixels have no resolution (rows of zeros).
    measured = np.any(resolution_matrix != 0, axis=1)
    if not np.any(measured):
        # No resolution information: flag the chunk with NaN.
        return np.full(len(wavenumber), np.nan)

    if correction_option == "mean_kernel":
        # One kernel, averaged over the pixels.
        kernels = np.mean(resolution_matrix[measured], axis=0, keepdims=True)
    elif correction_option == "mean_window":
        # One kernel per pixel, their squared windows averaged below.
        kernels = resolution_matrix[measured]
    else:
        raise ValueError(
            f"The available resolution correction options are "
            f"{_available_resolution_correction_options}, {correction_option} was given"
        )

    # Kernels zero-padded to the chunk length, one per row.
    r = np.zeros((kernels.shape[0], number_pixels))
    r[:, : kernels.shape[1]] = kernels
    _, fourier_kernel = transform(
        r,
        binning,
        pixel_step,
        return_wavenumber=False,
    )
    w2 = fourier_kernel.real**2 + fourier_kernel.imag**2
    w2 /= w2[:, :1]

    w_res2 = np.mean(w2, axis=0)

    resolution_correction = w_res2
    if pixelization_correction:
        if binning == "log10":
            pixel_size = pixel_step * SPEED_LIGHT * np.log(10.0)
        else:
            pixel_size = pixel_step
        pixelization_factor = np.sinc(wavenumber * pixel_size / (2 * np.pi)) ** 2
        resolution_correction /= pixelization_factor

    return resolution_correction


# CR - Save the complex averaging ? Maybe not
# CR - should we average first instead of ffting and then average ? Maybe not


def compute_resolution_correction(
    correction_method,
    wavenumber,
    pixel_step,
    binning,
    resolution_matrix=None,
    mean_resolution=None,
    pixelization_correction=False,
    correction_option="mean_kernel",
):
    if correction_method == "mean":
        if mean_resolution is None:
            raise ValueError(
                "The method mean for resolution correction needs mean_resolution"
            )
        else:
            if binning == "log10":
                pixel_size = pixel_step * SPEED_LIGHT * np.log(10.0)
            else:
                pixel_size = pixel_step
            resolution_correction = compute_resolution_correction_mean(
                wavenumber,
                pixel_size,
                mean_resolution,
            )
    elif correction_method == "matrix":
        if resolution_matrix is None:
            raise ValueError(
                "The method matrix for resolution correction needs resolution_matrix"
            )
        resolution_correction = compute_resolution_correction_matrix(
            wavenumber,
            resolution_matrix,
            pixel_step,
            binning,
            pixelization_correction=pixelization_correction,
            correction_option=correction_option,
        )
    else:
        raise ValueError(
            f"The available resolution correction methods are {_available_resolution_correction}",
            f"{correction_method} was given",
        )
    return resolution_correction


def fourier_transform_one_delta_object(
    delta_object,
    fourrier_config_dict,
    chunk_id=None,
    zero_padding=False,
):

    number_noise_realization = fourrier_config_dict["number noise realization"]
    white_noise_asumption = fourrier_config_dict["white noise assumption"]
    rebin_diff_noise = fourrier_config_dict["rebin diff noise"]
    resolution_correction_method = fourrier_config_dict["resolution correction method"]
    pixelization_correction = fourrier_config_dict["pixelization correction"]
    resolution_correction_option = fourrier_config_dict["resolution correction option"]
    noise_random_generator = fourrier_config_dict["noise random generator"]
    random_seed = fourrier_config_dict["random seed"]
    power_normalisation = fourrier_config_dict["power normalisation"]

    return FourierSpaceDelta.from_real_space_delta(
        delta_object,
        chunk_id=chunk_id,
        number_noise_realization=number_noise_realization,
        white_noise_asumption=white_noise_asumption,
        rebin_diff_noise=rebin_diff_noise,
        resolution_correction_method=resolution_correction_method,
        pixelization_correction=pixelization_correction,
        resolution_correction_option=resolution_correction_option,
        noise_random_generator=noise_random_generator,
        random_seed=random_seed,
        zero_padding=zero_padding,
        power_normalisation=power_normalisation,
    )


def group_fourier_chunks(
    chunk_list,
    grouping_method,
):
    chunk_list = np.array(chunk_list)
    list_to_group = []
    for _, chunk in enumerate(chunk_list):
        if grouping_method == "file":
            list_to_group.append(chunk.metadata["FILENAME"])

        elif grouping_method == "redshift":
            list_to_group.append(chunk.mean_redshift.round(decimals=8))
        else:
            raise ValueError(
                "grouping method not available"
                f"Please choose between: {_available_grouping_methods}"
            )
    list_to_group = np.array(list_to_group)
    unique_list = np.sort(np.unique(list_to_group))

    grouped_list = []
    for i, unique_arg in enumerate(unique_list):
        if grouping_method == "file":
            arg_out = unique_arg.split(".fits")[0].split("-")[-1]
        elif grouping_method == "redshift":
            arg_out = str(i)
        mask = list_to_group == unique_arg
        grouped_list.append((arg_out, chunk_list[mask]))

    return grouped_list


# CR - group per redshift and per healpix at the same time.
