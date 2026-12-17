import copy
import functools

import matplotlib.pyplot as plt
import numpy as np

from lyaps.constants import ABSORBER_IGM, DESI_OBSERVED_WAVELENGTH_GRID

_available_binnings = ["linear", "log10"]
_available_wavelength_grid_zero_padding = ["desi"]
_available_weight_definition = [
    "file",
    "ivar",
    "flat",
    "mask",
]


class Delta:
    def __init__(
        self,
        delta=None,
        metadata=None,
        **kwargs,
    ):
        self.delta = delta
        self.metadata = metadata
        for key, value in kwargs.items():
            setattr(self, key, value)

    @classmethod
    def from_fitsio_data(
        cls,
        data_table,
        metadata,
    ):
        array_to_load = {}
        delta = None
        for _, data in enumerate(data_table.dtype.names):
            if data.lower() in ["delta", "delta_blind"]:
                delta = data_table[data]
            elif data.lower() == "lambda":
                array_to_load["wavelength"] = data_table[data]
            elif data.lower() in ["loglam", "log_lambda"]:
                array_to_load["wavelength"] = 10 ** data_table[data]
            else:
                array_to_load[data.lower()] = data_table[data]

        return cls(
            delta=delta,
            metadata=metadata,
            **array_to_load,
        )

    @classmethod
    def from_fitsio(
        cls,
        data_unit,
        columns=None,
    ):
        """Read one HDU; columns=None reads all the columns."""
        data_table = data_unit.read(columns=columns)
        metadata = data_unit.read_header()
        metadata["FILENAME"] = data_unit.get_filename().split("/")[-1]
        return cls.from_fitsio_data(data_table, metadata)

    def return_editable_arrays_dict(
        self,
        keys_removed=(),
    ):
        editable_arrays = {}
        for key, array in self.__dict__.items():
            if key not in keys_removed and key not in ["delta"]:
                if isinstance(array, np.ndarray) and array.size == self.delta.size:
                    editable_arrays[key] = array
        return editable_arrays

    def return_editable_matrices_dict(
        self,
        keys_removed=(),
    ):
        editable_matrices = {}
        for key, array in self.__dict__.items():
            if key not in keys_removed:
                if (
                    isinstance(array, np.ndarray)
                    and array.ndim >= 2
                    and array.shape[0] == self.delta.size
                ):
                    editable_matrices[key] = array
        return editable_matrices

    def replace_arrays(
        self,
        new_arrays,
    ):
        for key, array in new_arrays.items():
            setattr(self, key, array)

    def replace_matrices(
        self,
        new_matrices,
    ):
        for key, matrix in new_matrices.items():
            setattr(self, key, matrix)


class RealSpaceDelta(Delta):
    def __init__(
        self,
        delta=None,
        metadata=None,
        wavelength=None,
        **kwargs,
    ):
        self.wavelength = wavelength
        self.number_masked_pixels = None
        super(RealSpaceDelta, self).__init__(delta=delta, metadata=metadata, **kwargs)
        self.set_binning()

    @classmethod
    def from_delta_zero_padding(
        cls,
        delta,
        wavelength_grid,
        factor_padding,
    ):

        other_arrays = delta.return_editable_arrays_dict(
            keys_removed=["wavelength", "log_wavelength"],
        )
        other_matrices = delta.return_editable_matrices_dict()
        padded_wavelength, padded_delta, padded_other_arrays, padded_other_matrices = (
            zero_padding(
                delta.delta,
                delta.wavelength,
                wavelength_grid,
                factor_padding,
                delta.pixel_step,
                other_arrays=other_arrays,
                other_matrices=other_matrices,
            )
        )
        if padded_delta is None:
            return None

        padded_delta = cls(
            delta=padded_delta,
            metadata=copy.deepcopy(delta.metadata),
            wavelength=padded_wavelength,
        )
        padded_delta.replace_arrays(padded_other_arrays)
        padded_delta.replace_matrices(padded_other_matrices)

        return padded_delta

    def set_binning(self):
        if hasattr(self, "wavelength"):
            self.binning, self.pixel_step = get_wavelenght_binning(self.wavelength)
        elif hasattr(self, "log_wavelength"):
            self.binning, self.pixel_step = get_wavelenght_binning(
                self.log_wavelength, log_wavelength_tolerance=1e-6
            )
        else:
            raise ValueError("No wavelength or log_wavelength attribute found")

    def set_weight(
        self,
        wavelength_weight_definition="flat",
    ):

        if wavelength_weight_definition == "file":
            if not (hasattr(self, "weight")):
                raise ValueError(
                    "Weight is not set in the file. "
                    f"Please choose another option for wavelength weight definition in {_available_weight_definition}."
                )
        elif wavelength_weight_definition == "ivar":
            if hasattr(self, "ivar"):
                self.weight = self.ivar.copy()
            else:
                raise ValueError(
                    "Ivar is not set in the file. "
                    f"Please choose an another for wavelength weight definition in {_available_weight_definition}."
                )
        elif wavelength_weight_definition == "flat":
            self.weight = np.ones_like(self.delta)
        elif wavelength_weight_definition == "mask":
            # Flat over the measured pixels: zero weight where IVAR = 0.
            self.weight = np.where(self.ivar > 0, 1.0, 0.0)

        if not (hasattr(self, "weight")):
            raise ValueError(
                "Weight is not set. "
                f"Please choose an option for wavelength weight definition in {_available_weight_definition}."
            )

    def set_mean_redshift(
        self,
        absorber_igm="LYA",
    ):
        lambda_abs_igm = ABSORBER_IGM[absorber_igm]
        if self.binning == "linear":
            self.mean_redshift = np.mean(self.wavelength) / lambda_abs_igm - 1.0
        elif self.binning == "log10":
            self.mean_redshift = np.mean(self.wavelength) / lambda_abs_igm - 1.0
        else:
            raise ValueError(
                f"Binning must be {_available_binnings}, got {self.binning}"
            )

    def cut_wavelength(
        self,
        wavelength_min=None,
        wavelength_max=None,
    ):
        if (wavelength_min is None) and (wavelength_max is None):
            return
        else:
            other_arrays = self.return_editable_arrays_dict(
                keys_removed=["wavelength", "log_wavelength"],
            )
            other_matrices = self.return_editable_matrices_dict()

            mask = np.full(self.wavelength.shape, True, dtype=bool)

            if wavelength_min is not None:
                mask &= self.wavelength >= wavelength_min
            if wavelength_max is not None:
                mask &= self.wavelength <= wavelength_max

            self.wavelength = self.wavelength[mask]
            self.delta = self.delta[mask]
            for key, array in other_arrays.items():
                setattr(self, key, array[mask])
            for key, matrix in other_matrices.items():
                setattr(self, key, matrix[mask, :])

    def fill_masked_pixels(
        self,
    ):
        if self.number_masked_pixels is None:
            (
                self.wavelength,
                self.delta,
                other_arrays_filled,
                other_matrices_filled,
                self.number_masked_pixels,
            ) = fill_masked_pixels(
                self.wavelength,
                self.delta,
                self.pixel_step,
                other_arrays=self.return_editable_arrays_dict(
                    keys_removed=["wavelength", "log_wavelength"],
                ),
                other_matrices=self.return_editable_matrices_dict(),
                binning=self.binning,
            )
            self.replace_arrays(other_arrays_filled)
            self.replace_matrices(other_matrices_filled)

    def plot_delta(
        self,
        ax=None,
    ):

        if ax is None:
            _, ax = plt.subplots()
        ax.plot(self.wavelength, self.delta)
        legend = ["Delta"]
        if hasattr(self, "ivar"):
            mask = self.ivar > 0
            standard_deviation = np.zeros_like(self.ivar)
            standard_deviation[mask] = np.sqrt(1 / self.ivar[mask])
            standard_deviation[~mask] = np.nan
            ax.plot(self.wavelength, standard_deviation)
            legend.append("Noise")
        if hasattr(self, "weight"):
            ax.plot(self.wavelength, self.weight)
            legend.append("Weight")
        ax.legend(legend)
        ax.set_xlabel("Wavelength")

        return ax

    @property
    def number_unmasked_pixels(self):
        # Filled delta: pixels present in the data (as picca), even with ivar = 0.
        if self.number_masked_pixels is not None:
            return self.delta.size - self.number_masked_pixels
        mask = np.isfinite(self.delta) & (self.delta != 0.0)
        return np.sum(mask)

    @property
    def mean_snr(self):
        if "MEANSNR" in self.metadata:
            return self.metadata["MEANSNR"]
        else:
            return None

    @property
    def mean_resolution(self):
        if "MEANRESO" in self.metadata:
            return self.metadata["MEANRESO"]
        else:
            return None


def get_wavelenght_binning(
    wavelength,
    wavelength_tolerance=1e-6,
    log_wavelength_tolerance=1e-6,
):
    diff_lambda = np.diff(wavelength)
    diff_log_lambda = np.diff(np.log10(wavelength))
    q5_lambda, q25_lambda = np.percentile(diff_lambda, [5, 25])
    q5_log_lambda, q25_log_lambda = np.percentile(diff_log_lambda, [5, 25])
    if (q25_lambda - q5_lambda) < wavelength_tolerance:
        binning = "linear"
        pixel_step = np.min(diff_lambda)
    elif (q25_log_lambda - q5_log_lambda) < log_wavelength_tolerance:
        binning = "log10"
        pixel_step = np.min(diff_log_lambda)
    else:
        raise ValueError(
            "Could not figure out if linear or log10 wavelength binning was used"
        )

    return binning, pixel_step


def fill_masked_pixels(
    wavelength,
    delta_array,
    pixel_step,
    other_arrays=None,
    other_matrices=None,
    binning="linear",
):
    # The pixel step is in Angstrom (linear) or in log10(Angstrom) (log10).
    if binning == "log10":
        wavelength = np.log10(wavelength)
    wavelength_index = wavelength.copy()
    wavelength_index -= wavelength[0]
    wavelength_index /= pixel_step
    wavelength_index += 0.5
    wavelength_index = np.array(wavelength_index, dtype=int)
    index_all = range(wavelength_index[-1] + 1)
    index_ok = np.isin(index_all, wavelength_index)

    delta_array_filled = np.zeros(len(index_all))
    delta_array_filled[index_ok] = delta_array

    wavelength_filled = np.array(index_all, dtype=float)
    wavelength_filled *= pixel_step
    wavelength_filled += wavelength[0]
    if binning == "log10":
        wavelength_filled = 10**wavelength_filled

    other_arrays_filled = {}
    if other_arrays is not None:
        for key, other_array in other_arrays.items():
            other_array_filled = np.zeros(len(index_all))
            other_array_filled[index_ok] = other_array
            other_arrays_filled[key] = other_array_filled

    other_matrices_filled = {}
    if other_matrices is not None:
        for key, other_matrix in other_matrices.items():
            other_matrix_filled = np.zeros((len(index_all), other_matrix.shape[1]))
            other_matrix_filled[index_ok, :] = other_matrix
            other_matrices_filled[key] = other_matrix_filled

    num_masked_pixels = len(index_all) - len(wavelength_index)

    return (
        wavelength_filled,
        delta_array_filled,
        other_arrays_filled,
        other_matrices_filled,
        num_masked_pixels,
    )


def zero_padding(
    delta_array,
    wavelength,
    wavelength_grid,
    factor_padding,
    pixel_step,
    other_arrays=None,
    other_matrices=None,
    tolerance_missalignement=10**-4,
):
    if factor_padding < 2:
        raise ValueError("Factor padding must be at least 2")

    mask_in = wavelength > wavelength_grid[0] - pixel_step / 2
    mask_in &= wavelength < wavelength_grid[-1] + pixel_step / 2

    if np.sum(mask_in) == 0:
        return None, None, None, None

    # Place each pixel on the grid by its wavelength, so that masked pixels
    # (absent from the arrays) become zeros, whether or not they were filled.
    grid_index = np.rint((wavelength[mask_in] - wavelength_grid[0]) / pixel_step)
    grid_index = np.clip(grid_index.astype(int), 0, len(wavelength_grid) - 1)

    if np.any(
        np.abs(wavelength_grid[grid_index] - wavelength[mask_in])
        > tolerance_missalignement
    ):
        raise ValueError(
            "Wavelength grid does not match the wavelength array within the tolerance."
        )

    size_padding = int((factor_padding - 1) * len(wavelength_grid) / 2)

    padded_wavelength = np.concatenate(
        [
            wavelength_grid[0] + pixel_step * np.arange(-size_padding, 0),
            wavelength_grid,
            wavelength_grid[-1] + pixel_step * np.arange(1, size_padding + 1),
        ]
    )

    padded_array = np.zeros(size_padding)

    delta_grid = np.zeros(len(wavelength_grid))
    delta_grid[grid_index] = delta_array[mask_in]
    padded_delta = np.concatenate(
        [
            padded_array,
            delta_grid,
            padded_array,
        ]
    )
    padded_other_arrays = {}
    if other_arrays is not None:
        for key, other_array in other_arrays.items():

            other_array_grid = np.zeros(len(wavelength_grid))
            other_array_grid[grid_index] = other_array[mask_in]
            padded_other_arrays[key] = np.concatenate(
                [
                    padded_array,
                    other_array_grid,
                    padded_array,
                ]
            )

    padded_other_matrices = {}
    if other_matrices is not None:
        for key, other_matrix in other_matrices.items():
            padded_matrix = np.transpose(
                np.tile(padded_array, (other_matrix.shape[1], 1))
            )

            other_matrix_grid = np.zeros((len(wavelength_grid), other_matrix.shape[1]))
            other_matrix_grid[grid_index, :] = other_matrix[mask_in, :]
            padded_other_matrices[key] = np.concatenate(
                (
                    padded_matrix,
                    other_matrix_grid,
                    padded_matrix,
                ),
                axis=0,
            )

    return padded_wavelength, padded_delta, padded_other_arrays, padded_other_matrices


def create_deltas_from_zero_padding(
    delta_object,
    wavelength_grid_name,
    redshift_grid,
    factor_padding=2.0,
    absorber_igm="LYA",
):
    if delta_object.binning != "linear":
        raise ValueError(
            "Zero padding is only implemented for linear wavelength binning."
        )
    if factor_padding is None:
        raise ValueError(
            "'factor padding' must be provided when zeropad_forest_flag is True."
        )
    if wavelength_grid_name is None:
        raise ValueError(
            "'telescop wavelength grid' name must be provided when zeropad_forest_flag is True."
        )

    total_wavelength_grid = load_total_wavelength_grid(wavelength_grid_name)
    wavelength_grid_min = ABSORBER_IGM[absorber_igm] * (1 + redshift_grid[:-1])
    wavelength_grid_max = ABSORBER_IGM[absorber_igm] * (1 + redshift_grid[1:])

    delta_padded_list = []
    for wavelength_chunk_min, wavelength_chunk_max in zip(
        wavelength_grid_min, wavelength_grid_max
    ):

        if (
            delta_object.wavelength[-1] < wavelength_chunk_min
            or delta_object.wavelength[0] > wavelength_chunk_max
        ):
            continue

        mask = (total_wavelength_grid >= wavelength_chunk_min) & (
            total_wavelength_grid < wavelength_chunk_max
        )
        if np.sum(mask) == 0:
            continue
        wavelength_grid = total_wavelength_grid[mask]
        delta_padded = RealSpaceDelta.from_delta_zero_padding(
            delta_object,
            wavelength_grid,
            factor_padding,
        )
        if delta_padded is not None:
            delta_padded_list.append(delta_padded)

    return delta_padded_list


def load_total_wavelength_grid(wavelength_grid_name):
    if wavelength_grid_name.lower() == "desi":
        total_wavelength_grid = DESI_OBSERVED_WAVELENGTH_GRID
    else:
        raise ValueError(
            f"Unknown telescope name '{wavelength_grid_name}'. "
            f"Currently only {_available_wavelength_grid_zero_padding} is supported."
        )
    return total_wavelength_grid


def split_forest(
    delta_array,
    wavelength,
    number_parts,
    pixel_step,
    other_arrays=None,
    other_matrices=None,
):

    num_bins = len(wavelength) // number_parts

    delta_array_chunks = []
    wavelength_chunks = []
    other_arrays_chunks = []
    other_matrices_chunks = []

    for index in range(number_parts):
        if index == 0:
            wavelength_limit_min = wavelength[0] - 0.5 * pixel_step
        else:
            wavelength_limit_min = wavelength[num_bins * index]
        if index == number_parts - 1:
            wavelength_limit_max = wavelength[len(wavelength) - 1] + 0.5 * pixel_step
        else:
            wavelength_limit_max = wavelength[num_bins * (index + 1)]

        mask = (wavelength >= wavelength_limit_min) & (wavelength < wavelength_limit_max)

        wavelength_chunks.append(wavelength[mask])
        delta_array_chunks.append(delta_array[mask])
        if other_arrays is not None:
            other_arrays_chunk_dict = {}
            for key, other_array in other_arrays.items():
                other_arrays_chunk_dict[key] = other_array[mask]
            other_arrays_chunks.append(other_arrays_chunk_dict)

        if other_matrices is not None:
            other_matrices_chunk_dict = {}
            for key, other_matrix in other_matrices.items():
                other_matrices_chunk_dict[key] = other_matrix[mask, :]
            other_matrices_chunks.append(other_matrices_chunk_dict)

    return (
        wavelength_chunks,
        delta_array_chunks,
        other_arrays_chunks,
        other_matrices_chunks,
    )


def split_forest_in_redshift_parts(
    delta_array,
    wavelength,
    redshift_grid,
    other_arrays=None,
    other_matrices=None,
    absorber_igm="LYA",
):

    wavelength_grid_min = ABSORBER_IGM[absorber_igm] * (1 + redshift_grid[:-1])
    wavelength_grid_max = ABSORBER_IGM[absorber_igm] * (1 + redshift_grid[1:])

    number_parts = 0
    delta_array_chunks = []
    wavelength_chunks = []
    other_arrays_chunks = []
    other_matrices_chunks = []

    for wavelength_chunk_min, wavelength_chunk_max in zip(
        wavelength_grid_min, wavelength_grid_max
    ):
        mask = (wavelength >= wavelength_chunk_min) & (
            wavelength < wavelength_chunk_max
        )
        if (
            np.sum(wavelength <= wavelength_chunk_min) == 0
            or np.sum(wavelength >= wavelength_chunk_max) == 0
        ):
            continue
        number_parts += 1
        wavelength_chunks.append(wavelength[mask])
        delta_array_chunks.append(delta_array[mask])
        if other_arrays is not None:
            other_arrays_chunk_dict = {}
            for key, other_array in other_arrays.items():
                other_arrays_chunk_dict[key] = other_array[mask]
            other_arrays_chunks.append(other_arrays_chunk_dict)

        if other_matrices is not None:
            other_matrices_chunk_dict = {}
            for key, other_matrix in other_matrices.items():
                other_matrices_chunk_dict[key] = other_matrix[mask, :]
            other_matrices_chunks.append(other_matrices_chunk_dict)

    return (
        wavelength_chunks,
        delta_array_chunks,
        other_arrays_chunks,
        other_matrices_chunks,
        number_parts,
    )


def create_deltas_from_split(
    delta_object,
    split_forest_redshift=False,
    number_parts=None,
    redshift_grid=None,
    absorber_igm="LYA",
):
    if not split_forest_redshift and number_parts is None:
        raise ValueError(
            "If 'split in redshift' is False, 'number parts' must be provided."
        )
    if split_forest_redshift and redshift_grid is None:
        raise ValueError(
            "redshift_grid must be provided when 'split in redshift' is True."
        )
    if split_forest_redshift:

        (
            wavelength_chunks,
            delta_array_chunks,
            other_arrays_chunks,
            other_matrices_chunks,
            number_parts,
        ) = split_forest_in_redshift_parts(
            delta_object.delta,
            delta_object.wavelength,
            redshift_grid,
            other_arrays=delta_object.return_editable_arrays_dict(
                keys_removed=["wavelength", "log_wavelength"],
            ),
            other_matrices=delta_object.return_editable_matrices_dict(),
            absorber_igm=absorber_igm,
        )
    else:
        (
            wavelength_chunks,
            delta_array_chunks,
            other_arrays_chunks,
            other_matrices_chunks,
        ) = split_forest(
            delta_object.delta,
            delta_object.wavelength,
            number_parts,
            delta_object.pixel_step,
            other_arrays=delta_object.return_editable_arrays_dict(
                keys_removed=["wavelength", "log_wavelength"],
            ),
            other_matrices=delta_object.return_editable_matrices_dict(),
        )

    splitted_delta_array = []
    for index in range(number_parts):
        # A chunk needs at least two pixels to define its binning.
        if wavelength_chunks[index].size < 2:
            continue

        splitted_delta = RealSpaceDelta(
            delta=delta_array_chunks[index],
            metadata=copy.deepcopy(delta_object.metadata),
            wavelength=wavelength_chunks[index],
        )
        splitted_delta.replace_arrays(other_arrays_chunks[index])
        splitted_delta.replace_matrices(other_matrices_chunks[index])
        splitted_delta_array.append(splitted_delta)

    return splitted_delta_array


def apply_common_exposure_mask(delta_objects, delta_config_dict, fourier_config_dict):
    """Common mask of the single exposures of each forest.

    Only with the power normalised by the pixel weights (zero padding or
    'power normalisation' mask); nothing is done with the picca normalisation.
    A pixel is kept only if all the deltas with the same LOS_ID (the exposures
    of one forest) measure it, i.e. have it with IVAR > 0. Elsewhere IVAR and
    the file weight (if read) are set to 0, so that the ivar, mask and file
    weights of the exposures share their zeros. The cross-exposure power then
    comes from the same pixels as its normalisation, and the exposures share
    the window matrix. Forests with one delta (coadds) are unchanged.
    """
    if not (
        delta_config_dict["zero padding"]
        or fourier_config_dict["power normalisation"] == "mask"
    ):
        return

    exposures_per_forest = {}
    for delta_object in delta_objects:
        exposures_per_forest.setdefault(
            int(delta_object.metadata["LOS_ID"]), []
        ).append(delta_object)

    for exposures in exposures_per_forest.values():
        if len(exposures) < 2:
            continue
        # Pixel index on the common wavelength grid
        binning, pixel_step = exposures[0].binning, exposures[0].pixel_step
        if binning == "linear":
            pixel_index = [np.rint(e.wavelength / pixel_step) for e in exposures]
        else:
            pixel_index = [
                np.rint(np.log10(e.wavelength) / pixel_step) for e in exposures
            ]
        measured_in_all = functools.reduce(
            np.intersect1d,
            [index[e.ivar > 0] for index, e in zip(pixel_index, exposures)],
        )
        for index, exposure in zip(pixel_index, exposures):
            masked = ~np.isin(index, measured_in_all)
            exposure.ivar = np.where(masked, 0.0, exposure.ivar)
            if getattr(exposure, "weight", None) is not None:
                exposure.weight = np.where(masked, 0.0, exposure.weight)


def treat_one_delta_object(
    delta_object,
    delta_config_dict,
    general_config_dict,
):

    absorber_igm = general_config_dict["absorber igm"]

    minimum_snr = delta_config_dict["minimum snr"]
    maximal_mean_resolution = delta_config_dict["maximal mean resolution"]
    wavelength_weight_definition = delta_config_dict["wavelength weight definition"]
    wavelength_min = delta_config_dict["wavelength observed minimum"]
    wavelength_max = delta_config_dict["wavelength observed maximum"]
    fill_masked_pixels_flag = delta_config_dict["fill masked pixels"]
    split_forest_flag = delta_config_dict["split forest"]
    zeropad_forest_flag = delta_config_dict["zero padding"]
    split_forest_redshift_flag = delta_config_dict["split in redshift"]
    number_parts = delta_config_dict["number parts"]
    fix_number_parts = delta_config_dict["fix number parts"]
    redshift_min_split = delta_config_dict["redshift min split"]
    redshift_max_split = delta_config_dict["redshift max split"]
    redshift_step_split = delta_config_dict["redshift step split"]
    factor_padding = delta_config_dict["factor padding"]
    wavelength_grid_name = delta_config_dict["telescop wavelength grid"]
    redshift_min_padding = delta_config_dict["redshift min padding"]
    redshift_max_padding = delta_config_dict["redshift max padding"]
    redshift_step_padding = delta_config_dict["redshift step padding"]
    minimal_chunks_size = delta_config_dict["minimal chunks size"]
    maximal_masked_size_pixels = delta_config_dict["maximal masked pixels"]

    delta_object.set_weight(
        wavelength_weight_definition=wavelength_weight_definition,
    )

    delta_object.cut_wavelength(
        wavelength_min=wavelength_min,
        wavelength_max=wavelength_max,
    )

    if minimum_snr is not None:
        if delta_object.mean_snr is not None and delta_object.mean_snr < minimum_snr:
            return []

    if maximal_mean_resolution is not None:
        if (
            delta_object.mean_resolution is not None
            and delta_object.mean_resolution > maximal_mean_resolution
        ):
            return []

    if delta_object.wavelength.size == 0:
        return []

    # Option combinations are checked once per run in config.validate_options.
    if split_forest_flag:
        if split_forest_redshift_flag:
            # Integer steps: max is kept when it falls on the grid (np.arange
            # dropped it, or not, depending on float rounding).
            number_bins = int(
                np.floor((redshift_max_split - redshift_min_split) / redshift_step_split + 1e-6)
            )
            redshift_grid_split = redshift_min_split + redshift_step_split * np.arange(
                number_bins + 1
            )
        else:
            redshift_grid_split = None
            if not fix_number_parts and minimal_chunks_size is not None:
                # As picca: at most 'number parts', each with at least
                # 'minimal chunks size' measured pixels.
                number_parts = min(
                    number_parts,
                    delta_object.wavelength.size // minimal_chunks_size,
                )
                if number_parts == 0:
                    return []

        chunks_list = create_deltas_from_split(
            delta_object,
            split_forest_redshift=split_forest_redshift_flag,
            number_parts=number_parts,
            redshift_grid=redshift_grid_split,
            absorber_igm=absorber_igm,
        )

    elif zeropad_forest_flag:
        number_bins = int(
            np.floor((redshift_max_padding - redshift_min_padding) / redshift_step_padding + 1e-6)
        )
        redshift_grid_pad = redshift_min_padding + redshift_step_padding * np.arange(
            number_bins + 1
        )

        chunks_list = create_deltas_from_zero_padding(
            delta_object,
            wavelength_grid_name,
            redshift_grid_pad,
            factor_padding=factor_padding,
            absorber_igm=absorber_igm,
        )

    else:
        chunks_list = [delta_object]

    chunks_list = [delta for delta in chunks_list if delta.wavelength.size != 0]

    for delta in chunks_list:
        # As picca: mean redshift over the measured pixels, then filling.
        # Zero-padded chunks are already on a regular grid.
        delta.set_mean_redshift(absorber_igm=absorber_igm)
        if fill_masked_pixels_flag and not zeropad_forest_flag:
            delta.fill_masked_pixels()

    if minimal_chunks_size is not None:
        chunks_list = [
            delta
            for delta in chunks_list
            if delta.number_unmasked_pixels >= minimal_chunks_size
        ]

    # As picca: chunks dropped for too many masked pixels keep their number,
    # so CHUNK_ID is set before that cut (picca's z split drops short parts
    # before numbering).
    for chunk_id, delta in enumerate(chunks_list):
        delta.metadata["CHUNK_ID"] = chunk_id

    if maximal_masked_size_pixels is not None:
        # Masked pixels per chunk: pixels added by filling.
        chunks_list = [
            delta
            for delta in chunks_list
            if delta.delta.size - delta.number_unmasked_pixels
            <= maximal_masked_size_pixels
        ]

    return chunks_list
