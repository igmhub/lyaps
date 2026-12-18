def compute_pk_cross_exposure(fft_delta_array, fft_delta_array_2):
    """
    Computes the cross-exposure power spectrum estimator.

    Arguments
    ---------
    fft_delta_array: numpy.array
    Contains the the fft of delta for all individual exposures

    fft_delta_array_2: numpy.array
    Contains the the fft of delta for all individual exposures for the second term

    Return
    ------
    pk_cross_exposure: numpy.array
    The power spectrum of the cross exposure estimator

    """
    number_exposures = len(fft_delta_array)
    if number_exposures < 2:
        raise ValueError(
            "The cross exposure estimator can only be used "
            "with a number of exposures equal or higher than 2"
        )

    pk_cross_exposure = np.zeros_like(fft_delta_array[0], dtype=np.float_)

    for i, fft_delta_i in enumerate(fft_delta_array):
        for j, fft_delta_2_j in enumerate(fft_delta_array_2):
            if j != i:
                pk_cross_exposure += (
                    fft_delta_i.real * fft_delta_2_j.real
                    + fft_delta_i.imag * fft_delta_2_j.imag
                )
    number_pairs = number_exposures * (number_exposures - 1)
    pk_cross_exposure = pk_cross_exposure / number_pairs

    return pk_cross_exposure


class Pk1D:
    """Class to represent the 1D Power Spectrum for a given forest

    Class Methods
    -------------
    from_fitsio
    write_fits

    Methods
    -------
    __init__

    Attributes
    ----------
    ra: float
    Right-ascension of the quasar (in radians).

    dec: float
    Declination of the quasar (in radians).

    z_qso: float
    Redshift of the quasar.

    mean_z: float
    Mean redshift of the forest

    mean_snr: float
    Mean signal-to-noise ratio in the forest

    mean_reso: float
    Mean resolution of the forest

    num_masked_pixels: int
    Number of masked pixels

    linear_bining: bool
    If the spectra used is linearly binned or not

    los_id: int
    Indentifier of the quasar (TARGETID in DESI)

    chunk_id: int
    For forest cut in chunks, identifier of the chunk

    k: array of float
    Fourier modes

    pk_raw: array of float
    Raw power spectrum

    pk_noise: array of float
    Noise power spectrum for the different Fourier modes

    pk_diff: array of float or None - default: None
    Power spectrum of exposures_diff for the different Fourier modes

    correction_reso: array of float
    Resolution correction

    pk: array of float
    Power Spectrum

    fft_delta: array of float
    In the case where the fft of delta is stored, contains it

    fft_delta_noise: array of float
    fft of noise realization

    fft_delta_diff: array of float
    fft of exposure difference
    """

    # pylint: disable=too-many-arguments
    def __init__(
        self,
        ra=None,
        dec=None,
        z_qso=None,
        mean_z=None,
        mean_snr=None,
        mean_reso=None,
        num_masked_pixels=None,
        linear_bining=None,
        los_id=None,
        chunk_id=None,
        k=None,
        pk_raw=None,
        pk_noise=None,
        pk_diff=None,
        correction_reso=None,
        pk=None,
        fft_delta=None,
        fft_delta_noise=None,
        fft_delta_diff=None,
    ):
        """Initialize instance

        Arguments
        ---------
        ra: float
        Right-ascension of the quasar (in radians).

        dec: float
        Declination of the quasar (in radians).

        z_qso: float
        Redshift of the quasar.

        mean_z: float
        Mean redshift of the forest

        mean_snr: float
        Mean signal-to-noise ratio in the forest

        mean_reso: float
        Mean resolution of the forest

        num_masked_pixels: int
        Number of masked pixels

        linear_bining: bool
        If the spectra used is linearly binned or not

        los_id: int
        Indentifier of the quasar (TARGETID in DESI)

        chunk_id: int
        For forest cut in chunks, identifier of the chunk

        k: array of float
        Fourier modes

        pk_raw: array of float
        Raw power spectrum

        pk_noise: array of float
        Noise power spectrum for the different Fourier modes

        pk_diff: array of float or None - default: None
        Power spectrum of exposures_diff for the different Fourier modes

        correction_reso: array of float
        Resolution correction

        pk: array of float
        Power Spectrum

        fft_delta: array of float
        In the case where the fft of delta is stored, contains it

        fft_delta_noise: array of float
        fft of noise realization

        fft_delta_diff: array of float
        fft of exposure difference

        """
        self.ra = ra
        self.dec = dec
        self.z_qso = z_qso
        self.mean_z = mean_z
        self.mean_snr = mean_snr
        self.mean_reso = mean_reso
        self.num_masked_pixels = num_masked_pixels
        self.linear_bining = linear_bining
        self.los_id = los_id
        self.chunk_id = chunk_id

        self.k = k
        self.pk_raw = pk_raw
        self.pk_noise = pk_noise
        self.pk_diff = pk_diff
        self.correction_reso = correction_reso
        self.pk = pk
        self.fft_delta = fft_delta
        self.fft_delta_noise = fft_delta_noise
        self.fft_delta_diff = fft_delta_diff

    @classmethod
    def from_fitsio(cls, hdu):
        """Read the 1D Power Spectrum from fits file

        Arguments
        ---------
        hdu: Header Data Unit
        Header Data Unit where the 1D Power Spectrum is read

        Return
        ------
        An intialized instance of Pk1D
        """

        header = hdu.read_header()

        ra = header["RA"]
        dec = header["DEC"]
        z_qso = header["Z"]
        mean_z = header["MEANZ"]
        mean_reso = header["MEANRESO"]
        mean_snr = header["MEANSNR"]
        num_masked_pixels = header["NBMASKPIX"]
        linear_bining = header["LIN_BIN"]
        los_id = header["LOS_ID"]
        chunk_id = header["CHUNK_ID"]

        data = hdu.read()
        k = data["K"][:]
        pk_noise = data["PK_NOISE"][:]
        correction_reso = data["COR_RESO"][:]
        pk_diff = data["PK_DIFF"][:]
        pk = data["PK"][:]
        pk_raw = data["PK_RAW"][:]

        try:
            fft_delta = data["DELTA_K"][:]
            fft_delta_noise = data["DELTA_NOISE_K"][:]
            fft_delta_diff = data["DELTA_DIFF_K"][:]

        except ValueError:
            fft_delta = None
            fft_delta_noise = None
            fft_delta_diff = None

        return cls(
            ra=ra,
            dec=dec,
            z_qso=z_qso,
            mean_z=mean_z,
            mean_snr=mean_snr,
            mean_reso=mean_reso,
            num_masked_pixels=num_masked_pixels,
            linear_bining=linear_bining,
            los_id=los_id,
            chunk_id=chunk_id,
            k=k,
            pk_raw=pk_raw,
            pk_noise=pk_noise,
            pk_diff=pk_diff,
            correction_reso=correction_reso,
            pk=pk,
            fft_delta=fft_delta,
            fft_delta_noise=fft_delta_noise,
            fft_delta_diff=fft_delta_diff,
        )

    def write_fits(self, file):
        """Write an individual pk1D inside a FITS file.

        Arguments
        ---------
        file: fitsio file
        File to which a pk1D hdu will be added

        Return
        ------
        None
        """
        header = [
            {
                "name": "RA",
                "value": self.ra,
                "comment": "QSO's Right Ascension [degrees]",
            },
            {
                "name": "DEC",
                "value": self.dec,
                "comment": "QSO's Declination [degrees]",
            },
            {"name": "Z", "value": self.z_qso, "comment": "QSO's redshift"},
            {
                "name": "MEANZ",
                "value": self.mean_z,
                "comment": "Absorbers mean redshift",
            },
            {
                "name": "MEANSNR",
                "value": self.mean_snr,
                "comment": "Mean signal to noise ratio",
            },
            {
                "name": "MEANRESO",
                "value": self.mean_reso,
                "comment": "Mean resolution [km/s]",
            },
            {
                "name": "NBMASKPIX",
                "value": self.num_masked_pixels,
                "comment": "Number of masked pixels in the section",
            },
            {
                "name": "LIN_BIN",
                "value": self.linear_bining,
                "comment": "analysis was performed on delta with linear binned lambda",
            },
            {
                "name": "LOS_ID",
                "value": self.los_id,
                "comment": "line of sight identifier, e.g. THING_ID or TARGETID",
            },
            {
                "name": "CHUNK_ID",
                "value": self.chunk_id,
                "comment": "Chunk (sub-forest) identifier",
            },
        ]

        cols = [
            self.k,
            self.pk_raw,
            self.pk_noise,
            self.pk_diff,
            self.correction_reso,
            self.pk,
        ]
        names = ["K", "PK_RAW", "PK_NOISE", "PK_DIFF", "COR_RESO", "PK"]
        comments = [
            "Wavenumber",
            "Raw power spectrum",
            "Noise's power spectrum",
            "Noise coadd difference power spectrum",
            "Correction resolution function",
            "Corrected power spectrum (resolution and noise)",
        ]
        if self.linear_bining:
            baseunit = "AA"
        else:
            baseunit = "km/s"
        units = [
            f"({baseunit})^-1",
            f"{baseunit}",
            f"{baseunit}",
            f"{baseunit}",
            f"{baseunit}",
            f"{baseunit}",
        ]

        if self.fft_delta is not None:
            cols += [
                self.fft_delta,
                self.fft_delta_noise,
                self.fft_delta_diff,
            ]
            names += [
                "DELTA_K",
                "DELTA_NOISE_K",
                "DELTA_DIFF_K",
            ]
            comments += [
                "Fourier delta",
                "Fourier delta noise",
                "Fourier delta diff",
            ]
            units += [
                f"{baseunit}^(1/2)",
                f"{baseunit}^(1/2)",
                f"{baseunit}^(1/2)",
            ]

        file.write(
            cols,
            names=names,
            header=header,
            comment=comments,
            units=units,
        )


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
