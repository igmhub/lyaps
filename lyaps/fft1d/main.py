"""Runs fft1d: mean P1D of the fourier-delta files of a lyaps run.

process_all(config): fft1d alone, from its configuration ([general] and [fft1d]).
main: command line lyaps-fft1d <configuration file>, calls process_all.
run_fft1d: the [fft1d] options to run_averaging; also called by lyaps.main
after the Fourier step ('run fft1d' in [general]).
"""

import argparse
import glob
import logging
import os
from multiprocessing import Pool

import numpy as np
from astropy.table import vstack

from lyaps.fft1d import utils
from lyaps.fft1d.averaging import compute_mean_pk1d
from lyaps.fft1d.config import Config
from lyaps.fft1d.io import read_pk1d, write_mean_pk1d

def process_all(config_filename):
    """Runs fft1d alone from its configuration (file path or dict)."""
    config = Config(config_filename)
    run_fft1d(
        config.in_dir,
        config.out_dir,
        config.overwrite,
        config.general_config.getint("num processors"),
        config.dict_params("fft1d"),
    )


def run_fft1d(in_dir, out_dir, overwrite, number_process, fft1d_config_dict):
    """Mean P1D of the fourier-delta files of in_dir, written in out_dir, with
    the [fft1d] options."""
    weight_method = fft1d_config_dict["weight method"]
    velunits = fft1d_config_dict["velocity units"]
    nomedians = not fft1d_config_dict["medians"]
    rebinfac = int(fft1d_config_dict["rebin factor"])
    snr_cut_scheme = fft1d_config_dict["snr cut scheme"]

    # Option combinations are checked once per run in config.validate_fft1d_options.
    if snr_cut_scheme == "eboss":
        snrcut = utils.EBOSS_SNR_CUT
        zbins_snrcut = utils.EBOSS_SNR_CUT_REDSHIFTS
    elif snr_cut_scheme == "fixed":
        snrcut = np.array([_float_or_none(fft1d_config_dict["snr cut"])])
        zbins_snrcut = None
    else:
        snrcut = None
        zbins_snrcut = None

    kedge_min, kedge_max, kedge_bin = define_wavenumber_array(
        _float_or_none(fft1d_config_dict["wavenumber edge min"]),
        _float_or_none(fft1d_config_dict["wavenumber edge max"]),
        _float_or_none(fft1d_config_dict["wavenumber edge step"]),
        velunits,
        float(fft1d_config_dict["pixel size"]),
        rebinfac,
    )
    k_edges = np.arange(kedge_min, kedge_max, kedge_bin)
    z_edges = np.around(
        np.arange(
            float(fft1d_config_dict["redshift edge min"]),
            float(fft1d_config_dict["redshift edge max"]),
            float(fft1d_config_dict["redshift edge step"]),
        ),
        5,
    )

    output_file = fft1d_config_dict["output file"]
    if output_file is None:
        med_ext = "" if nomedians else "_medians"
        snr_ext = "_snr_cut" if snrcut is not None else ""
        vel_ext = "_vel" if velunits else ""
        rebin_ext = f"_rebin{rebinfac}" if rebinfac != 1 else ""
        output_file = (
            f"mean_Pk1d_{weight_method}{med_ext}{snr_ext}{vel_ext}{rebin_ext}.fits.gz"
        )
    output_file = os.path.join(out_dir, output_file)

    output_snrfit = fft1d_config_dict["snr fit output"]
    if output_snrfit is not None:
        output_snrfit = os.path.join(out_dir, output_snrfit)

    if fft1d_config_dict["skymask file"] is not None:
        skymask_matrices = utils.skyline_mask_matrices_desi(
            z_edges,
            fft1d_config_dict["skymask file"],
            minwave=float(fft1d_config_dict["skymask minimum wavelength"]),
            maxwave=float(fft1d_config_dict["skymask maximum wavelength"]),
            dwave=float(fft1d_config_dict["skymask wavelength step"]),
        )
    else:
        skymask_matrices = None

    run_averaging(
        in_dir,
        output_file,
        z_edges,
        k_edges,
        weight_method=weight_method,
        apply_z_weights=fft1d_config_dict["redshift weights"],
        output_snrfit=output_snrfit,
        snrcut=snrcut,
        skymask_matrices=skymask_matrices,
        zbins_snrcut=zbins_snrcut,
        nomedians=nomedians,
        velunits=velunits,
        overwrite=overwrite,
        ncpu=number_process,
        compute_covariance=fft1d_config_dict["covariance"],
        compute_bootstrap=fft1d_config_dict["bootstrap"],
        number_bootstrap=int(fft1d_config_dict["number bootstrap"]),
        compute_bootstrap_average=fft1d_config_dict["bootstrap average"],
        number_bootstrap_average=int(fft1d_config_dict["number bootstrap average"]),
        cross_exposure=fft1d_config_dict["cross exposure"],
        noise_estimator=fft1d_config_dict["noise estimator"],
        covariance_normalization=fft1d_config_dict["covariance normalization"],
        window=fft1d_config_dict["window"],
    )


def _float_or_none(value):
    """Float of a config value (an .ini "2" is read as an int), None kept."""
    return None if value is None else float(value)


def define_wavenumber_array(k_min, k_max, k_dist, velunits, pixsize, rebinfac):
    """Define the wavenumber array limits and binning
    Default binning defined linearly with assumed average redshift of 3.4,
    and a forest defined between 1050 and 1200 Angstrom.
    Default velocity binning with same number of pixels"""

    k_min_lin_default = utils.DEFAULT_K_MIN_LIN * rebinfac
    k_max_lin_default = np.pi / pixsize
    nb_k_bins = int(
        k_max_lin_default / k_min_lin_default / utils.DEFAULT_K_BINNING_FACTOR
    )
    k_dist_lin_default = (k_max_lin_default - k_min_lin_default) / nb_k_bins

    k_dist_vel_default = utils.DEFAULT_K_BIN_VEL * rebinfac
    k_max_vel_default = utils.DEFAULT_K_MIN_VEL + nb_k_bins * k_dist_vel_default

    if velunits:
        if k_min is None:
            k_min = utils.DEFAULT_K_MIN_VEL
        if k_max is None:
            k_max = k_max_vel_default
        if k_dist is None:
            k_dist = k_dist_vel_default
    else:
        if k_min is None:
            k_min = k_min_lin_default
        if k_max is None:
            k_max = k_max_lin_default
        if k_dist is None:
            k_dist = k_dist_lin_default

    return k_min, k_max, k_dist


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

    logging.getLogger("log").info("Individual P1Ds read, now computing statistics.")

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


def main(cmdargs=None):
    """Command line: lyaps-fft1d <configuration file>."""
    parser = argparse.ArgumentParser(
        description="Compute the averaged 1D power spectrum (fft1d)",
    )
    parser.add_argument(
        "config",
        type=str,
        help="fft1d configuration file: sections [general] (in dir, out dir, "
        "overwrite, ...) and [fft1d] (the [fft1d] section of a lyaps configuration)",
    )
    args = parser.parse_args(cmdargs)
    process_all(args.config)
