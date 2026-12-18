import argparse
import glob
import itertools
import logging
import multiprocessing as mp
import os
from functools import partial

import numpy as np

from lyaps.config import Config
from lyaps.deltas import apply_common_exposure_mask, treat_one_delta_object
from lyaps.fft1d.main import run_fft1d
from lyaps.fourier import fourier_transform_one_delta_object, group_fourier_chunks
from lyaps.io import (
    read_delta_file,
    read_delta_files,
    write_all_chunk_file,
    write_one_chunk_group,
)

_available_processing_mode = ["separated", "file", "slurm"]


def process_all(config_filename):
    """Runs the pipeline with the 'processing mode' of the configuration.

    separated: all the files are read, then all the deltas are treated, then the
        Fourier chunks are grouped and written ('reading mode' sets the reading).
    file: each process reads, treats and writes one file at a time.
    slurm: as file, in each task of an srun launch; task i of n takes the files
        i, i + n, i + 2n, ... of the sorted list.

    With 'run fft1d', the mean P1D of the Fourier chunks is then computed with
    the [fft1d] section (lyaps.fft1d), in the output folder.
    """
    config = Config(config_filename)
    processing_mode = config.general_config.getstr("processing mode")
    if processing_mode == "separated":
        process_all_separated_steps(config)
    elif processing_mode in ["file", "slurm"]:
        process_all_per_file(config)
    else:
        raise ValueError(
            f"Unsupported processing mode: {processing_mode}. "
            f"Supported modes are {_available_processing_mode}."
        )

    if config.general_config.getboolean("run fft1d"):
        logging.getLogger("log").info("Computing the mean P1D (fft1d).")
        run_fft1d(
            os.path.join(config.out_dir, "FourierDelta"),
            config.out_dir,
            config.overwrite,
            config.general_config.getint("num processors"),
            config.dict_params("fft1d"),
        )


def process_all_separated_steps(config):
    if not isinstance(config, Config):
        config = Config(config)
    log = logging.getLogger("log")
    delta_filenames = get_delta_filenames(config)
    reading_mode = config.general_config.getstr("reading mode")
    delta_format = config.general_config.getstr("delta format")
    number_process = config.general_config.getint("num processors")
    grouping_method = config.general_config.getstr("grouping output method")
    overwrite = config.overwrite

    general_config_dict = config.dict_params("general")
    delta_config_dict = config.dict_params("delta")
    fourier_config_dict = config.dict_params("fourier")

    function = partial(
        compute_fourier_chunks,
        delta_config_dict=delta_config_dict,
        general_config_dict=general_config_dict,
        fourier_config_dict=fourier_config_dict,
    )

    log.info(
        f"Reading {delta_format} delta files from {delta_filenames} "
        f"in {reading_mode} mode."
    )

    deltas = read_delta_files(
        delta_filenames,
        number_process,
        delta_type="real",
        reading_mode=reading_mode,
        delta_format=delta_format,
    )

    log.info(f"Read {len(deltas)} delta objects.")

    apply_common_exposure_mask(deltas, delta_config_dict, fourier_config_dict)

    log.info("Treating delta objects to create chunks and fourier transform them.")

    noise_random_generator = fourier_config_dict["noise random generator"]
    if noise_random_generator == "global" and number_process != 1:
        raise ValueError("'noise random generator' global needs 'num processors' 1.")

    if number_process == 1:
        chunk_list = []
        filename = None
        for delta_object in deltas:
            if (
                noise_random_generator == "global"
                and delta_object.metadata["FILENAME"] != filename
            ):
                # As picca: the global generator starts from the seed in each file.
                filename = delta_object.metadata["FILENAME"]
                np.random.seed(fourier_config_dict["random seed"])
            fourier_chunk_list = function(delta_object)
            chunk_list.extend(fourier_chunk_list)
    else:
        with mp.Pool(number_process) as pool:
            output_pool = pool.map(
                function,
                deltas,
            )
        chunk_list = list(itertools.chain.from_iterable(output_pool))

    log.info(f"Transformed {len(chunk_list)} chunks to Fourier space.")

    log.info(f"Grouping chunks in Fourier space with method {grouping_method}.")

    chunk_list_grouped = group_fourier_chunks(
        chunk_list,
        grouping_method,
    )

    log.info("Writing Fourier chunks to disk.")

    write_all_chunk_file(
        os.path.join(config.out_dir, "FourierDelta"),
        chunk_list_grouped,
        overwrite,
        number_process,
    )


def process_all_per_file(config):
    if not isinstance(config, Config):
        config = Config(config)
    log = logging.getLogger("log")
    delta_filenames = get_delta_filenames(config)
    number_process = config.general_config.getint("num processors")
    grouping_method = config.general_config.getstr("grouping output method")
    overwrite = config.overwrite
    output_path = os.path.join(config.out_dir, "FourierDelta")

    general_config_dict = config.dict_params("general")
    delta_config_dict = config.dict_params("delta")
    fourier_config_dict = config.dict_params("fourier")

    noise_random_generator = fourier_config_dict["noise random generator"]
    if noise_random_generator == "global" and number_process != 1:
        raise ValueError("'noise random generator' global needs 'num processors' 1.")

    function = partial(
        compute_fourier_chunks_one_file,
        delta_config_dict=delta_config_dict,
        general_config_dict=general_config_dict,
        fourier_config_dict=fourier_config_dict,
        output_path=output_path,
        overwrite=overwrite,
    )

    log.info(
        f"Reading, treating and writing {len(delta_filenames)} delta files, "
        "one file per process."
    )

    if number_process == 1:
        output_pool = [function(filename) for filename in delta_filenames]
    else:
        with mp.Pool(number_process) as pool:
            output_pool = pool.map(
                function,
                delta_filenames,
                chunksize=1,
            )

    if grouping_method == "file":
        log.info(f"Transformed and wrote {sum(output_pool)} chunks.")
        return

    # The other grouping methods mix the files: the chunks are grouped here.
    chunk_list = list(itertools.chain.from_iterable(output_pool))

    log.info(f"Transformed {len(chunk_list)} chunks to Fourier space.")

    log.info(f"Grouping chunks in Fourier space with method {grouping_method}.")

    chunk_list_grouped = group_fourier_chunks(
        chunk_list,
        grouping_method,
    )

    log.info("Writing Fourier chunks to disk.")

    write_all_chunk_file(
        output_path,
        chunk_list_grouped,
        overwrite,
        number_process,
    )


def get_delta_filenames(config):
    """Delta files of this task (all of them outside the slurm processing mode)."""
    delta_filenames = glob.glob(
        os.path.join(config.in_dir, config.general_config.getstr("string search"))
    )
    if config.number_tasks == 1:
        return delta_filenames

    grouping_method = config.general_config.getstr("grouping output method")
    if grouping_method != "file":
        raise ValueError(
            f"The grouping output method {grouping_method} mixes the files of "
            "different tasks: use 'grouping output method' file with the slurm "
            "processing mode."
        )
    return sorted(delta_filenames)[config.task_index :: config.number_tasks]


def compute_fourier_chunks(
    delta_object,
    delta_config_dict,
    general_config_dict,
    fourier_config_dict,
):

    chunks = treat_one_delta_object(
        delta_object,
        delta_config_dict,
        general_config_dict,
    )

    fourier_chunk_list = []
    for chunk in chunks:
        fourier_chunk_list.append(
            fourier_transform_one_delta_object(
                chunk,
                fourier_config_dict,
                chunk_id=chunk.metadata["CHUNK_ID"],
                zero_padding=delta_config_dict["zero padding"],
            )
        )

    return fourier_chunk_list


def compute_fourier_chunks_one_file(
    filename,
    delta_config_dict,
    general_config_dict,
    fourier_config_dict,
    output_path,
    overwrite,
):
    """Reads, treats and transforms the deltas of one file.

    With the grouping method file, writes the chunks and returns their number;
    otherwise returns the chunks, grouped later with those of the other files.
    """
    grouping_method = general_config_dict["grouping output method"]

    if fourier_config_dict["noise random generator"] == "global":
        # As picca: the global generator starts from the seed in each file.
        np.random.seed(fourier_config_dict["random seed"])

    deltas = read_delta_file(
        filename,
        delta_type="real",
        delta_format=general_config_dict["delta format"],
    )
    apply_common_exposure_mask(deltas, delta_config_dict, fourier_config_dict)

    chunk_list = []
    for delta_object in deltas:
        chunk_list.extend(
            compute_fourier_chunks(
                delta_object,
                delta_config_dict,
                general_config_dict,
                fourier_config_dict,
            )
        )

    if grouping_method != "file":
        return chunk_list

    if len(chunk_list) > 0:
        write_one_chunk_group(
            group_fourier_chunks(chunk_list, grouping_method)[0],
            output_path,
            overwrite,
        )
    return len(chunk_list)


def main(cmdargs=None):
    """Command line: lyaps <configuration file>."""
    parser = argparse.ArgumentParser(
        description="Fourier chunks of the Lyman-alpha forest deltas, and the "
        "mean P1D with 'run fft1d'",
    )
    parser.add_argument(
        "config",
        type=str,
        help="lyaps configuration file: sections [general], [delta], [fourier] "
        "and [fft1d] (see lyaps/example/explanatory.ini)",
    )
    args = parser.parse_args(cmdargs)
    process_all(args.config)
