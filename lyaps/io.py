import itertools
import multiprocessing as mp
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import fitsio
import numpy as np

from lyaps.deltas import RealSpaceDelta
from lyaps.fourier import FourierSpaceDelta

_available_reading_mode = ["file", "hdu", "hdu_thread"]
_available_delta_format = ["BinTableHDU", "ImageHDU"]

_delta_classes = {
    "real": RealSpaceDelta,
    "fourier": FourierSpaceDelta,
}


def _get_delta_class(delta_type):
    if delta_type not in _delta_classes:
        raise ValueError(
            f"Unsupported delta type: {delta_type}. "
            f"Supported types are {list(_delta_classes)}."
        )
    return _delta_classes[delta_type]


def _map(function, items, number_process, executor="process"):
    """Apply function to items: serial for one process, else a process or thread pool."""
    if number_process == 1:
        return [function(item) for item in items]
    if executor == "thread":
        with ThreadPoolExecutor(max_workers=number_process) as pool:
            return list(pool.map(function, items))
    with mp.Pool(number_process) as pool:
        return pool.map(function, items)


def read_image_data(fits_file, columns=None):
    """Reads the (data, header) pairs of a picca ImageHDU delta file, one per forest.

    The file holds a common wavelength grid (LAMBDA), one METADATA row per forest
    and DELTA (or DELTA_BLIND), WEIGHT and CONT images, NaN outside each forest.
    Each forest becomes a table with the BinTableHDU columns (LAMBDA, DELTA,
    WEIGHT, CONT) on its pixels, and a header made of its METADATA row, BLINDING
    and the wavelength solution, so that from_fitsio_data reads it.
    columns: images to read among WEIGHT and CONT, None for all;
    LAMBDA and the delta image are always read.
    """
    lambda_header = fits_file["LAMBDA"].read_header()
    blinding = fits_file["METADATA"].read_header().get("BLINDING", "none")
    delta_name = "DELTA" if blinding == "none" else "DELTA_BLIND"

    images = {delta_name: fits_file[delta_name].read()}
    for name in ["WEIGHT", "CONT"]:
        if name in fits_file and (columns is None or name in columns):
            images[name] = fits_file[name].read()
    wavelength = fits_file["LAMBDA"].read()
    metadata_table = fits_file["METADATA"].read()

    file_metadata = {"BLINDING": blinding}
    for key in ["WAVE_SOLUTION", "DELTA_LAMBDA", "DELTA_LOG_LAMBDA"]:
        if key in lambda_header:
            file_metadata[key] = lambda_header[key]
    file_metadata["FILENAME"] = fits_file["LAMBDA"].get_filename().split("/")[-1]

    dtype = [("LAMBDA", wavelength.dtype)] + [
        (name, image.dtype) for name, image in images.items()
    ]
    image_data = []
    for index, row in enumerate(metadata_table):
        # Pixels of the forest: the images are NaN elsewhere.
        pixels = np.isfinite(images[delta_name][index])
        data_table = np.empty(np.count_nonzero(pixels), dtype=dtype)
        data_table["LAMBDA"] = wavelength[pixels]
        for name, image in images.items():
            data_table[name] = image[index][pixels]
        metadata = fitsio.FITSHDR(
            {name: row[name].item() for name in metadata_table.dtype.names}
        )
        for key, value in file_metadata.items():
            metadata[key] = value
        image_data.append((data_table, metadata))
    return image_data


def read_delta_file(
    filename, delta_type="real", columns=None, delta_format="BinTableHDU"
):
    """Reads the delta objects of a file: one per HDU (BinTableHDU), or one per
    forest of a picca ImageHDU file."""
    delta_class = _get_delta_class(delta_type)
    with fitsio.FITS(filename) as f:
        if delta_format == "ImageHDU":
            return [
                delta_class.from_fitsio_data(*data)
                for data in read_image_data(f, columns=columns)
            ]
        return [delta_class.from_fitsio(hdu, columns=columns) for hdu in f[1:]]


def read_hdu_data_from_file(filename, columns=None):
    """Reads the (data, header) pairs of a file, one per HDU."""
    hdu_data = []
    with fitsio.FITS(filename) as f:
        for data_unit in f[1:]:
            metadata = data_unit.read_header()
            metadata["FILENAME"] = data_unit.get_filename().split("/")[-1]
            hdu_data.append((data_unit.read(columns=columns), metadata))
    return hdu_data


def _delta_from_hdu_data(hdu_data, delta_class):
    return delta_class.from_fitsio_data(*hdu_data)


def _delta_from_shared_hdu(hdu_and_lock, delta_class, columns=None):
    """Builds the object of one HDU of a file shared by several threads."""
    data_unit, lock = hdu_and_lock
    with lock:
        # fitsio moves to the HDU, then reads it: another thread must not move
        # the file in between.
        data_table = data_unit.read(columns=columns)
        metadata = data_unit.read_header()
        metadata["FILENAME"] = data_unit.get_filename().split("/")[-1]
    return delta_class.from_fitsio_data(data_table, metadata)


def read_delta_files(
    filenames,
    number_process,
    delta_type="real",
    reading_mode="file",
    columns=None,
    delta_format="BinTableHDU",
):
    """Reads the delta objects of several files.

    delta_type: "real" (RealSpaceDelta) or "fourier" (FourierSpaceDelta).
    reading_mode:
        file: processes read whole files and build the objects.
        hdu: processes read the raw HDU data, a second pool builds the objects.
        hdu_thread: threads build the objects from the HDUs of all the files.
    columns: columns to read, None for all.
    delta_format: "BinTableHDU" (one HDU per forest) or "ImageHDU" (picca's
        default save format: one image per quantity, one row per forest;
        file reading mode only).
    """
    delta_class = _get_delta_class(delta_type)
    if delta_format not in _available_delta_format:
        raise ValueError(
            f"Unsupported delta format: {delta_format}. "
            f"Supported formats are {_available_delta_format}."
        )
    if delta_format == "ImageHDU" and reading_mode != "file":
        raise ValueError(
            f"Reading mode {reading_mode} is not available for the ImageHDU "
            "format (no HDU per forest): use file."
        )
    if reading_mode == "file":
        delta_lists = _map(
            partial(
                read_delta_file,
                delta_type=delta_type,
                columns=columns,
                delta_format=delta_format,
            ),
            filenames,
            number_process,
        )
        return list(itertools.chain.from_iterable(delta_lists))
    if reading_mode == "hdu":
        hdu_data_lists = _map(
            partial(read_hdu_data_from_file, columns=columns),
            filenames,
            number_process,
        )
        return _map(
            partial(_delta_from_hdu_data, delta_class=delta_class),
            list(itertools.chain.from_iterable(hdu_data_lists)),
            number_process,
        )
    if reading_mode == "hdu_thread":
        fits_files = []
        try:
            for filename in filenames:
                fits_files.append(fitsio.FITS(filename))
            # One lock per file: the threads share its handle.
            locks = [threading.Lock() for _ in fits_files]
            hdus = [
                (hdu, lock)
                for fits_file, lock in zip(fits_files, locks)
                for hdu in fits_file[1:]
            ]
            return _map(
                partial(
                    _delta_from_shared_hdu,
                    delta_class=delta_class,
                    columns=columns,
                ),
                hdus,
                number_process,
                executor="thread",
            )
        finally:
            for fits_file in fits_files:
                fits_file.close()
    raise ValueError(
        f"Unsupported reading mode: {reading_mode}. "
        f"Supported modes are {_available_reading_mode}."
    )


def write_one_chunk_group(chunk_group, output_path, overwrite):

    arg_filename_out, chunk_list = chunk_group[0], chunk_group[1]
    hdu_list = []
    filename_out = os.path.join(
        output_path, f"fourier-delta-{arg_filename_out}.fits.gz"
    )
    for _, chunk in enumerate(chunk_list):
        hdu_list.append(chunk.create_hdu())
    with fitsio.FITS(filename_out, "rw", clobber=overwrite) as f:
        for hdu in hdu_list:
            f.write(hdu[0], header=hdu[1])


def write_all_chunk_file(
    output_path,
    chunk_list_grouped,
    overwrite,
    number_process,
):

    function = partial(
        write_one_chunk_group,
        output_path=output_path,
        overwrite=overwrite,
    )

    if number_process == 1:
        for _, group in enumerate(chunk_list_grouped):
            function(group)

    else:
        with mp.Pool(number_process) as pool:
            pool.map(
                function,
                chunk_list_grouped,
            )


# + writing functions for FourierSpaceDelta objects
