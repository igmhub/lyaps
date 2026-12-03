import itertools
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import fitsio

from lyaps.deltas import RealSpaceDelta
from lyaps.fourier import FourierSpaceDelta

_available_reading_mode = ["file", "hdu", "hdu_thread"]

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


def read_delta_file(filename, delta_type="real", columns=None):
    """Reads the delta objects of a file, one per HDU."""
    delta_class = _get_delta_class(delta_type)
    with fitsio.FITS(filename) as f:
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


def read_delta_files(
    filenames,
    number_process,
    delta_type="real",
    reading_mode="file",
    columns=None,
):
    """Reads the delta objects of several files.

    delta_type: "real" (RealSpaceDelta) or "fourier" (FourierSpaceDelta).
    reading_mode:
        file: processes read whole files and build the objects.
        hdu: processes read the raw HDU data, a second pool builds the objects.
        hdu_thread: threads build the objects from the HDUs of all the files.
    columns: columns to read, None for all.
    """
    delta_class = _get_delta_class(delta_type)
    if reading_mode == "file":
        delta_lists = _map(
            partial(read_delta_file, delta_type=delta_type, columns=columns),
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
            hdus = [hdu for fits_file in fits_files for hdu in fits_file[1:]]
            return _map(
                partial(delta_class.from_fitsio, columns=columns),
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
