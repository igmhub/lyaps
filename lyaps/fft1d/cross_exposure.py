"""Cross-exposure power spectrum of single-exposure Fourier chunks.

Same estimator as picca_Pk1D_cross_exposure.py: the chunks of one file are
grouped by (LOS_ID, CHUNK_ID), and each group of at least two exposures of the
same length gives one chunk, averaged over the pairs of different exposures.
"""

import numpy as np
from astropy.table import Table

from lyaps.fft1d.window import add_window_columns


def compute_pk_cross_exposure(fourier_deltas, fourier_deltas_2):
    """Mean over the pairs i != j of Re(fourier_deltas[i] fourier_deltas_2[j]*)."""
    number_exposures = len(fourier_deltas)
    power_spectrum = np.zeros(fourier_deltas.shape[1])
    for i in range(number_exposures):
        for j in range(number_exposures):
            if i != j:
                power_spectrum += (
                    fourier_deltas[i].real * fourier_deltas_2[j].real
                    + fourier_deltas[i].imag * fourier_deltas_2[j].imag
                )
    return power_spectrum / (number_exposures * (number_exposures - 1))


def cross_exposure_chunks(fourier_chunks, window=False):
    """Cross-exposure chunks of one file.

    Arguments
    ---------
    fourier_chunks: list of FourierSpaceDelta
    Chunks of one fourier-delta file, one per exposure, read with DELTA_NOISE.

    window: bool
    If True, adds the window matrix columns (window.add_window_columns), with
    window_weight the mean of the exposures' POWER_SPECTRUM_WEIGHT (identical
    with the common exposure mask and mask weights) and cor_reso_raw the mean
    over the pairs i != j of R_i R_j.

    Return
    ------
    List of (chunk_table, chunk_header), one per (LOS_ID, CHUNK_ID) group, in
    (LOS_ID, CHUNK_ID) order as picca. chunk_table has the columns of
    averaging.fourier_delta_to_pk1d_table.
    """
    groups = {}
    for chunk in fourier_chunks:
        key = (int(chunk.metadata["LOS_ID"]), int(chunk.metadata["CHUNK_ID"]))
        groups.setdefault(key, []).append(chunk)

    output = []
    for (los_id, chunk_id), chunks in sorted(groups.items()):
        if len(chunks) < 2 or len({chunk.delta.size for chunk in chunks}) != 1:
            continue
        delta = np.array([chunk.delta for chunk in chunks])
        delta_noise = np.array([chunk.delta_noise for chunk in chunks])
        resolution_correction = np.array(
            [chunk.resolution_correction for chunk in chunks]
        )
        delta_resolution_corrected = delta / np.sqrt(resolution_correction)

        chunk_table = Table(
            {
                "k": chunks[0].wavenumber,
                "Pk_raw": compute_pk_cross_exposure(delta, delta),
                "Pk_noise": 2 * compute_pk_cross_exposure(delta, delta_noise)
                - compute_pk_cross_exposure(delta_noise, delta_noise),
                "Pk_diff": np.zeros(delta.shape[1]),
                "cor_reso": np.mean(resolution_correction, axis=0),
                "Pk": compute_pk_cross_exposure(
                    delta_resolution_corrected, delta_resolution_corrected
                ),
            }
        )
        chunk_header = {
            "LOS_ID": los_id,
            "CHUNK_ID": chunk_id,
            "MEANZ": chunks[0].metadata["MEANZ"],
            "MEANSNR": np.sqrt(len(chunks))
            * np.mean([chunk.metadata["MEANSNR"] for chunk in chunks]),
        }
        if window:
            add_window_columns(chunk_table, chunks[0], chunks[0].metadata)
            chunk_table["window_weight"] = np.mean(
                [chunk.power_spectrum_weight for chunk in chunks], axis=0
            )
            resolution_raw = np.sqrt(
                [chunk.resolution_correction_raw for chunk in chunks]
            )
            chunk_table["cor_reso_raw"] = compute_pk_cross_exposure(
                resolution_raw, resolution_raw
            )
        output.append((chunk_table, chunk_header))
    return output
