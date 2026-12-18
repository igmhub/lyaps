#!/usr/bin/env python
"""Compute the averaged 1D power spectrum (fft1d) from a configuration file."""

import argparse
import sys

from lyaps.fft1d.main import process_all


def main(cmdargs):
    """Compute the averaged 1D power spectrum"""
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


if __name__ == "__main__":
    cmdargs = sys.argv[1:]
    main(cmdargs)
