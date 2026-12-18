"""End-to-end test: the lyaps command line on two small DESI DR1 delta files
(test/data/Delta, 5 forests) with the DR1 example configuration, Fourier step
then mean P1D (fft1d), compared with the reference outputs in
test/data/reference.

After an intended change of the outputs, rewrite the reference:
    pytest --basetemp=/tmp/lyaps_test
    rm -r test/data/reference && mkdir test/data/reference
    cp -r /tmp/lyaps_test/test_lyaps_dr1_files0/output/{FourierDelta,mean_*.fits.gz} test/data/reference/
"""

import configparser
import glob
import os

import fitsio
import numpy as np

from lyaps.main import main

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
REFERENCE_DIR = os.path.join(TEST_DIR, "data", "reference")


def test_lyaps_dr1_files(tmp_path):
    output_dir = os.path.join(tmp_path, "output")
    config = configparser.ConfigParser()
    config.read(os.path.join(TEST_DIR, os.pardir, "lyaps", "example", "desi_dr1_full.ini"))
    config["general"]["in dir"] = os.path.join(TEST_DIR, "data", "Delta")
    config["general"]["out dir"] = output_dir
    config["general"]["num processors"] = "2"
    # astropy's bootstrap draws from the unseeded numpy global generator.
    config["fft1d"]["bootstrap"] = "False"
    config["fft1d"]["bootstrap average"] = "False"
    config_filename = os.path.join(tmp_path, "config.ini")
    with open(config_filename, "w") as file:
        config.write(file)

    main([config_filename])

    outputs = sorted(glob.glob("**/*.fits.gz", root_dir=output_dir, recursive=True))
    references = sorted(glob.glob("**/*.fits.gz", root_dir=REFERENCE_DIR, recursive=True))
    assert outputs and outputs == references
    for output in outputs:
        with fitsio.FITS(os.path.join(output_dir, output)) as new, fitsio.FITS(
            os.path.join(REFERENCE_DIR, output)
        ) as reference:
            assert len(new) == len(reference), output
            for index in range(1, len(reference)):
                new_data, reference_data = new[index].read(), reference[index].read()
                assert new_data.dtype.names == reference_data.dtype.names, output
                for column in reference_data.dtype.names:
                    np.testing.assert_allclose(
                        new_data[column],
                        reference_data[column],
                        rtol=1e-9,
                        err_msg=f"{output} HDU {index} {column}",
                    )
