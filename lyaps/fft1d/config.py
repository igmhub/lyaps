"""Configuration of fft1d run alone: sections [general] and [fft1d].

[fft1d] is the section of a lyaps configuration (lyaps.config), with the same
options, defaults and checks.
"""

from lyaps.config import Config as LyapsConfig
from lyaps.config import (
    accepted_fft1d_options,
    default_config,
    mandatory_fft1d_options,
    validate_fft1d_options,
)

accepted_general_options = [
    "in dir",
    "out dir",
    "overwrite",
    "log",
    "logging level console",
    "logging level file",
    "num processors",
]

mandatory_general_options = [
    "in dir",
    "out dir",
    "overwrite",
]


class Config(LyapsConfig):
    """Reads and checks an fft1d configuration (file path or dict).

    in dir holds the fourier-delta files; the mean P1D is written in out dir,
    with Log/ and .config_fft1d.ini.
    """

    sections = ["general", "fft1d"]
    accepted_options = {
        "general": accepted_general_options,
        "fft1d": accepted_fft1d_options,
    }
    mandatory_options = {
        "general": mandatory_general_options,
        "fft1d": mandatory_fft1d_options,
    }
    default_config = {
        "general": {
            key: default_config["general"][key]
            for key in accepted_general_options
            if key in default_config["general"]
        },
        "fft1d": default_config["fft1d"],
    }
    output_folders = ["Log"]
    config_file_name = ".config_fft1d.ini"

    def validate(self):
        """Checks the options once per run, before any file is read."""
        validate_fft1d_options(self.dict_params("fft1d"))
