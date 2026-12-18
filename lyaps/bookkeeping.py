"""Bookkeeping of the P1D analysis variants: picca deltas and lyaps runs.

A delta variant (region, spectra, sky lines, quasar catalogue, DLA and BAL
masks, suffix) has one folder in the base folder:

    <base dir>/<delta folder name>/Delta                       picca deltas
    <base dir>/<delta folder name>/Log                         picca and lyaps logs
    <base dir>/<delta folder name>/picca_delta_extraction.ini  picca configuration
    <base dir>/<delta folder name>/p1d_<run name>              lyaps output (out dir)

The folder name joins the fields with '-', so the labels cannot contain '-'.

process_all(config): from one configuration file ([bookkeeping], optional
[picca <section>] sections, and the lyaps sections [general], [delta],
[fourier], [fft1d] without the folders), writes and runs the picca delta
extraction ('run deltas'), then runs lyaps on its deltas ('run lyaps').
main: command line lyaps-bookkeeping <configuration file>.
"""

import argparse
import os
import subprocess
from configparser import ConfigParser

from lyaps.config import Config as LyapsConfig
from lyaps.config import (
    ConfigError,
    check_mandatory_options,
    check_options,
    parse_param,
)
from lyaps.main import process_all as process_all_lyaps

# Rest-frame wavelength window of each region [Angstrom], as in the DR1 launcher.
REST_FRAME_REGIONS = {
    "lya": (1050.0, 1180.0),
    "SB1": (1270.0, 1380.0),
    "SB2": (1410.0, 1520.0),
}

accepted_bookkeeping_options = [
    "base dir",
    "region",
    "noise estimate",
    "cross exposure",
    "spectra dir",
    "catalog name",
    "catalog file",
    "lines name",
    "lines file",
    "dla name",
    "dla file",
    "bal",
    "suffix",
    "run name",
    "run deltas",
    "run lyaps",
]

mandatory_bookkeeping_options = [
    "base dir",
    "catalog name",
    "run name",
]

default_bookkeeping_config = {
    "region": "lya",
    "noise estimate": "pipeline",
    "cross exposure": False,
    "run deltas": True,
    "run lyaps": True,
}

# picca delta extraction options of the DR1 measurement; [picca <section>]
# sections of the configuration change or add options.
default_picca_config = {
    "general": {
        "overwrite": True,
        "logging level console": "INFO",
        "logging level file": "DEBUG",
    },
    "data": {
        "type": "DesiHealpix",
        "analysis type": "PK 1D",
        "save format": "BinTableHDU",
        "lambda min": 3600.0,
        "lambda max": 7600.0,
        "delta lambda": 0.8,
        "delta lambda rest frame": "2.6666666666666666666666",
        "lambda abs IGM": "LYA",
        "wave solution": "lin",
        "minimal snr pk1d": 1,
        "keep surveys": "main",
    },
    "expected flux": {
        "type": "Dr16ExpectedFlux",
        "iter out prefix": "delta_attributes",
        "num iterations": 7,
        "use constant weight": True,
        "order": 1,
    },
    "corrections": {
        "num corrections": 0,
    },
}

# Options set by the bookkeeping, which the configuration cannot set.
picca_options_from_bookkeeping = {
    "general": ["out dir"],
    "data": [
        "input directory",
        "catalogue",
        "lambda min rest frame",
        "lambda max rest frame",
        "use non-coadded spectra",
        "keep single exposures",
        "delta extraction single exposure",
    ],
}
lyaps_options_from_bookkeeping = {
    "general": ["in dir", "out dir", "log dir", "log"],
    "fft1d": ["noise estimator", "cross exposure"],
}
lyaps_sections = ["general", "delta", "fourier", "fft1d"]

picca_config_file_name = "picca_delta_extraction.ini"


def spectra_name(noise_estimate, cross_exposure):
    """Spectra picca uses for the deltas.

    coadd: pipeline coadds (noise estimate pipeline).
    picca_coadd: exposures coadded by picca, which also gives the difference
        noise (noise estimate diff).
    exposures: single exposures kept (cross exposure, pipeline noise only).
    """
    if noise_estimate not in ["pipeline", "diff"]:
        raise ValueError(
            f"Noise estimate should be pipeline or diff. Found: {noise_estimate}"
        )
    if cross_exposure:
        if noise_estimate == "diff":
            raise ValueError(
                "Noise estimate diff is not available with cross exposure."
            )
        return "exposures"
    if noise_estimate == "diff":
        return "picca_coadd"
    return "coadd"


def delta_folder_name(
    region,
    spectra,
    catalog_name,
    lines_name=None,
    dla_name=None,
    bal=None,
    suffix=None,
):
    """Folder name of a delta variant:
    <region>-<spectra>[-lines_<lines>]-cat_<catalog>[-dla_<dla>][-bal_<bal>][-<suffix>]

    The masks left at None are not in the name.
    """
    if region not in REST_FRAME_REGIONS:
        raise ValueError(
            f"Region should be one of {list(REST_FRAME_REGIONS)}. Found: {region}"
        )
    fields = [region, spectra]
    for key, label in [
        ("lines", lines_name),
        ("cat", catalog_name),
        ("dla", dla_name),
        ("bal", bal),
    ]:
        if label is not None:
            fields.append(f"{key}_{label}")
    if suffix is not None:
        fields.append(suffix)
    for field in fields:
        if "-" in field or "/" in field:
            raise ValueError(
                f"The labels of the folder name cannot contain '-' or '/'. Found: {field}"
            )
    return "-".join(fields)


def delta_path(base_dir, folder_name):
    """picca deltas of a variant."""
    return os.path.join(base_dir, folder_name, "Delta")


def log_path(base_dir, folder_name):
    """Logs of a variant, shared by picca and the lyaps runs."""
    return os.path.join(base_dir, folder_name, "Log")


def p1d_path(base_dir, folder_name, run_name):
    """lyaps output folder (out dir) of a run on the deltas of a variant."""
    return os.path.join(base_dir, folder_name, f"p1d_{run_name}")


def picca_config(
    variant_dir,
    spectra_dir,
    catalog_file,
    region,
    spectra,
    num_processors,
    lines_file=None,
    dla_file=None,
    bal=None,
    picca_options=None,
):
    """picca delta extraction configuration of a variant (dict of sections).

    The DR1 options (default_picca_config), changed or completed by
    picca_options ({section: {option: value}}), then the options of the
    variant: folders, rest-frame window, spectra and masks.
    """
    config = {
        section: dict(options) for section, options in default_picca_config.items()
    }
    config["general"]["num processors"] = num_processors
    for section, options in (picca_options or {}).items():
        for option in options:
            if option in picca_options_from_bookkeeping.get(section, []) or (
                section.startswith("mask")
            ):
                raise ConfigError(
                    f"Option '{option}' of [picca {section}] is set by the "
                    "bookkeeping: change the [bookkeeping] section instead."
                )
        config.setdefault(section, {}).update(options)

    config["general"]["out dir"] = variant_dir
    lambda_min_rest_frame, lambda_max_rest_frame = REST_FRAME_REGIONS[region]
    config["data"]["input directory"] = spectra_dir
    config["data"]["catalogue"] = catalog_file
    config["data"]["lambda min rest frame"] = lambda_min_rest_frame
    config["data"]["lambda max rest frame"] = lambda_max_rest_frame
    config["data"]["use non-coadded spectra"] = spectra != "coadd"
    if spectra == "exposures":
        config["data"]["keep single exposures"] = True
        config["data"]["delta extraction single exposure"] = "indiv"

    masks = []
    if lines_file is not None:
        masks.append(("LinesMask", {"filename": lines_file}))
    if dla_file is not None:
        masks.append(("DlaMask", {"los_id name": "TARGETID", "filename": dla_file}))
    if bal is not None:
        masks.append(
            (
                "BalMask",
                {
                    "los_id name": "TARGETID",
                    "filename": catalog_file,
                    "bal index type": bal,
                },
            )
        )
    config["masks"] = {"num masks": len(masks)}
    for index, (mask_type, _) in enumerate(masks):
        config["masks"][f"type {index}"] = mask_type
    for index, (_, mask_arguments) in enumerate(masks):
        config[f"mask arguments {index}"] = mask_arguments
    return config


def write_picca_config(config, filename):
    """Writes a picca configuration (dict of sections) in an .ini file."""
    parser = ConfigParser()
    parser.optionxform = lambda option: option
    parser.read_dict(config)
    with open(filename, "w", encoding="utf-8") as config_file:
        parser.write(config_file)


def _expand_path(value, option):
    """Path with its environment variables replaced; error if one is undefined."""
    if value is None:
        return None
    expanded = os.path.expandvars(value)
    if "$" in expanded:
        raise ConfigError(
            f"In section [bookkeeping], option '{option}': undefined environment "
            f"variable in {value}"
        )
    return expanded


class Config:
    """Reads and checks a bookkeeping configuration (file path or dict).

    Builds the folders of the variant, the picca configuration and the lyaps
    configuration (a dict for lyaps.config.Config), without side effect.
    """

    def __init__(self, filename):
        parser = ConfigParser()
        parser.optionxform = lambda option: option
        parser.read_dict({"bookkeeping": default_bookkeeping_config})
        if type(filename) is dict:
            parser.read_dict(filename)
        elif type(filename) is str:
            if not os.path.isfile(filename):
                raise ConfigError(f"Config file not found: {filename}")
            parser.read(filename)
        else:
            raise ConfigError(
                "Config file should be a dictionary or a string with the "
                "path to the configuration file."
            )

        for section in parser.sections():
            if section not in ["bookkeeping"] + lyaps_sections and not (
                section.startswith("picca ")
            ):
                raise ConfigError(
                    f"Unrecognised section [{section}]. Accepted sections are "
                    "[bookkeeping], [picca <picca section>], "
                    f"{['[' + name + ']' for name in lyaps_sections]}."
                )
        section = parser["bookkeeping"]
        check_options(section, accepted_bookkeeping_options, "bookkeeping")
        check_mandatory_options(section, mandatory_bookkeeping_options, "bookkeeping")
        params = {key: parse_param(section.get(key)) for key in section}
        for key in [
            "base dir",
            "spectra dir",
            "catalog file",
            "lines file",
            "dla file",
        ]:
            params[key] = _expand_path(params.get(key), key)
        for key in accepted_bookkeeping_options:
            params.setdefault(key, None)
        for key in [
            "catalog name",
            "lines name",
            "dla name",
            "bal",
            "suffix",
            "run name",
        ]:
            if params[key] is not None:
                params[key] = str(params[key])
        self.params = params

        self.spectra = spectra_name(params["noise estimate"], params["cross exposure"])
        self.folder_name = delta_folder_name(
            params["region"],
            self.spectra,
            params["catalog name"],
            lines_name=params["lines name"],
            dla_name=params["dla name"],
            bal=params["bal"],
            suffix=params["suffix"],
        )
        if "/" in params["run name"]:
            raise ConfigError(
                f"Option 'run name' cannot contain '/'. Found: {params['run name']}"
            )
        base_dir = params["base dir"]
        self.variant_dir = os.path.join(base_dir, self.folder_name)
        self.delta_dir = delta_path(base_dir, self.folder_name)
        self.log_dir = log_path(base_dir, self.folder_name)
        self.p1d_dir = p1d_path(base_dir, self.folder_name, params["run name"])

        self.lyaps_config = self.__lyaps_config(parser)
        if params["run lyaps"]:
            # Checks the lyaps options before picca runs.
            LyapsConfig(self.lyaps_config, setup_run=False)

        self.picca_config = None
        if params["run deltas"]:
            self.__check_picca_inputs()
            processing_mode = self.lyaps_config["general"].get("processing mode")
            if params["run lyaps"] and processing_mode == "slurm":
                raise ConfigError(
                    "Option 'run deltas' cannot be used with the processing mode "
                    "slurm (every task would run picca): run the deltas first."
                )
            picca_options = {
                name[len("picca ") :]: dict(parser[name])
                for name in parser.sections()
                if name.startswith("picca ")
            }
            self.picca_config = picca_config(
                self.variant_dir,
                params["spectra dir"],
                params["catalog file"],
                params["region"],
                self.spectra,
                self.lyaps_config["general"].get("num processors", 1),
                lines_file=params["lines file"],
                dla_file=params["dla file"],
                bal=params["bal"],
                picca_options=picca_options,
            )

    def __check_picca_inputs(self):
        """Files picca needs: spectra, catalogue, and the file of each mask."""
        params = self.params
        for key in ["spectra dir", "catalog file"]:
            if params[key] is None:
                raise ConfigError(f"Option '{key}' is needed with 'run deltas' True.")
        for name, file in [("lines name", "lines file"), ("dla name", "dla file")]:
            if (params[name] is None) != (params[file] is None):
                raise ConfigError(
                    f"Options '{name}' and '{file}' should be set together."
                )

    def __lyaps_config(self, parser):
        """lyaps configuration: the lyaps sections, with the folders, the log
        and the noise options of the bookkeeping."""
        config = {
            name: dict(parser[name]) if name in parser else {}
            for name in lyaps_sections
        }
        for section, options in lyaps_options_from_bookkeeping.items():
            for option in options:
                if option in config[section]:
                    raise ConfigError(
                        f"Option '{option}' of [{section}] is set by the "
                        "bookkeeping: remove it."
                    )
        config["general"]["in dir"] = self.delta_dir
        config["general"]["out dir"] = self.p1d_dir
        config["general"]["log dir"] = self.log_dir
        config["general"]["log"] = f"lyaps_{self.params['run name']}.log"
        config["fft1d"]["noise estimator"] = self.params["noise estimate"]
        config["fft1d"]["cross exposure"] = self.params["cross exposure"]
        return config


def process_all(config_filename):
    """Writes and runs the picca delta extraction ('run deltas'), then runs
    lyaps on the deltas of the variant ('run lyaps')."""
    config = Config(config_filename)
    if config.picca_config is not None:
        os.makedirs(config.variant_dir, exist_ok=True)
        picca_config_filename = os.path.join(config.variant_dir, picca_config_file_name)
        write_picca_config(config.picca_config, picca_config_filename)
        try:
            subprocess.run(
                ["picca_delta_extraction.py", picca_config_filename], check=True
            )
        except FileNotFoundError as error:
            raise ConfigError(
                "picca_delta_extraction.py not found: install picca, or set "
                "'run deltas' False to use existing deltas."
            ) from error
    if config.params["run lyaps"]:
        process_all_lyaps(config.lyaps_config)


def main(cmdargs=None):
    """Command line: lyaps-bookkeeping <configuration file>."""
    parser = argparse.ArgumentParser(
        description="picca deltas and lyaps P1D of an analysis variant, in the "
        "folders of the bookkeeping",
    )
    parser.add_argument(
        "config",
        type=str,
        help="bookkeeping configuration file: sections [bookkeeping], optional "
        "[picca <section>], and the lyaps sections without the folders (see "
        "lyaps/example/desi_dr1_bookkeeping.ini)",
    )
    args = parser.parse_args(cmdargs)
    process_all(args.config)
