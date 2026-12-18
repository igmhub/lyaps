import logging
import os
from configparser import ConfigParser

from lyaps.deltas import _available_weight_definition
from lyaps.fft1d.averaging import _available_weight_methods
from lyaps.fft1d.covariance import _available_covariance_normalizations
from lyaps.fft1d.utils import _available_snr_cut_schemes
from lyaps.fourier import (
    _available_grouping_methods,
    _available_noise_estimators,
    _available_noise_random_generators,
    _available_power_normalisations,
    _available_resolution_correction,
    _available_resolution_correction_options,
)


class ConfigError(Exception):
    """
    Exceptions occurred in class Config
    """


accepted_general_options = [
    "in dir",
    "out dir",
    "overwrite",
    "string search",
    "reading mode",
    "processing mode",
    "delta format",
    "absorber igm",
    "log",
    "log dir",
    "logging level console",
    "logging level file",
    "num processors",
    "grouping output method",
    "run fft1d",
]

mandatory_general_options = [
    "in dir",
    "out dir",
    "overwrite",
]

accepted_delta_options = [
    "fill masked pixels",
    "split forest",
    "zero padding",
    "split in redshift",
    "wavelength weight definition",
    "wavelength observed minimum",
    "wavelength observed maximum",
    "number parts",
    "redshift min split",
    "redshift max split",
    "redshift step split",
    "factor padding",
    "telescop wavelength grid",
    "redshift min padding",
    "redshift max padding",
    "redshift step padding",
    "minimal chunks size",
    "maximal masked pixels",
    "minimum snr",
    "maximal mean resolution",
    "fix number parts",
]

mandatory_delta_options = [
    "fill masked pixels",
    "split forest",
    "zero padding",
    "split in redshift",
]

accepted_fourier_options = [
    "resolution correction method",
    "resolution correction option",
    "noise random generator",
    "random seed",
    "pixelization correction",
    "number noise realization",
    "white noise assumption",
    "rebin diff noise",
    "power normalisation",
]

mandatory_fourier_options = []

# Mean P1D of the Fourier chunks (lyaps.fft1d), the same section when fft1d runs
# alone (lyaps.fft1d.config) or after the Fourier step ('run fft1d').
accepted_fft1d_options = [
    "output file",
    "redshift edge min",
    "redshift edge max",
    "redshift edge step",
    "wavenumber edge min",
    "wavenumber edge max",
    "wavenumber edge step",
    "rebin factor",
    "pixel size",
    "weight method",
    "redshift weights",
    "snr fit output",
    "snr cut scheme",
    "snr cut",
    "skymask file",
    "skymask minimum wavelength",
    "skymask maximum wavelength",
    "skymask wavelength step",
    "velocity units",
    "medians",
    "covariance",
    "bootstrap",
    "number bootstrap",
    "bootstrap average",
    "number bootstrap average",
    "covariance normalization",
    "noise estimator",
    "cross exposure",
    "window",
]

mandatory_fft1d_options = []

accepted_options = {
    "general": accepted_general_options,
    "delta": accepted_delta_options,
    "fourier": accepted_fourier_options,
    "fft1d": accepted_fft1d_options,
}

mandatory_options = {
    "general": mandatory_general_options,
    "delta": mandatory_delta_options,
    "fourier": mandatory_fourier_options,
    "fft1d": mandatory_fft1d_options,
}


default_config = {
    "general": {
        "string search": "delta*.fits*",
        "absorber igm": "LYA",
        "reading mode": "file",
        "processing mode": "file",
        "delta format": "BinTableHDU",
        "log": "run.log",
        "logging level console": "DEBUG",
        "logging level file": "DEBUG",
        "num processors": 1,
        "run fft1d": False,
    },
    "delta": {
        "redshift min split": 2.1,
        "redshift max split": 3.2,
        "redshift step split": 0.2,
        "factor padding": 2,
        "telescop wavelength grid": "desi",
        "redshift min padding": 2.1,
        "redshift max padding": 3.2,
        "redshift step padding": 0.2,
        "fix number parts": False,
    },
    "fourier": {
        "resolution correction method": "matrix",
        "resolution correction option": "mean_kernel",
        "noise random generator": "chunk",
        "random seed": 4,
        "pixelization correction": False,
        "number noise realization": 200,
        "white noise assumption": True,
        "rebin diff noise": False,
        "power normalisation": "mask",
    },
    "fft1d": {
        "redshift edge min": 2.1,
        "redshift edge max": 6.5,
        "redshift edge step": 0.2,
        "rebin factor": 1,
        "pixel size": 0.8,
        "weight method": "no_weights",
        "redshift weights": False,
        "skymask minimum wavelength": 3600.0,
        "skymask maximum wavelength": 9824.0,
        "skymask wavelength step": 0.8,
        "velocity units": False,
        "medians": True,
        "covariance": False,
        "bootstrap": False,
        "number bootstrap": 20,
        "bootstrap average": False,
        "number bootstrap average": 1000,
        "covariance normalization": "neff",
        "noise estimator": "pipeline",
        "cross exposure": False,
        "window": False,
    },
}


def check_options(section, accepted_options, section_name):
    for key in section:
        if key not in accepted_options:
            raise ConfigError(
                f"Unrecognised option in section [{section_name}]."
                f"Found: '{key}'. Accepted options are "
                f"{accepted_options}"
            )


def check_mandatory_options(section, mandatory_options, section_name):
    for key in mandatory_options:
        if key not in section:
            raise ConfigError(
                f"Missing variable '{key}' in section [{section_name}]."
                f"Needed options are "
                f"{mandatory_options}"
            )


def parse_float(input):
    if input == "None":
        return None
    else:
        return float(input)


def parse_int(input):
    if input == "None":
        return None
    else:
        return int(input)


def parse_string(input):
    if input == "None":
        return None
    else:
        return str(input)


def parse_param(input):
    if input == "None":
        return None
    else:
        try:
            return int(input)
        except:
            try:
                return float(input)
            except:
                if input.lower() == "true":
                    return True
                elif input.lower() == "false":
                    return False
                else:
                    return str(input)


def check_value(value, available_values, option_name):
    if value not in available_values:
        raise ConfigError(
            f"Option '{option_name}' should be one of {sorted(available_values)}. "
            f"Found: {value}"
        )


def logging_level(general_section, option_name):
    """Returns the logging level (int) of a level name, e.g. 'debug'."""
    level_name = general_section.getstr(option_name)
    level = getattr(logging, str(level_name).upper(), None)
    if not isinstance(level, int):
        raise ConfigError(
            f"Option '{option_name}' should be a logging level name "
            f"(DEBUG, INFO, WARNING, ERROR, CRITICAL). Found: {level_name}"
        )
    return level


def validate_options(general_dict, delta_dict, fourier_dict):
    """Checks the option values and their combinations once per run, before
    any file is read (the per-forest checks only fire on forests that pass
    the cuts)."""
    check_value(
        general_dict["grouping output method"],
        _available_grouping_methods,
        "grouping output method",
    )
    check_value(
        delta_dict["wavelength weight definition"],
        _available_weight_definition,
        "wavelength weight definition",
    )
    check_value(
        fourier_dict["resolution correction method"],
        _available_resolution_correction,
        "resolution correction method",
    )
    check_value(
        fourier_dict["resolution correction option"],
        _available_resolution_correction_options,
        "resolution correction option",
    )
    check_value(
        fourier_dict["noise random generator"],
        _available_noise_random_generators,
        "noise random generator",
    )
    check_value(
        fourier_dict["power normalisation"],
        _available_power_normalisations,
        "power normalisation",
    )

    number_noise_realization = fourier_dict["number noise realization"]
    if not isinstance(number_noise_realization, int) or number_noise_realization < 1:
        raise ConfigError(
            "Option 'number noise realization' should be an integer >= 1. "
            f"Found: {number_noise_realization}"
        )

    split_forest = delta_dict["split forest"]
    zero_padding = delta_dict["zero padding"]
    if split_forest and zero_padding:
        raise ConfigError(
            "Options 'split forest' and 'zero padding' cannot both be True."
        )
    if zero_padding and fourier_dict["power normalisation"] == "picca":
        raise ConfigError(
            "Option 'power normalisation' picca cannot be used with 'zero padding' True."
        )
    if split_forest and not delta_dict["split in redshift"]:
        if delta_dict["number parts"] is None:
            raise ConfigError(
                "Option 'number parts' is needed when 'split forest' is True "
                "and 'split in redshift' is False."
            )
    if general_dict["grouping output method"] == "redshift":
        if not (zero_padding or (split_forest and delta_dict["split in redshift"])):
            raise ConfigError(
                "Option 'grouping output method' redshift needs 'zero padding' "
                "True, or 'split forest' and 'split in redshift' True."
            )
    if delta_dict["maximal masked pixels"] is not None:
        if not delta_dict["fill masked pixels"]:
            raise ConfigError(
                "Option 'maximal masked pixels' needs 'fill masked pixels' True."
            )
        if zero_padding:
            raise ConfigError(
                "Option 'maximal masked pixels' cannot be set with 'zero padding' True."
            )
    if general_dict["run fft1d"] and general_dict["processing mode"] == "slurm":
        raise ConfigError(
            "Option 'run fft1d' cannot be used with the processing mode slurm "
            "(each task only has its own files): run fft1d alone afterwards."
        )


def validate_fft1d_options(fft1d_dict):
    """Checks the [fft1d] option values and their combinations once per run,
    before any file is read."""
    check_value(fft1d_dict["weight method"], _available_weight_methods, "weight method")
    check_value(
        fft1d_dict["covariance normalization"],
        _available_covariance_normalizations,
        "covariance normalization",
    )
    check_value(
        fft1d_dict["noise estimator"], _available_noise_estimators, "noise estimator"
    )
    if fft1d_dict["snr cut scheme"] is not None:
        check_value(
            fft1d_dict["snr cut scheme"], _available_snr_cut_schemes, "snr cut scheme"
        )
        if fft1d_dict["weight method"] != "no_weights":
            raise ConfigError(
                "Option 'snr cut scheme' cannot be used with a 'weight method' other "
                "than no_weights: a redshift-dependent SNR quality cut with weights is "
                "not tested and should bias the result."
            )
    if fft1d_dict["window"] and fft1d_dict["redshift weights"]:
        raise ConfigError(
            "Option 'window' cannot be used with 'redshift weights' True: the window "
            "matrix is not implemented with redshift weights."
        )
    if fft1d_dict["cross exposure"] and fft1d_dict["noise estimator"] != "pipeline":
        raise ConfigError(
            "Option 'noise estimator' diff is not available with 'cross exposure' True."
        )


def setup_logging(logging_file_name, logging_level_file, logging_level_console):
    """Sets up the 'log' logger of the package: a file and the console."""
    log = logging.getLogger("log")
    log.setLevel(logging.DEBUG)
    # Remove the handlers of a previous Config, so lines are not repeated.
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    filehandler = logging.FileHandler(
        logging_file_name,
        mode="a",
    )
    filehandler.setLevel(logging_level_file)
    fileformatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    filehandler.setFormatter(fileformatter)
    filehandler.propagate = False
    log.addHandler(filehandler)

    consolehandler = logging.StreamHandler()
    consolehandler.setLevel(logging_level_console)
    consoleformatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    consolehandler.setFormatter(consoleformatter)
    log.addHandler(consolehandler)


class Config:
    """Reads and checks a configuration (file path or dict).

    With setup_run=True (default), it also prepares the run: creates the output
    folders, writes .config.ini and sets up the 'log' logger. With
    setup_run=False, it has no side effect; call setup_run() later if needed.

    The class attributes define the configuration; lyaps.fft1d.config changes
    them for fft1d alone.
    """

    sections = ["general", "delta", "fourier", "fft1d"]
    accepted_options = accepted_options
    mandatory_options = mandatory_options
    default_config = default_config
    output_folders = ["FourierDelta"]
    config_file_name = ".config.ini"

    def __init__(self, filename, setup_run=True):

        self.config = ConfigParser(
            allow_no_value=True,
            converters={
                "str": parse_string,
                "int": parse_int,
                "float": parse_float,
                "param": parse_param,
            },
        )
        self.config.optionxform = lambda option: option
        self.config.read_dict(self.default_config)

        if type(filename) is dict:
            self.config.read_dict(filename)
        elif type(filename) is str:
            if os.path.isfile(filename):
                self.config.read(filename)
            else:
                raise ConfigError(f"Config file not found: {filename}")
        else:
            raise ConfigError(
                "Config file should be a dictionary or a string with the "
                "path to the configuration file."
            )

        self.__parse_environ_variables()
        for section_name in self.sections:
            self.__format_section(section_name)
        self.validate()
        self.__setup_io()
        self.__check_logging_options()
        if setup_run:
            self.setup_run()

    def validate(self):
        """Checks the options once per run, before any file is read."""
        validate_options(
            self.dict_params("general"),
            self.dict_params("delta"),
            self.dict_params("fourier"),
        )
        validate_fft1d_options(self.dict_params("fft1d"))

    def setup_run(self):
        """Creates the output folders, writes .config.ini and sets up the
        'log' logger."""
        self.__initialize_folders()
        self.__setup_logging()

    def __format_section(
        self,
        section_name,
    ):
        if section_name not in self.config:
            raise ConfigError(f"Missing section [{section_name}]")
        section = self.config[section_name]
        check_options(section, self.accepted_options[section_name], section_name)
        check_mandatory_options(
            section, self.mandatory_options[section_name], section_name
        )
        setattr(self, f"{section_name}_config", section)

    def __parse_environ_variables(self):
        """Read all variables and replaces the enviroment variables for their
        actual values. This assumes that enviroment variables are only used
        at the beggining of the paths.

        Raise
        -----
        ConfigError if an environ variable was not defined
        """
        for section in self.config:
            for key, value in self.config[section].items():
                if value is not None and value.startswith("$"):
                    pos = value.find("/")
                    if pos == -1:
                        pos = len(value)
                    if os.getenv(value[1:pos]) is None:
                        raise ConfigError(
                            f"In section [{section}], undefined "
                            f"environment variable {value[1:pos]} "
                            "was found"
                        )
                    self.config[section][key] = value.replace(
                        value[:pos], os.getenv(value[1:pos])
                    )

    def __initialize_folders(self):

        if self.task_index != 0:
            # Several tasks share the output folder: only task 0 checks and
            # writes the configuration.
            self.__make_output_folders()
        elif not os.path.exists(f"{self.out_dir}/{self.config_file_name}"):
            os.makedirs(self.out_dir, exist_ok=True)
            self.__make_output_folders()
            self.write_config()
        elif self.overwrite:
            self.__make_output_folders()
            self.write_config()
        else:
            raise ConfigError(
                "Specified folder contains a previous run. "
                "Pass overwrite option in configuration file "
                "in order to ignore the previous run or "
                "change the output path variable to point "
                f"elsewhere. Folder: {self.out_dir}"
            )

    def __make_output_folders(self):
        for folder in self.output_folders:
            os.makedirs(os.path.join(self.out_dir, folder), exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def __setup_io(self):
        self.in_dir = self.config["general"].getstr("in dir")
        self.out_dir = self.config["general"].getstr("out dir")
        self.overwrite = self.config["general"].getboolean("overwrite")
        # Log folder: out dir/Log by default.
        self.log_dir = self.config["general"].getstr("log dir")
        if self.log_dir is None:
            self.log_dir = os.path.join(self.out_dir, "Log")
        self.number_tasks = 1
        self.task_index = 0
        if self.config["general"].getstr("processing mode") == "slurm":
            # One run per Slurm task (srun): the task numbers come from Slurm.
            if "SLURM_NTASKS" not in os.environ or "SLURM_PROCID" not in os.environ:
                raise ConfigError(
                    "The processing mode slurm needs SLURM_NTASKS and SLURM_PROCID: "
                    "launch lyaps with srun."
                )
            self.number_tasks = int(os.environ["SLURM_NTASKS"])
            self.task_index = int(os.environ["SLURM_PROCID"])

    def __check_logging_options(self):
        if "/" in self.config["general"].getstr("log"):
            raise ConfigError(
                "Variable 'log' in section [general] should not incude folders. "
                f"Found: {self.config['general'].getstr('log')}"
            )
        self.logging_level_file = logging_level(
            self.config["general"], "logging level file"
        )
        self.logging_level_console = logging_level(
            self.config["general"], "logging level console"
        )

    def __setup_logging(self):

        logging_file_name = os.path.join(
            self.log_dir,
            self.config["general"].getstr("log"),
        )
        if self.number_tasks > 1:
            # One log per task.
            root, extension = os.path.splitext(logging_file_name)
            logging_file_name = f"{root}-task{self.task_index}{extension}"

        setup_logging(
            logging_file_name, self.logging_level_file, self.logging_level_console
        )

    def write_config(self):
        """This function writes the configuration options for later
        usages. The file is saved under the name config_file_name
        (.config.ini) in the self.out_dir folder
        """
        outname = f"{self.out_dir}/{self.config_file_name}"
        if os.path.exists(outname):
            newname = f"{outname}.{os.path.getmtime(outname)}"
            os.rename(outname, newname)
        with open(outname, "w", encoding="utf-8") as config_file:
            self.config.write(config_file)

    def dict_params(self, section_name):
        dict_param = {}
        for key in self.accepted_options[section_name]:
            param = self.config[section_name].getparam(key)
            dict_param[key] = param
        return dict_param
