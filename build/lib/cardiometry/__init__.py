import os, sys, logging, configparser
from pydicom import config as pydicom_conf
from typing import Annotated

module_root = sys.modules['cardiometry'].__path__[0]

class ReadOnlyConfigParser(configparser.ConfigParser):
    def set(self, section, option, value=None):
        raise PermissionError('Updates are not allowed – config is read-only.')

config = ReadOnlyConfigParser()
config.read(os.path.join(module_root, 'config.ini'))

OffsetType = tuple[
    Annotated[float, 'endocardial'],
    Annotated[float, 'epicardial'],
]

default_offset: OffsetType = (
    float(config['MAPPING']['OffsetEndo']),
    float(config['MAPPING']['OffsetEpi']),
)

pydicom_conf.settings.reading_validation_mode = (
    getattr(pydicom_conf, config['LOGGING']['DicomValidation'], pydicom_conf.WARN)
)


# ANSI
BOLD_RED = "\x1b[1;31m"
YELLOW = "\x1b[0;33m"
RESET = "\x1b[0m"

class ColorFormatter(logging.Formatter):
    def format(self, record):
        msg = super().format(record)
        if record.levelno >= logging.ERROR:
            return f"{BOLD_RED}{msg}{RESET}"
        if record.levelno == logging.WARNING:
            return f"{YELLOW}{msg}{RESET}"
        return msg

logger = logging.getLogger('cardiometry')
logger.setLevel(config['LOGGING']['Level'])
ch = logging.StreamHandler()
fh = logging.FileHandler('cardiometry.log')
ch.setFormatter(ColorFormatter('%(name)s:%(levelname)s - %(message)s'))
fh.setFormatter(logging.Formatter('%(name)s:%(levelname)s - %(message)s'))
logger.addHandler(ch)
logger.addHandler(fh)

if int(config['DEFAULT']['IgnorePapillaryMuscles']):
    logger.info('Papillary muscles will be ignored by configuration')