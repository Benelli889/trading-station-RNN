#!/usr/bin/python3
from ast import literal_eval
from dataclasses import dataclass, field
import time
from hashlib import new
from pathlib import Path
from typing import Optional, Union, Tuple
from re import compile

from pyzm.ZMLog import str2bool
from yaml import safe_load

SECRETS_REGEX = r"^\b|\s*(\w.*):\s*\"?|\'?({\[\s*(\w.*)\s*\]})\"?|\'?"
SUBVAR_REGEX = r"^\b|\s*(\w.*):\s*\"?|\'?({{\s*(\w.*)\s*}})\"?|\'?"
TSRNN_DEFAULT_CONFIG: dict = safe_load(
    """
    """
)


class Singleton(type):
    """Python implementation of the Singleton pattern, to be used as a metaclass."""

    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


@dataclass()
class GlobalConfig(metaclass=Singleton):
    """Customized dataclass to hold global objects that ZMES utilizes"""

    DEFAULT_CONFIG: dict = field(default_factory=dict)  # hardcoded config values

    
    config: dict = field(default_factory=dict) # object that will hold active config values

    # how long it takes for an animation to be created
    clalculation_seconds: Optional[time.perf_counter] = None
    # return from requesting event data
    api_event_response: Optional[dict] = None

    new: bool = False  # The RNN run status
    event_type: str = ""  # The type of event (START/END)
    extras: dict = field(default_factory=dict)  # Extras

