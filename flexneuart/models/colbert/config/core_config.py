"""Compatibility imports for flexneucore.models.colbert.config.core_config."""
from flexneucore.models.colbert.config.core_config import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
