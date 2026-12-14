"""Compatibility imports for flexneucore.models.colbert.config.config."""
from flexneucore.models.colbert.config.config import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
