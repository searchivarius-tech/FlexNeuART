"""Compatibility imports for flexneucore.models.base_t5."""
from flexneucore.models.base_t5 import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
