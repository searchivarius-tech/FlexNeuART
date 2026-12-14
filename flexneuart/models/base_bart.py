"""Compatibility imports for flexneucore.models.base_bart."""
from flexneucore.models.base_bart import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
