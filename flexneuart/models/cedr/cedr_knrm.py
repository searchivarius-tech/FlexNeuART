"""Compatibility imports for flexneucore.models.cedr.cedr_knrm."""
from flexneucore.models.cedr.cedr_knrm import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
