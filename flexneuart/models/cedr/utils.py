"""Compatibility imports for flexneucore.models.cedr.utils."""
from flexneucore.models.cedr.utils import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
