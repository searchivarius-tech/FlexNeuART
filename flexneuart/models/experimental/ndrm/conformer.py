"""Compatibility imports for flexneucore.models.experimental.ndrm.conformer."""
from flexneucore.models.experimental.ndrm.conformer import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
