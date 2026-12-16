"""Compatibility imports for flexneucore.models.experimental.mores.mores_plus."""
from flexneucore.models.experimental.mores.mores_plus import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
