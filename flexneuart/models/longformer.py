"""Compatibility imports for flexneucore.models.longformer."""
from flexneucore.models.longformer import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
