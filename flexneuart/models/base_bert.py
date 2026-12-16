"""Compatibility imports for flexneucore.models.base_bert."""
from flexneucore.models.base_bert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
