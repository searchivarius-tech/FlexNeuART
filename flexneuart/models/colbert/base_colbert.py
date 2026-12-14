"""Compatibility imports for flexneucore.models.colbert.base_colbert."""
from flexneucore.models.colbert.base_colbert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
