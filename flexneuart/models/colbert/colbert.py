"""Compatibility imports for flexneucore.models.colbert.colbert."""
from flexneucore.models.colbert.colbert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
