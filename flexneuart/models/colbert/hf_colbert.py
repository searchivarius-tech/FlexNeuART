"""Compatibility imports for flexneucore.models.colbert.hf_colbert."""
from flexneucore.models.colbert.hf_colbert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
