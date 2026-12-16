"""Compatibility imports for flexneucore.models.colbert.colbert_wrapper."""
from flexneucore.models.colbert.colbert_wrapper import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
