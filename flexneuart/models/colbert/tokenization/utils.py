"""Compatibility imports for flexneucore.models.colbert.tokenization.utils."""
from flexneucore.models.colbert.tokenization.utils import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
