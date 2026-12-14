"""Compatibility imports for flexneucore.models.experimental.mosaicbert.mosaicbert."""
from flexneucore.models.experimental.mosaicbert.mosaicbert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
