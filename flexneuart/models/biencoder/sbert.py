"""Compatibility imports for flexneucore.models.biencoder.sbert."""
from flexneucore.models.biencoder.sbert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
