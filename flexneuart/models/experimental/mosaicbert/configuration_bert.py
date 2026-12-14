"""Compatibility imports for flexneucore.models.experimental.mosaicbert.configuration_bert."""
from flexneucore.models.experimental.mosaicbert.configuration_bert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
