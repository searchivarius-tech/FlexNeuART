"""Compatibility imports for flexneucore.models.experimental.mosaicbert.flash_attn_triton."""
from flexneucore.models.experimental.mosaicbert.flash_attn_triton import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
