"""Compatibility imports for flexneucore.models.experimental.mores.modeling_bart."""
from flexneucore.models.experimental.mores.modeling_bart import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
