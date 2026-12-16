"""Compatibility imports for flexneucore.models.experimental.ndrm.models_wrapper."""
from flexneucore.models.experimental.ndrm.models_wrapper import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
