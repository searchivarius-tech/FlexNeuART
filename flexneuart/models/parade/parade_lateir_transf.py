"""Compatibility imports for flexneucore.models.parade.parade_lateir_transf."""
from flexneucore.models.parade.parade_lateir_transf import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
