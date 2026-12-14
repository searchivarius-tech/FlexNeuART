"""Compatibility imports for flexneucore.models.parade.parade_max."""
from flexneucore.models.parade.parade_max import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
