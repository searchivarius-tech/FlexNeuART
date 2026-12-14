"""Compatibility imports for flexneucore.models.parade.parade_avg."""
from flexneucore.models.parade.parade_avg import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
