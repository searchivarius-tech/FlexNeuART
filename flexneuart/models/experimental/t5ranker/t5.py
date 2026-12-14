"""Compatibility imports for flexneucore.models.experimental.t5ranker.t5."""
from flexneucore.models.experimental.t5ranker.t5 import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
