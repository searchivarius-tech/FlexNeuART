"""Compatibility imports for flexneucore.models.colbert.config.settings."""
from flexneucore.models.colbert.config.settings import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
