"""Compatibility imports for flexneucore.models.cedr.cedr_vanilla_bert."""
from flexneucore.models.cedr.cedr_vanilla_bert import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
