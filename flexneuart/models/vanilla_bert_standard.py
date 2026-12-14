"""Compatibility imports for flexneucore.models.vanilla_bert_standard."""
from flexneucore.models.vanilla_bert_standard import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
