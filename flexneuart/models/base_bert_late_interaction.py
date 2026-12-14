"""Compatibility imports for flexneucore.models.base_bert_late_interaction."""
from flexneucore.models.base_bert_late_interaction import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
