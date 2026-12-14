"""Compatibility imports for flexneucore.models.bert_aggreg_p."""
from flexneucore.models.bert_aggreg_p import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
