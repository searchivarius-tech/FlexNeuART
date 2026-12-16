"""Compatibility imports for flexneucore.models.base_bert_split_max_chunk."""
from flexneucore.models.base_bert_split_max_chunk import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
