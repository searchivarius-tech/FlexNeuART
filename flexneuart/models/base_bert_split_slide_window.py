"""Compatibility imports for flexneucore.models.base_bert_split_slide_window."""
from flexneucore.models.base_bert_split_slide_window import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
