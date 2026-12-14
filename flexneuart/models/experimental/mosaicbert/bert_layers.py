"""Compatibility imports for flexneucore.models.experimental.mosaicbert.bert_layers."""
from flexneucore.models.experimental.mosaicbert.bert_layers import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
