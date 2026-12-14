"""Compatibility imports for flexneucore.models.colbert.tokenization.query_tokenization."""
from flexneucore.models.colbert.tokenization.query_tokenization import *
from flexneuart.models._compat import legacy_getattr

__getattr__ = legacy_getattr(__name__)
