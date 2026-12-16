"""Support explicit imports of private helpers from legacy model modules."""
from importlib import import_module


def legacy_getattr(name):
    core = import_module(name.replace("flexneuart.", "flexneucore.", 1))
    return core.__getattribute__
