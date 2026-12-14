import pickle
import unittest

from flexneucore.models import model_registry as core_registry
from flexneucore.models.base import BaseModel
from flexneucore.models.colbert.config.config import ColBERTConfig
from flexneucore.models.parade.parade_avg import ParadeAvgRanker
from flexneuart.models import model_registry
from flexneuart.models.base import BaseModel as LegacyBaseModel, ModelSerializer
from flexneuart.models.parade.parade_avg import ParadeAvgRanker as LegacyParadeAvgRanker


class CoreCompatibilityTest(unittest.TestCase):
    def test_public_imports_and_registry(self):
        self.assertIs(LegacyBaseModel, BaseModel)
        self.assertIs(LegacyParadeAvgRanker, ParadeAvgRanker)
        self.assertIs(ModelSerializer("parade_avg").model_class, ParadeAvgRanker)
        self.assertEqual(set(model_registry.registered), set(core_registry.registered))
        for name, model in model_registry.registered.items():
            self.assertIs(model, core_registry.get(name))

    def test_legacy_pickled_class(self):
        # Protocol 0 GLOBAL with the import path stored by legacy checkpoints.
        legacy = b"cflexneuart.models.colbert.config.config\nColBERTConfig\n."
        self.assertIs(pickle.loads(legacy), ColBERTConfig)
