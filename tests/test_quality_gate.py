from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from release_pipeline import ACTIVE_ALIAS, MODEL_NAME, publish


class QualityGateTests(TestCase):
    def setUp(self):
        self.registry = Mock()
        self.registry.search_model_versions.return_value = []
        self.register_model = self.enterContext(patch("release_pipeline.mlflow.register_model"))
        self.candidate = {"run_id": "test-run", "model_uri": "models:/test-model"}

    def test_blocks_model_below_threshold(self):
        with self.assertRaisesRegex(ValueError, "не прошла порог качества"):
            publish(self.registry, {**self.candidate, "accuracy": 0.79})

        self.register_model.assert_not_called()
        self.registry.set_registered_model_alias.assert_not_called()

    def test_publishes_model_at_threshold(self):
        self.register_model.return_value = SimpleNamespace(version="2")

        result = publish(self.registry, {**self.candidate, "accuracy": 0.80})

        self.assertEqual(result["registry_version"], "2")
        self.register_model.assert_called_once_with(self.candidate["model_uri"], MODEL_NAME)
        self.registry.set_registered_model_alias.assert_called_once_with(MODEL_NAME, ACTIVE_ALIAS, "2")

    def test_reuses_registered_version_on_repeat_release(self):
        self.registry.search_model_versions.return_value = [SimpleNamespace(
            version="1", run_id=self.candidate["run_id"], source=self.candidate["model_uri"],
        )]

        result = publish(self.registry, {**self.candidate, "accuracy": 0.93})

        self.assertEqual(result["registry_version"], "1")
        self.register_model.assert_not_called()
        self.registry.set_registered_model_alias.assert_called_once_with(MODEL_NAME, ACTIVE_ALIAS, "1")
