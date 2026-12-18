import unittest
from unittest.mock import patch

import config
import runtime


class RuntimeTests(unittest.TestCase):
    def test_live_default_registers_web_search_and_knowledge_search(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", "test-deepseek-key"),
            patch.object(config, "SEARCH_BACKEND", "deepseek"),
        ):
            spec = runtime.build_components(False)
        self.assertEqual(spec.mode, "live")
        self.assertFalse(spec.enable_web_search)
        self.assertIn("web_search", spec.registry)
        self.assertIn("knowledge_search", spec.registry)
        self.assertEqual(spec.registry.list_tools(), ["web_search", "knowledge_search"])

    def test_ark_builtin_search_keeps_local_registry_empty(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "SEARCH_BACKEND", "ark"),
        ):
            spec = runtime.build_components(False)
        self.assertEqual(spec.mode, "live")
        self.assertTrue(spec.enable_web_search)
        self.assertEqual(spec.registry.list_tools(), [])


if __name__ == "__main__":
    unittest.main()
