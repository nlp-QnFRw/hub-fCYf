import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
import runtime


def _write_skill(root: Path, name: str = "demo_skill") -> None:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        "description: 演示技能\n"
        "when_to_use: 用户说演示时\n"
        "triggers: 演示,每日新闻\n"
        "version: 1\n"
        "---\n\n"
        "## 步骤\n1. 调用 echo 工具\n",
        encoding="utf-8",
    )


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="runtime-test-")
        self.addCleanup(self.tmp.cleanup)
        self.skills_dir = Path(self.tmp.name) / "skills"
        _write_skill(self.skills_dir)

    def test_live_registers_web_search_and_skill_tools(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", "test-deepseek-key"),
            patch.object(config, "SKILLS_DIR", self.skills_dir),
        ):
            spec = runtime.build_components()
        self.assertEqual(spec.mode, "live")
        self.assertEqual(
            spec.registry.list_tools(),
            ["web_search", "load_skill", "read_skill_file", "run_skill_script"],
        )
        self.assertEqual([s.name for s in spec.skill_registry.list_skills()], ["demo_skill"])
        self.assertEqual(spec.warnings, [])
        self.assertIn("可用技能", spec.skill_registry.index_block())

    def test_missing_deepseek_key_skips_web_search_but_keeps_skills(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", ""),
            patch.object(config, "SKILLS_DIR", self.skills_dir),
        ):
            spec = runtime.build_components()
        self.assertEqual(
            spec.registry.list_tools(),
            ["load_skill", "read_skill_file", "run_skill_script"],
        )
        self.assertTrue(any("web_search" in w for w in spec.warnings))

    def test_missing_ark_key_exits_with_clear_message(self):
        with patch.object(config, "API_KEY", ""):
            with self.assertRaises(SystemExit) as ctx:
                runtime.build_components()
        self.assertIn("API Key", str(ctx.exception))

    def test_enable_skills_false_is_web_search_only_baseline(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", "test-deepseek-key"),
            patch.object(config, "SKILLS_DIR", self.skills_dir),
        ):
            spec = runtime.build_components(enable_skills=False)
        self.assertEqual(spec.registry.list_tools(), ["web_search"])
        self.assertIsNone(spec.skill_registry)

    def test_empty_skills_dir_records_warning(self):
        empty = Path(self.tmp.name) / "empty-skills"
        empty.mkdir()
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", ""),
            patch.object(config, "SKILLS_DIR", empty),
        ):
            spec = runtime.build_components()
        self.assertEqual(spec.skill_registry.list_skills(), [])
        self.assertTrue(any("未找到" in w or "未在" in w for w in spec.warnings))


if __name__ == "__main__":
    unittest.main()
