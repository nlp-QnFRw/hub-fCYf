"""技能注册表、三个技能工具与渐进式披露三层契约的单元测试（不访问网络）。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from harness.skills import Skill, SkillError, SkillRegistry
from harness.skill_tools import (
    LoadSkillTool,
    ReadSkillFileTool,
    RunSkillScriptTool,
    SkillScriptError,
)
from harness.tool import ToolRegistry, ToolResult


_UNSET = object()


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def add_skill(
    skills_dir: Path,
    dirname: str,
    *,
    name: object = _UNSET,
    description: object = _UNSET,
    when_to_use: object = _UNSET,
    triggers: object = _UNSET,
    version: object = _UNSET,
    body: str = "正文",
    newline: str = "\n",
    extra_lines: tuple = (),
) -> Path:
    """在 skills_dir/dirname/SKILL.md 写入一个技能，返回 SKILL.md 路径。"""
    skill_dir = skills_dir / dirname
    skill_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for key, value in (
        ("name", name),
        ("description", description),
        ("when_to_use", when_to_use),
        ("triggers", triggers),
        ("version", version),
    ):
        if value is not _UNSET:
            lines.append(f"{key}: {value}")
    lines.extend(extra_lines)
    text = "---" + newline + newline.join(lines) + newline + "---" + newline + body
    path = skill_dir / "SKILL.md"
    path.write_bytes(text.encode("utf-8"))
    return path


def try_symlink(target: Path, link: Path) -> bool:
    """尝试创建文件符号链接；Windows 无权限/不支持时返回 False，测试按可用性跳过该断言。"""
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link)
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False


def try_junction(target: Path, link: Path) -> bool:
    """Windows 目录 junction（mklink /J，通常不需要管理员）；失败或非 Windows 返回 False。"""
    if os.name != "nt":
        return False
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target.resolve())],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return completed.returncode == 0 and link.exists()
    except OSError:
        return False


def remove_junction(link: Path) -> None:
    """清理目录 junction 本身（不递归进目标目录）。"""
    if os.name == "nt" and link.exists():
        subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True)


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.skills_dir = self.root / "skills"
        self.skills_dir.mkdir()


class FrontmatterAndIndexTests(_TempDirTestCase):
    def test_parses_frontmatter_quotes_and_triggers(self) -> None:
        raw_body = "\n\n第一行正文\n第二行正文\n\n"
        path = add_skill(
            self.skills_dir,
            "daily_news",
            name="daily_news",
            description='"每日新闻摘要与简报"',
            when_to_use="'用户想快速了解今天的重要新闻时'",
            triggers='"每日新闻, 新闻简报，今天新闻、新闻; 简报；每日新闻, Daily News, daily news"',
            version='"2.1"',
            body=raw_body,
        )
        reg = SkillRegistry(self.skills_dir)
        skills = reg.list_skills()
        self.assertEqual(len(skills), 1)
        skill = skills[0]
        self.assertIsInstance(skill, Skill)
        self.assertEqual(skill.name, "daily_news")
        self.assertEqual(skill.description, "每日新闻摘要与简报")
        self.assertEqual(skill.when_to_use, "用户想快速了解今天的重要新闻时")
        # 中英文逗号/顿号/分号都切分；strip、去空、去重保序（英文忽略大小写）。
        self.assertEqual(
            skill.triggers,
            ("每日新闻", "新闻简报", "今天新闻", "新闻", "简报", "Daily News"),
        )
        self.assertIsInstance(skill.triggers, tuple)
        self.assertEqual(skill.version, "2.1")
        self.assertEqual(skill.body, raw_body.strip())
        self.assertEqual(skill.path, path)
        self.assertEqual(skill.dir, path.parent)
        self.assertEqual(reg.warnings, [])

        public = skill.to_public_dict()
        self.assertEqual(
            public,
            {
                "name": "daily_news",
                "description": "每日新闻摘要与简报",
                "when_to_use": "用户想快速了解今天的重要新闻时",
                "triggers": ["每日新闻", "新闻简报", "今天新闻", "新闻", "简报", "Daily News"],
                "version": "2.1",
                "chars": len(skill.body),
                "path": "skills/daily_news/SKILL.md",
            },
        )
        self.assertEqual(set(public), {
            "name", "description", "when_to_use", "triggers",
            "version", "chars", "path",
        })

    def test_crlf_frontmatter_and_body_are_normalized(self) -> None:
        add_skill(
            self.skills_dir,
            "crlf_skill",
            name="crlf_skill",
            description="CRLF 技能",
            when_to_use="需要测试 CRLF 时",
            triggers="crlf, 换行",
            version="3",
            body="第一行\r\n第二行\r\n\r\n",
            newline="\r\n",
        )
        reg = SkillRegistry(self.skills_dir)
        skill = reg.get("crlf_skill")
        self.assertIsNotNone(skill)
        assert skill is not None
        self.assertEqual(skill.name, "crlf_skill")
        self.assertEqual(skill.description, "CRLF 技能")
        self.assertEqual(skill.when_to_use, "需要测试 CRLF 时")
        self.assertEqual(skill.triggers, ("crlf", "换行"))
        self.assertEqual(skill.version, "3")
        self.assertEqual(skill.body, "第一行\n第二行")
        self.assertNotIn("\r", skill.body)

    def test_inline_yaml_list_triggers_are_tolerated(self) -> None:
        # 契约是 `triggers: a, b, c`；额外容忍行内 YAML 列表写法，避免内容作者写惯 YAML 时静默失配。
        add_skill(
            self.skills_dir,
            "bracket_skill",
            name="bracket_skill",
            description="行内列表触发词",
            triggers='["每日新闻", "新闻简报", news]',
            body="bracket body",
        )
        reg = SkillRegistry(self.skills_dir)
        skill = reg.get("bracket_skill")
        self.assertIsNotNone(skill)
        assert skill is not None
        self.assertEqual(skill.triggers, ("每日新闻", "新闻简报", "news"))
        self.assertEqual([h["name"] for h in reg.match("看看每日新闻")], ["bracket_skill"])

    def test_block_yaml_list_triggers_are_tolerated(self) -> None:
        raw = (
            "---\n"
            "name: block_skill\n"
            "description: 块列表触发词\n"
            "when_to_use: 测试块列表时\n"
            "triggers:\n"
            "  - 每日新闻\n"
            '  - "新闻简报"\n'
            "  - news\n"
            "version: 1\n"
            "---\n"
            "块列表正文"
        )
        write_text(self.skills_dir / "block_skill" / "SKILL.md", raw)
        reg = SkillRegistry(self.skills_dir)
        skill = reg.get("block_skill")
        self.assertIsNotNone(skill)
        assert skill is not None
        self.assertEqual(skill.triggers, ("每日新闻", "新闻简报", "news"))
        self.assertEqual(skill.version, "1")
        self.assertEqual(skill.body, "块列表正文")

    def test_defaults_and_empty_description_still_usable(self) -> None:
        # 缺省 name=目录名、version="1"；description / when_to_use / triggers 缺省为空也照常可用。
        add_skill(self.skills_dir, "weekly_digest", description="", body="weekly body")
        reg = SkillRegistry(self.skills_dir)
        skill = reg.get("weekly_digest")
        self.assertIsNotNone(skill)
        assert skill is not None
        self.assertEqual(skill.name, "weekly_digest")
        self.assertEqual(skill.description, "")
        self.assertEqual(skill.when_to_use, "")
        self.assertEqual(skill.triggers, ())
        self.assertEqual(skill.version, "1")
        self.assertEqual(skill.body, "weekly body")
        self.assertEqual(reg.load("weekly_digest"), "weekly body")
        self.assertEqual(reg.index_block().splitlines()[1], "- weekly_digest：｜何时用：")

    def test_name_comes_from_frontmatter_and_sorting_is_by_name(self) -> None:
        add_skill(self.skills_dir, "z_folder", name="alpha_skill", description="A", body="A")
        add_skill(self.skills_dir, "a_folder", name="zeta_skill", description="Z", body="Z")
        reg = SkillRegistry(self.skills_dir)
        skills = reg.list_skills()
        self.assertEqual([s.name for s in skills], ["alpha_skill", "zeta_skill"])
        # 按 name 排序，而不是目录名：alpha_skill 在 z_folder 里却排第一。
        self.assertEqual(skills[0].dir.name, "z_folder")
        self.assertEqual(skills[1].dir.name, "a_folder")
        self.assertEqual(skills[0].to_public_dict()["path"], "skills/alpha_skill/SKILL.md")

    def test_bad_directories_are_skipped_with_warnings(self) -> None:
        # 1) 缺 SKILL.md
        write_text(self.skills_dir / "missing_md" / "notes.txt", "no skill file here")
        # 2) 没有 frontmatter
        write_text(self.skills_dir / "no_frontmatter" / "SKILL.md", "# 普通 Markdown\n没有 frontmatter\n")
        # 3) 显式 name 非法（含连字符）
        add_skill(self.skills_dir, "bad_name", name="Bad-Name", description="x")
        # 4) 缺省 name 回退到目录名，但目录名非法（大写）
        add_skill(self.skills_dir, "BadDir", description="x")
        # 5) SKILL.md 不是合法 UTF-8（读取失败）
        write_bytes(
            self.skills_dir / "broken_utf8" / "SKILL.md",
            b"---\nname: broken_utf8\n---\n\xff\xfe\xfa",
        )
        # 6) 重名：按目录名升序先到先得
        add_skill(self.skills_dir, "a_first", name="dup_skill", description="first")
        add_skill(self.skills_dir, "z_second", name="dup_skill", description="second")
        # 7) 合法技能不受影响
        add_skill(
            self.skills_dir,
            "good_skill",
            name="good_skill",
            description="好技能",
            when_to_use="测试跳过坏目录时",
            triggers="good",
            body="GOOD BODY",
        )
        # 顶层散落文件忽略
        write_text(self.skills_dir / "README.txt", "ignore me")

        reg = SkillRegistry(self.skills_dir)
        skills = reg.list_skills()
        self.assertEqual([s.name for s in skills], ["dup_skill", "good_skill"])
        self.assertEqual(reg.get("dup_skill").description, "first")
        self.assertEqual(reg.load("good_skill"), "GOOD BODY")

        warnings = reg.warnings
        self.assertEqual(len(warnings), 6)

        def warned(*needles: str) -> bool:
            return any(all(n in w for n in needles) for w in warnings)

        self.assertTrue(warned("missing_md", "SKILL.md"), warnings)
        self.assertTrue(warned("no_frontmatter", "frontmatter"), warnings)
        self.assertTrue(warned("bad_name", "Bad-Name"), warnings)
        self.assertTrue(warned("BadDir", "非法技能名"), warnings)
        self.assertTrue(warned("broken_utf8"), warnings)
        self.assertTrue(warned("z_second", "dup_skill"), warnings)
        self.assertFalse(any("good_skill" in w for w in warnings), warnings)

    def test_warnings_reset_on_each_scan(self) -> None:
        bad_dir = self.skills_dir / "bad dir"
        add_skill(self.skills_dir, "bad dir", name="Bad Name", description="x")
        reg = SkillRegistry(self.skills_dir)
        self.assertEqual(reg.list_skills(), [])
        self.assertEqual(len(reg.warnings), 1)
        self.assertIn("bad dir", reg.warnings[0])

        # 修好目录后再扫描：warnings 清空、新技能立即可见。
        shutil.rmtree(bad_dir)
        add_skill(self.skills_dir, "good_skill", name="good_skill", description="ok")
        self.assertEqual([s.name for s in reg.list_skills()], ["good_skill"])
        self.assertEqual(reg.warnings, [])

    def test_index_block_and_stats(self) -> None:
        add_skill(
            self.skills_dir,
            "z_weather",
            name="weather",
            description="查询天气预报",
            when_to_use="用户问天气时",
            triggers="天气, weather, TRIGGER_ONLY_TOKEN",
            version="9",
            body="SECRET_BODY_SENTINEL 天气预报正文",
        )
        add_skill(
            self.skills_dir,
            "a_news",
            name="daily_news",
            description="每日新闻摘要",
            when_to_use="用户要今天新闻时",
            triggers="新闻",
            body="SECRET_BODY_SENTINEL 新闻正文",
        )
        reg = SkillRegistry(self.skills_dir)
        block = reg.index_block()
        lines = block.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(
            lines[0],
            "【可用技能】（索引常驻；命中触发词时 harness 会自动加载正文，未命中时模型可调用 load_skill）",
        )
        self.assertEqual(lines[1], "- daily_news：每日新闻摘要｜何时用：用户要今天新闻时")
        self.assertEqual(lines[2], "- weather：查询天气预报｜何时用：用户问天气时")
        # 索引只放 name / description / when_to_use：不含正文、触发词、版本。
        self.assertNotIn("SECRET_BODY_SENTINEL", block)
        self.assertNotIn("TRIGGER_ONLY_TOKEN", block)
        self.assertNotIn("version", block)

        stats = reg.index_stats()
        self.assertEqual(stats, {"count": 2, "names": ["daily_news", "weather"], "chars": len(block)})
        self.assertEqual(set(stats), {"count", "names", "chars"})
        self.assertEqual(reg.index_stats()["chars"], len(reg.index_block()))

    def test_empty_registry_index(self) -> None:
        reg = SkillRegistry(self.skills_dir)
        self.assertEqual(reg.list_skills(), [])
        self.assertEqual(reg.names(), [])
        self.assertEqual(reg.index_block(), "")
        self.assertEqual(reg.index_stats(), {"count": 0, "names": [], "chars": 0})
        self.assertEqual(reg.match("任意问题"), [])
        self.assertEqual(reg.load("missing"), "")
        self.assertEqual(reg.list_files("missing"), [])

    def test_nonexistent_skills_dir_is_empty_with_warning(self) -> None:
        reg = SkillRegistry(self.root / "no_such_dir")
        self.assertEqual(reg.list_skills(), [])
        self.assertEqual(reg.index_block(), "")
        self.assertEqual(reg.index_stats(), {"count": 0, "names": [], "chars": 0})
        self.assertTrue(reg.warnings)
        self.assertIn("no_such_dir", reg.warnings[0])

    def test_hot_reload_add_modify_delete(self) -> None:
        add_skill(self.skills_dir, "a_alpha", name="alpha_skill", description="A", body="旧正文")
        add_skill(self.skills_dir, "b_beta", name="beta_skill", description="B", body="B 正文")
        reg = SkillRegistry(self.skills_dir)
        self.assertEqual(reg.names(), ["alpha_skill", "beta_skill"])
        self.assertEqual(reg.load("alpha_skill"), "旧正文")

        # 修改正文后无需重建注册表，下一次调用即可见。
        add_skill(self.skills_dir, "a_alpha", name="alpha_skill", description="A2", body="新正文")
        self.assertEqual(reg.load("alpha_skill"), "新正文")
        self.assertEqual(reg.get("alpha_skill").description, "A2")

        # 新增技能立即可见。
        add_skill(self.skills_dir, "c_gamma", name="gamma_skill", description="C")
        self.assertEqual(reg.names(), ["alpha_skill", "beta_skill", "gamma_skill"])
        self.assertIn("gamma_skill", reg.index_block())

        # 删除目录后立即消失。
        shutil.rmtree(self.skills_dir / "b_beta")
        self.assertEqual(reg.names(), ["alpha_skill", "gamma_skill"])
        self.assertIsNone(reg.get("beta_skill"))
        self.assertEqual(reg.load("beta_skill"), "")


class MatchTests(_TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        add_skill(
            self.skills_dir, "alpha_news", name="alpha_news", description="A",
            triggers="每日新闻, 新闻简报", body="A 正文",
        )
        add_skill(
            self.skills_dir, "beta_news", name="beta_news", description="B",
            triggers="每日新闻, 晚报", body="B 正文",
        )
        add_skill(
            self.skills_dir, "gamma_weather", name="gamma_weather", description="C",
            triggers="天气, weather, Daily News", body="C 正文",
        )
        add_skill(
            self.skills_dir, "delta_notrigger", name="delta_notrigger", description="D",
            body="D 正文",
        )
        self.reg = SkillRegistry(self.skills_dir)

    def test_multiple_hits_sorted_by_score_desc_then_name(self) -> None:
        hits = self.reg.match("请给我今天的每日新闻和新闻简报")
        self.assertEqual(
            hits,
            [
                {"name": "alpha_news", "score": 2, "matched": ["每日新闻", "新闻简报"]},
                {"name": "beta_news", "score": 1, "matched": ["每日新闻"]},
            ],
        )
        # 同分按 name 升序：只问「每日新闻」时 alpha_news 与 beta_news 各得 1 分。
        tied = self.reg.match("每日新闻")
        self.assertEqual([h["name"] for h in tied], ["alpha_news", "beta_news"])
        self.assertEqual([h["score"] for h in tied], [1, 1])
        self.assertEqual(tied[0]["matched"], ["每日新闻"])
        self.assertEqual(tied[1]["matched"], ["每日新闻"])
        self.assertEqual(set(tied[0]), {"name", "score", "matched"})

    def test_english_match_is_case_insensitive(self) -> None:
        hits = self.reg.match("please send DAILY NEWS today")
        self.assertEqual(hits, [{"name": "gamma_weather", "score": 1, "matched": ["Daily News"]}])
        hits2 = self.reg.match("What's the WEATHER like?")
        self.assertEqual(hits2, [{"name": "gamma_weather", "score": 1, "matched": ["weather"]}])
        # 触发词保留原大小写，命中列表按 triggers 原顺序。
        hits3 = self.reg.match("今天的 WEATHER 如何，daily news 和天气")
        self.assertEqual(
            hits3,
            [{"name": "gamma_weather", "score": 3, "matched": ["天气", "weather", "Daily News"]}],
        )

    def test_no_hit_returns_empty_list(self) -> None:
        self.assertEqual(self.reg.match("帮我写一段 Python 代码"), [])
        self.assertEqual(self.reg.match(""), [])
        self.assertEqual(self.reg.match("   "), [])
        # 没有 triggers 的技能永远不会被命中。
        self.assertEqual(self.reg.match("delta_notrigger"), [])

    def test_threshold(self) -> None:
        question = "请给我今天的每日新闻和新闻简报"
        self.assertEqual(
            [h["name"] for h in self.reg.match(question, threshold=2)],
            ["alpha_news"],
        )
        self.assertEqual(self.reg.match(question, threshold=3), [])
        self.assertEqual(self.reg.match(question, threshold=99), [])
        # threshold <= 0 按 1 处理：至少命中一个触发词才返回。
        self.assertEqual(self.reg.match(question, threshold=0), self.reg.match(question))
        self.assertEqual(self.reg.match(question, threshold=-5), self.reg.match(question))
        self.assertEqual(self.reg.match("无关问题", threshold=0), [])
        self.assertEqual(
            self.reg.match("每日新闻", threshold=0),
            [{"name": "alpha_news", "score": 1, "matched": ["每日新闻"]},
             {"name": "beta_news", "score": 1, "matched": ["每日新闻"]}],
        )


class FilesAndScriptsTests(_TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.reg = SkillRegistry(self.skills_dir)
        self.skill_dir = self.skills_dir / "daily_news"
        add_skill(
            self.skills_dir,
            "daily_news",
            name="daily_news",
            description="每日新闻摘要",
            when_to_use="用户要今天新闻时",
            triggers="每日新闻, news",
            body="DAILY BODY\n第二行",
        )
        self.references = self.skill_dir / "references"
        self.scripts = self.skill_dir / "scripts"
        self.briefing_text = "# 简报格式\n- 标题\n- 要点\n"
        write_text(self.references / "briefing-format.md", self.briefing_text)
        write_text(self.references / "notes" / "extra.txt", "嵌套说明\n")
        (self.references / "empty").mkdir(parents=True, exist_ok=True)
        write_bytes(self.references / "bad_utf8.txt", b"ok-\xff\xfe-end")
        write_text(self.references / "short.txt", "中文")
        write_text(self.references / "fake.py", "print('not a script')\n")
        write_text(self.scripts / "fetch_news.py", "print('news')\n")
        write_text(self.scripts / "sub" / "tool.py", "print('tool')\n")
        write_text(self.scripts / "notes.txt", "not python\n")
        write_text(self.skill_dir / "asset.txt", "not exposed")
        write_text(self.root / "secret.txt", "TOP SECRET OUTSIDE SKILL")
        write_text(self.skills_dir / "outside_skill.txt", "outside skill dir")
        write_text(self.root / "outside_script.py", "print('escaped')\n")

    def test_load_and_get(self) -> None:
        self.assertEqual(self.reg.load("daily_news"), "DAILY BODY\n第二行")
        self.assertEqual(self.reg.load("missing_skill"), "")
        self.assertEqual(self.reg.load(""), "")
        skill = self.reg.get("daily_news")
        self.assertIsInstance(skill, Skill)
        self.assertIsNone(self.reg.get("missing_skill"))
        self.assertEqual(self.reg.names(), ["daily_news"])

    def test_list_files(self) -> None:
        self.assertEqual(
            self.reg.list_files("daily_news"),
            [
                "references/bad_utf8.txt",
                "references/briefing-format.md",
                "references/fake.py",
                "references/notes/extra.txt",
                "references/short.txt",
                "scripts/fetch_news.py",
                "scripts/notes.txt",
                "scripts/sub/tool.py",
            ],
        )
        # 不含 SKILL.md、技能根目录文件、空目录、技能目录外的文件。
        files = self.reg.list_files("daily_news")
        self.assertNotIn("SKILL.md", files)
        self.assertNotIn("asset.txt", files)
        self.assertNotIn("references/empty", files)
        self.assertFalse(any(f.startswith("/") or ":" in f or "\\" in f for f in files))
        self.assertEqual(self.reg.list_files("missing_skill"), [])
        self.assertEqual(self.reg.list_files(""), [])

    def test_list_files_excludes_escaping_symlink(self) -> None:
        link = self.references / "escape.md"
        if not try_symlink(self.root / "secret.txt", link):
            self.skipTest("当前环境不允许创建符号链接")
        files = self.reg.list_files("daily_news")
        self.assertNotIn("references/escape.md", files)

    def test_directory_junction_escape_is_blocked_everywhere(self) -> None:
        # Windows 上普通用户可建 junction；即使没有 symlink 权限也能验证逃逸目录被拦住。
        outside_dir = self.root / "outside_dir"
        write_text(outside_dir / "secret.md", "JUNCTION SECRET")
        write_text(outside_dir / "evil.py", "print('EVIL')\n")
        ref_link = self.references / "escape_dir"
        if not try_junction(outside_dir, ref_link):
            self.skipTest("当前环境无法创建目录 junction（非 Windows 或权限不足）")
        self.addCleanup(remove_junction, ref_link)
        script_link = self.scripts / "escape_scripts"
        self.assertTrue(try_junction(outside_dir, script_link))
        self.addCleanup(remove_junction, script_link)

        # 逃逸目录下的文件名不能被 list_files 泄露，也不能被读取/执行。
        files = self.reg.list_files("daily_news")
        self.assertFalse(any("escape_dir" in f for f in files), files)
        self.assertFalse(any("escape_scripts" in f for f in files), files)
        self.assertEqual(len(files), 8)
        with self.assertRaises(SkillError) as cm:
            self.reg.read_file("daily_news", "references/escape_dir/secret.md")
        self.assertIn("越界", str(cm.exception))
        with self.assertRaises(SkillError):
            self.reg.read_file("daily_news", "scripts/escape_scripts/evil.py")
        with self.assertRaises(SkillError) as cm2:
            self.reg.resolve_script("daily_news", "escape_scripts/evil.py")
        self.assertIn("越界", str(cm2.exception))

    def test_read_file_success_and_raw_text_preserved(self) -> None:
        self.assertEqual(
            self.reg.read_file("daily_news", "references/briefing-format.md"),
            self.briefing_text,
        )
        self.assertEqual(
            self.reg.read_file("daily_news", "references/notes/extra.txt"),
            "嵌套说明\n",
        )
        self.assertEqual(
            self.reg.read_file("daily_news", "scripts/fetch_news.py"),
            "print('news')\n",
        )
        # Windows 风格反斜杠也能识别为路径分隔符。
        self.assertEqual(
            self.reg.read_file("daily_news", "references\\notes\\extra.txt"),
            "嵌套说明\n",
        )

    def test_read_file_replaces_invalid_utf8(self) -> None:
        text = self.reg.read_file("daily_news", "references/bad_utf8.txt")
        self.assertTrue(text.startswith("ok-"))
        self.assertTrue(text.endswith("-end"))
        self.assertIn("\ufffd", text)

    def test_read_file_max_bytes_is_bytes_and_inclusive(self) -> None:
        size = len(self.briefing_text.encode("utf-8"))
        self.assertEqual(
            self.reg.read_file("daily_news", "references/briefing-format.md", max_bytes=size),
            self.briefing_text,
        )
        with self.assertRaises(SkillError) as cm:
            self.reg.read_file("daily_news", "references/briefing-format.md", max_bytes=size - 1)
        self.assertIn("过大", str(cm.exception))
        # "中文" 只有 2 个字符但占 6 字节：上限按字节算。
        self.assertEqual(self.reg.read_file("daily_news", "references/short.txt", max_bytes=6), "中文")
        with self.assertRaises(SkillError):
            self.reg.read_file("daily_news", "references/short.txt", max_bytes=5)

    def test_read_file_rejects_traversal_and_outside_paths(self) -> None:
        bad_paths = [
            "../secret.txt",
            "references/../secret.txt",
            "references/../SKILL.md",
            "references/notes/../../SKILL.md",
            "references\\..\\..\\secret.txt",
            "references/../../outside_script.py",
            "..",
            ".",
            "",
            "   ",
            # 允许目录之外（SKILL.md / 根目录文件）
            "SKILL.md",
            "asset.txt",
            "outside_skill.txt",
            # 允许目录本身 / 目录不存在 / 文件不存在
            "references",
            "scripts",
            "references/notes",
            "references/missing.md",
            # 绝对路径、盘符、盘符相对、UNC、POSIX 根
            str((self.skill_dir / "references" / "briefing-format.md").resolve()),
            str(self.root / "secret.txt"),
            "/etc/passwd",
            "C:/Windows/win.ini",
            "C:references/briefing-format.md",
            "\\\\server\\share\\file.md",
            "references/briefing-format.md:stream",
        ]
        for bad in bad_paths:
            with self.subTest(path=bad):
                with self.assertRaises(SkillError):
                    self.reg.read_file("daily_news", bad)

    def test_read_file_unknown_skill_and_missing_file_errors(self) -> None:
        with self.assertRaises(SkillError) as cm:
            self.reg.read_file("missing_skill", "references/briefing-format.md")
        self.assertIn("missing_skill", str(cm.exception))
        self.assertIn("daily_news", str(cm.exception))
        with self.assertRaises(SkillError) as cm2:
            self.reg.read_file("daily_news", "references/missing.md")
        self.assertIn("不存在", str(cm2.exception))
        self.assertIsInstance(cm2.exception, ValueError)

    def test_read_file_rejects_escaping_symlink(self) -> None:
        link = self.references / "escape.md"
        if not try_symlink(self.root / "secret.txt", link):
            self.skipTest("当前环境不允许创建符号链接")
        with self.assertRaises(SkillError) as cm:
            self.reg.read_file("daily_news", "references/escape.md")
        self.assertIn("越界", str(cm.exception))
        # 指向技能内其他目录（SKILL.md）的链接同样不允许通过 references/ 读取。
        internal = self.references / "to_skill.py"
        if try_symlink(self.skill_dir / "asset.txt", internal):
            with self.assertRaises(SkillError):
                self.reg.read_file("daily_news", "references/to_skill.py")

    def test_resolve_script_success(self) -> None:
        path = self.reg.resolve_script("daily_news", "fetch_news.py")
        self.assertIsInstance(path, Path)
        self.assertEqual(path, (self.scripts / "fetch_news.py").resolve())
        self.assertTrue(path.is_file())
        self.assertEqual(path.suffix, ".py")
        self.assertEqual(
            self.reg.resolve_script("daily_news", "sub/tool.py"),
            (self.scripts / "sub" / "tool.py").resolve(),
        )
        # 容错：允许带 scripts/ 前缀或 Windows 反斜杠。
        self.assertEqual(
            self.reg.resolve_script("daily_news", "scripts/fetch_news.py"),
            (self.scripts / "fetch_news.py").resolve(),
        )
        self.assertEqual(
            self.reg.resolve_script("daily_news", "scripts\\fetch_news.py"),
            (self.scripts / "fetch_news.py").resolve(),
        )

    def test_resolve_script_rejects_escape_and_non_python(self) -> None:
        bad_scripts = [
            "../SKILL.md",
            "../outside_script.py",
            "../../outside_script.py",
            "sub/../../outside_script.py",
            "..\\outside_script.py",
            str((self.scripts / "fetch_news.py").resolve()),
            "/tmp/evil.py",
            "C:/Windows/evil.py",
            "C:evil.py",
            "\\\\server\\share\\evil.py",
            "fetch_news.txt",
            "notes.txt",
            "references/fake.py",
            "missing.py",
            "sub",
            "scripts",
            "",
            "   ",
            "fetch_news.py\n",
            "fetch_news.py:stream",
        ]
        for bad in bad_scripts:
            with self.subTest(script=bad):
                with self.assertRaises(SkillError):
                    self.reg.resolve_script("daily_news", bad)
        with self.assertRaises(SkillError) as cm:
            self.reg.resolve_script("missing_skill", "fetch_news.py")
        self.assertIn("missing_skill", str(cm.exception))
        with self.assertRaises(SkillError) as cm2:
            self.reg.resolve_script("daily_news", "missing.py")
        self.assertIn("不存在", str(cm2.exception))

    def test_resolve_script_rejects_symlink_escape_and_symlink_to_non_py(self) -> None:
        escape = self.scripts / "escape.py"
        if try_symlink(self.root / "outside_script.py", escape):
            with self.assertRaises(SkillError) as cm:
                self.reg.resolve_script("daily_news", "escape.py")
            self.assertIn("越界", str(cm.exception))
            self.assertNotIn("scripts/escape.py", self.reg.list_files("daily_news"))
        # 链接名是 .py 但目标不是 .py：resolve 后仍拒绝。
        alias = self.scripts / "alias.py"
        if try_symlink(self.scripts / "notes.txt", alias):
            with self.assertRaises(SkillError):
                self.reg.resolve_script("daily_news", "alias.py")
        # 链接指向 scripts/ 内的合法 .py：允许（没有逃逸）。
        good_alias = self.scripts / "good_alias.py"
        if try_symlink(self.scripts / "fetch_news.py", good_alias):
            self.assertEqual(
                self.reg.resolve_script("daily_news", "good_alias.py"),
                (self.scripts / "fetch_news.py").resolve(),
            )


ECHO_SCRIPT = "\n".join(
    [
        "import json, os, sys",
        "print(json.dumps({'cwd': os.getcwd(), 'args': sys.argv[1:]}, ensure_ascii=False))",
    ]
)
FAIL_SCRIPT = "\n".join(
    [
        "import sys",
        "sys.stdout.write('OUT_HEAD_MARK' + 'o' * 3000 + 'OUT_TAIL_MARK')",
        "sys.stderr.write('ERR_HEAD_MARK' + 'e' * 5000 + 'ERR_TAIL_MARK')",
        "sys.exit(3)",
    ]
)
FAIL_QUIET_SCRIPT = "\n".join(
    [
        "import sys",
        "sys.stderr.write('only-stderr-here')",
        "sys.exit(2)",
    ]
)
SLEEP_SCRIPT = "\n".join(
    [
        "import sys, time",
        "print('sleep-stdout-started', flush=True)",
        "print('sleep-stderr-started', file=sys.stderr, flush=True)",
        "time.sleep(2)",
    ]
)
NOISY_SCRIPT = "import sys\nsys.stdout.write('0123456789' * 500)\n"
EMPTY_SCRIPT = "pass\n"
WRITE_CWD_SCRIPT = "\n".join(
    [
        "from pathlib import Path",
        "Path('generated_by_skill.txt').write_text('from skill script', encoding='utf-8')",
        "print('wrote file')",
    ]
)


class ToolTests(_TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.project_dir = self.root / "project"
        self.project_dir.mkdir()
        self.registry = SkillRegistry(self.skills_dir)
        self.daily_body = (
            "第一步：读 references/briefing-format.md\n"
            "第二步：运行 scripts/fetch_news.py"
        )
        add_skill(
            self.skills_dir,
            "daily_news",
            name="daily_news",
            description="每日新闻摘要",
            when_to_use="用户要今天新闻时",
            triggers="每日新闻, news",
            version="1.0",
            body=self.daily_body,
        )
        self.briefing_text = "# 简报格式\n- 标题\n- 要点\n"
        write_text(
            self.skills_dir / "daily_news" / "references" / "briefing-format.md",
            self.briefing_text,
        )
        add_skill(
            self.skills_dir,
            "runner",
            name="runner",
            description="脚本测试技能",
            when_to_use="测试脚本运行时",
            triggers="run_script",
            body="运行 scripts/echo.py 等测试脚本。",
        )
        scripts = self.skills_dir / "runner" / "scripts"
        write_text(scripts / "echo.py", ECHO_SCRIPT)
        write_text(scripts / "fail.py", FAIL_SCRIPT)
        write_text(scripts / "fail_quiet.py", FAIL_QUIET_SCRIPT)
        write_text(scripts / "sleep.py", SLEEP_SCRIPT)
        write_text(scripts / "noisy.py", NOISY_SCRIPT)
        write_text(scripts / "empty.py", EMPTY_SCRIPT)
        write_text(scripts / "write_cwd.py", WRITE_CWD_SCRIPT)
        write_text(scripts / "notes.txt", "not python\n")

    # ---------- LoadSkillTool ----------

    def test_tool_schemas_and_registration(self) -> None:
        load_tool = LoadSkillTool(self.registry)
        read_tool = ReadSkillFileTool(self.registry)
        run_tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)

        self.assertEqual(load_tool.name, "load_skill")
        self.assertIn("索引", load_tool.description)
        self.assertIn("不要重复加载", load_tool.description)
        load_schema = load_tool.parameters
        self.assertEqual(load_schema["type"], "object")
        self.assertEqual(load_schema["required"], ["name"])
        self.assertEqual(list(load_schema["properties"]), ["name"])
        self.assertEqual(
            load_schema["properties"]["name"]["enum"], ["daily_news", "runner"]
        )
        self.assertEqual(load_schema["properties"]["name"]["type"], "string")
        self.assertEqual(load_tool.to_schema()["function"]["name"], "load_skill")

        self.assertEqual(read_tool.name, "read_skill_file")
        self.assertIn("references", read_tool.description)
        self.assertIn("scripts", read_tool.description)
        read_schema = read_tool.parameters
        self.assertEqual(read_schema["required"], ["name", "path"])
        self.assertEqual(set(read_schema["properties"]), {"name", "path"})
        self.assertEqual(read_tool.to_schema()["function"]["name"], "read_skill_file")

        self.assertEqual(run_tool.name, "run_skill_script")
        run_schema = run_tool.parameters
        self.assertEqual(run_schema["required"], ["name", "script"])
        self.assertEqual(set(run_schema["properties"]), {"name", "script", "args"})
        args_schema = run_schema["properties"]["args"]
        self.assertEqual(args_schema["type"], "array")
        self.assertEqual(args_schema["items"], {"type": "string"})
        self.assertIn("scripts/", run_tool.description)
        self.assertIn("Python", run_tool.description)
        self.assertIn("args", run_tool.description)
        self.assertIn("180", run_tool.description)
        self.assertIn("项目根目录", run_tool.description)
        self.assertEqual(run_tool.to_schema()["function"]["name"], "run_skill_script")
        self.assertIn("0.5", RunSkillScriptTool(self.registry, timeout=0.5).description)

        # 三个工具可以直接注册进 ToolRegistry（不重复、不冲突）。
        tool_registry = ToolRegistry()
        tool_registry.register(LoadSkillTool(self.registry))
        tool_registry.register(ReadSkillFileTool(self.registry))
        tool_registry.register(RunSkillScriptTool(self.registry))
        self.assertEqual(
            tool_registry.list_tools(),
            ["load_skill", "read_skill_file", "run_skill_script"],
        )
        schemas = {item["function"]["name"]: item for item in tool_registry.get_schemas()}
        self.assertEqual(set(schemas), {"load_skill", "read_skill_file", "run_skill_script"})
        json.dumps([tool.parameters for tool in (load_tool, read_tool, run_tool)], ensure_ascii=False)

    def test_load_skill_parameters_enum_is_dynamic_and_omitted_when_empty(self) -> None:
        tool = LoadSkillTool(self.registry)
        self.assertEqual(tool.parameters["properties"]["name"]["enum"], ["daily_news", "runner"])
        add_skill(self.skills_dir, "z_extra", name="zeta_skill", description="Z")
        self.assertEqual(
            tool.parameters["properties"]["name"]["enum"],
            ["daily_news", "runner", "zeta_skill"],
        )
        empty_tool = LoadSkillTool(SkillRegistry(self.root / "empty_skills"))
        name_schema = empty_tool.parameters["properties"]["name"]
        self.assertNotIn("enum", name_schema)
        self.assertEqual(name_schema["type"], "string")
        self.assertEqual(empty_tool.parameters["required"], ["name"])
        self.assertEqual(empty_tool.to_schema()["function"]["parameters"]["properties"]["name"], name_schema)

    def test_load_skill_tool_success_content_and_data(self) -> None:
        tool = LoadSkillTool(self.registry)
        result = tool.run("daily_news")
        self.assertIsInstance(result, ToolResult)
        expected = "\n".join(
            [
                "【技能正文：daily_news】",
                self.daily_body,
                "",
                "【技能目录】skills/daily_news/",
                "- SKILL.md（正文，已加载）",
                "- references/briefing-format.md",
                '需要参考文件用 read_skill_file(name="daily_news", path="...")；'
                '需要运行脚本用 run_skill_script(name="daily_news", script="...", args=[...])。',
            ]
        )
        self.assertEqual(result.content, expected)
        self.assertEqual(
            result.data,
            {
                "skill": "daily_news",
                "body_chars": len(self.daily_body),
                "body": self.daily_body,
                "files": ["references/briefing-format.md"],
                "path": "skills/daily_news/SKILL.md",
            },
        )
        self.assertEqual(set(result.data), {"skill", "body_chars", "body", "files", "path"})
        json.dumps(result.data, ensure_ascii=False)

        # 走基类 execute 也得到同样结果。
        via_execute = tool.execute({"name": "daily_news"})
        self.assertEqual(via_execute.content, expected)
        self.assertEqual(via_execute.data, result.data)

    def test_load_skill_tool_lists_all_third_layer_files(self) -> None:
        tool = LoadSkillTool(self.registry)
        result = tool.run("runner")
        self.assertIn("【技能目录】skills/runner/", result.content)
        self.assertEqual(
            result.data["files"],
            [
                "scripts/echo.py",
                "scripts/empty.py",
                "scripts/fail.py",
                "scripts/fail_quiet.py",
                "scripts/noisy.py",
                "scripts/notes.txt",
                "scripts/sleep.py",
                "scripts/write_cwd.py",
            ],
        )
        for relative in result.data["files"]:
            self.assertIn(f"\n- {relative}", result.content)
        self.assertIn("- SKILL.md（正文，已加载）", result.content)
        self.assertNotIn("scripts/echo.py 的源码", result.content)

    def test_load_skill_tool_without_files(self) -> None:
        add_skill(self.skills_dir, "plain_skill", name="plain_skill", description="无文件", body="只有正文")
        tool = LoadSkillTool(self.registry)
        result = tool.run("plain_skill")
        self.assertEqual(
            result.content,
            "\n".join(
                [
                    "【技能正文：plain_skill】",
                    "只有正文",
                    "",
                    "【技能目录】skills/plain_skill/",
                    "- SKILL.md（正文，已加载）",
                    '需要参考文件用 read_skill_file(name="plain_skill", path="...")；'
                    '需要运行脚本用 run_skill_script(name="plain_skill", script="...", args=[...])。',
                ]
            ),
        )
        self.assertEqual(result.data["files"], [])
        self.assertEqual(result.data["body_chars"], 4)

    def test_load_skill_tool_missing_raises_with_available_names(self) -> None:
        tool = LoadSkillTool(self.registry)
        with self.assertRaises(SkillError) as cm:
            tool.run("missing_skill")
        message = str(cm.exception)
        self.assertIn("missing_skill", message)
        self.assertIn("daily_news", message)
        self.assertIn("runner", message)
        self.assertIsInstance(cm.exception, ValueError)
        # 空注册表也能给出可读错误。
        empty_tool = LoadSkillTool(SkillRegistry(self.root / "empty_skills"))
        with self.assertRaises(SkillError) as cm2:
            empty_tool.run("missing_skill")
        self.assertIn("missing_skill", str(cm2.exception))

    # ---------- ReadSkillFileTool ----------

    def test_read_skill_file_tool_success(self) -> None:
        tool = ReadSkillFileTool(self.registry)
        result = tool.run("daily_news", "references/briefing-format.md")
        self.assertIsInstance(result, ToolResult)
        self.assertEqual(
            result.content,
            f"【技能文件：daily_news/references/briefing-format.md】\n{self.briefing_text}",
        )
        self.assertEqual(
            result.data,
            {
                "skill": "daily_news",
                "path": "references/briefing-format.md",
                "chars": len(self.briefing_text),
            },
        )
        self.assertEqual(set(result.data), {"skill", "path", "chars"})
        json.dumps(result.data, ensure_ascii=False)

        via_execute = tool.execute({"name": "daily_news", "path": "references/briefing-format.md"})
        self.assertEqual(via_execute.content, result.content)
        self.assertEqual(via_execute.data, result.data)

        script_text = "print('news')\n"
        write_text(self.skills_dir / "runner" / "scripts" / "text.txt", script_text)
        script_result = tool.run("runner", "scripts/text.txt")
        self.assertEqual(script_result.content, f"【技能文件：runner/scripts/text.txt】\n{script_text}")
        self.assertEqual(script_result.data["chars"], len(script_text))

    def test_read_skill_file_tool_errors_bubble_as_skill_error(self) -> None:
        tool = ReadSkillFileTool(self.registry)
        for bad in ["../SKILL.md", "SKILL.md", "references/missing.md", "C:/Windows/win.ini", ""]:
            with self.subTest(path=bad):
                with self.assertRaises(SkillError):
                    tool.run("daily_news", bad)
        with self.assertRaises(SkillError) as cm:
            tool.run("missing_skill", "references/briefing-format.md")
        self.assertIn("missing_skill", str(cm.exception))

    # ---------- RunSkillScriptTool ----------

    def test_run_script_success_stdout_args_cwd(self) -> None:
        tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        args = ["hello world", "--flag=1", "中文", "a b; echo hacked", ""]
        result = tool.run("runner", "echo.py", args=args)
        self.assertIsInstance(result, ToolResult)
        payload = json.loads(result.content)
        self.assertEqual(payload["args"], args)
        self.assertEqual(Path(payload["cwd"]).resolve(), self.project_dir.resolve())
        self.assertEqual(result.data["skill"], "runner")
        self.assertEqual(result.data["script"], "echo.py")
        self.assertEqual(result.data["args"], args)
        self.assertEqual(result.data["exit_code"], 0)
        self.assertEqual(result.data["stdout_chars"], len(result.content))
        self.assertFalse(result.data["truncated"])
        self.assertIsInstance(result.data["duration_ms"], int)
        self.assertGreaterEqual(result.data["duration_ms"], 0)
        self.assertEqual(
            set(result.data),
            {"skill", "script", "args", "exit_code", "duration_ms", "stdout_chars", "truncated"},
        )
        json.dumps(result.data, ensure_ascii=False)

        via_execute = tool.execute({"name": "runner", "script": "echo.py", "args": ["x", "y"]})
        self.assertEqual(json.loads(via_execute.content)["args"], ["x", "y"])

    def test_run_script_default_cwd_and_args(self) -> None:
        # 不传 project_root 时 cwd 默认为 registry.skills_dir.parent（week11 根 / 临时根）。
        tool = RunSkillScriptTool(self.registry)
        result = tool.run("runner", "echo.py")
        payload = json.loads(result.content)
        self.assertEqual(payload["args"], [])
        self.assertEqual(Path(payload["cwd"]).resolve(), self.skills_dir.parent.resolve())
        self.assertEqual(result.data["args"], [])
        self.assertEqual(result.data["exit_code"], 0)

        result_none = tool.run("runner", "echo.py", args=None)
        self.assertEqual(json.loads(result_none.content)["args"], [])
        self.assertEqual(result_none.data["args"], [])

        # project_root 覆盖生效：脚本在当前目录生成的文件落在 project_root。
        tool_project = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        wrote = tool_project.run("runner", "write_cwd.py")
        self.assertEqual(wrote.data["exit_code"], 0)
        generated = self.project_dir / "generated_by_skill.txt"
        self.assertTrue(generated.is_file())
        self.assertEqual(generated.read_text(encoding="utf-8"), "from skill script")
        self.assertFalse((self.root / "generated_by_skill.txt").exists())

    def test_run_script_rejects_invalid_args(self) -> None:
        tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        for bad in ["a b", "hello", ("a",), ["ok", 1], [None], {"a": "b"}, 3]:
            with self.subTest(args=bad):
                with self.assertRaises(ValueError):
                    tool.run("runner", "echo.py", args=bad)
        # 确保非法 args 没有被当成命令行执行：没有产生生成文件。
        with self.assertRaises(ValueError):
            tool.run("runner", "write_cwd.py", args="ignored")
        self.assertFalse((self.project_dir / "generated_by_skill.txt").exists())

    def test_run_script_failure_includes_exit_code_and_tails(self) -> None:
        tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        with self.assertRaises(SkillScriptError) as cm:
            tool.run("runner", "fail.py", args=["x"])
        exc = cm.exception
        self.assertIsInstance(exc, RuntimeError)
        self.assertTrue(issubclass(SkillScriptError, RuntimeError))
        message = str(exc)
        self.assertIn("fail.py", message)
        self.assertIn("3", message)
        # stderr 尾部 ~1200 字：保留尾部、丢掉开头；stdout 尾部 ~600 字同理。
        self.assertIn("ERR_TAIL_MARK", message)
        self.assertNotIn("ERR_HEAD_MARK", message)
        self.assertIn("OUT_TAIL_MARK", message)
        self.assertNotIn("OUT_HEAD_MARK", message)
        self.assertLess(len(message), 2600)

        with self.assertRaises(SkillScriptError) as cm2:
            tool.run("runner", "fail_quiet.py")
        message2 = str(cm2.exception)
        self.assertIn("fail_quiet.py", message2)
        self.assertIn("2", message2)
        self.assertIn("only-stderr-here", message2)
        self.assertNotIn("stdout 尾部", message2)

    def test_run_script_timeout(self) -> None:
        tool = RunSkillScriptTool(self.registry, timeout=0.5, project_root=self.project_dir)
        started = time.perf_counter()
        with self.assertRaises(SkillScriptError) as cm:
            tool.run("runner", "sleep.py")
        elapsed = time.perf_counter() - started
        message = str(cm.exception)
        self.assertIn("0.5", message)
        self.assertIn("sleep.py", message)
        self.assertIn("超时", message)
        self.assertIn("sleep-stderr-started", message)
        self.assertIn("sleep-stdout-started", message)
        # 0.5s 就应终止，而不是等脚本 sleep 完 2s。
        self.assertLess(elapsed, 1.9)
        self.assertGreaterEqual(elapsed, 0.4)

    def test_run_script_output_truncation_keeps_head_and_reports_total(self) -> None:
        raw = "0123456789" * 500
        self.assertEqual(len(raw), 5000)
        tool = RunSkillScriptTool(
            self.registry, max_output_chars=120, project_root=self.project_dir
        )
        result = tool.run("runner", "noisy.py")
        self.assertTrue(result.data["truncated"])
        self.assertEqual(result.data["stdout_chars"], 5000)
        self.assertEqual(result.data["exit_code"], 0)
        self.assertTrue(result.content.startswith(raw[:120]))
        # 保留的是开头：第 121 个字符之后的内容不进入 content。
        self.assertNotIn(raw[:121], result.content)
        self.assertIn("截断", result.content)
        self.assertIn("120", result.content)
        self.assertIn("5000", result.content)
        self.assertLess(len(result.content), 400)

        # 恰好等于上限：不截断，原样返回。
        exact = RunSkillScriptTool(
            self.registry, max_output_chars=5000, project_root=self.project_dir
        )
        result_exact = exact.run("runner", "noisy.py")
        self.assertFalse(result_exact.data["truncated"])
        self.assertEqual(result_exact.content, raw)
        self.assertEqual(result_exact.data["stdout_chars"], 5000)

        # 比上限多一个字符：截断。
        one_less = RunSkillScriptTool(
            self.registry, max_output_chars=4999, project_root=self.project_dir
        )
        result_less = one_less.run("runner", "noisy.py")
        self.assertTrue(result_less.data["truncated"])
        self.assertTrue(result_less.content.startswith(raw[:4999]))
        self.assertIn("5000", result_less.content)
        self.assertIn("截断", result_less.content)

    def test_run_script_empty_stdout_gives_hint(self) -> None:
        tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        result = tool.run("runner", "empty.py")
        self.assertEqual(result.data["exit_code"], 0)
        self.assertEqual(result.data["stdout_chars"], 0)
        self.assertFalse(result.data["truncated"])
        self.assertEqual(result.data["args"], [])
        self.assertTrue(result.content.strip())
        self.assertIn("stdout", result.content)
        self.assertIn("没有", result.content)

    def test_run_script_path_and_lookup_errors(self) -> None:
        tool = RunSkillScriptTool(self.registry, project_root=self.project_dir)
        cases = [
            ("runner", "missing.py"),
            ("runner", "../outside_script.py"),
            ("runner", "notes.txt"),
            ("runner", "C:/Windows/evil.py"),
            ("missing_skill", "echo.py"),
        ]
        for name, script in cases:
            with self.subTest(name=name, script=script):
                with self.assertRaises(SkillError):
                    tool.run(name, script)
        # 未知技能的错误消息里给出可用技能。
        with self.assertRaises(SkillError) as cm:
            tool.run("missing_skill", "echo.py")
        self.assertIn("daily_news", str(cm.exception))

    def test_run_script_missing_project_root_raises_script_error(self) -> None:
        tool = RunSkillScriptTool(
            self.registry, project_root=self.root / "not_a_dir", timeout=5.0
        )
        with self.assertRaises(SkillScriptError) as cm:
            tool.run("runner", "echo.py")
        self.assertIn("工作目录", str(cm.exception))

    def test_constructor_validates_timeout_and_max_output(self) -> None:
        with self.assertRaises(ValueError):
            RunSkillScriptTool(self.registry, timeout=0)
        with self.assertRaises(ValueError):
            RunSkillScriptTool(self.registry, max_output_chars=-1)


class RealSkillsSmokeTests(unittest.TestCase):
    """只读冒烟：不依赖真实 daily_news 已存在；存在时索引应包含它。"""

    def test_default_skills_dir(self) -> None:
        reg = SkillRegistry()
        expected = (Path(__file__).resolve().parent.parent / "skills").resolve()
        self.assertEqual(reg.skills_dir, expected)
        self.assertEqual(reg.skills_dir.name, "skills")

    def test_daily_news_index_if_present(self) -> None:
        real_skills = Path(__file__).resolve().parent.parent / "skills"
        if not (real_skills / "daily_news" / "SKILL.md").is_file():
            self.skipTest("真实 skills/daily_news/SKILL.md 尚未就绪，按契约不依赖它")
        reg = SkillRegistry()
        self.assertIn("daily_news", reg.names())
        block = reg.index_block()
        self.assertIn("daily_news", block)
        body = reg.load("daily_news")
        self.assertTrue(body.strip())
        # 索引只放元信息，不能把整段正文塞进去。
        self.assertNotIn(body, block)
        self.assertLess(len(block), len(body) + 500)


if __name__ == "__main__":
    unittest.main()
