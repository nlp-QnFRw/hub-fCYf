"""技能注册表：渐进式披露（progressive disclosure）三层的数据层。

三层披露：
1. 索引常驻：system prompt 只放每个技能的 name / description / when_to_use（见 index_block），
   每个技能几十字，模型不用先读全文就知道「有哪些技能、何时用」。
2. 正文按需：问题命中触发词（match）或模型显式调用 load_skill 时，才加载 SKILL.md 正文。
3. 资源按需：正文里提到的 references/ 参考文件与 scripts/ 脚本，由 read_skill_file /
   run_skill_script 在真正需要时才读取或执行。

triggers 与 when_to_use 分离：
- triggers 是给注册表做确定性路由的短词表（match 做子串命中），不进索引，避免索引膨胀；
- when_to_use 是给模型看的自然语言「何时用」，进索引；未命中触发词时模型也能据此主动 load_skill。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import re
from typing import Any


_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)
_TRIGGER_SPLIT_RE = re.compile(r"[,，、;；]")

_INDEX_HEADER = (
    "【可用技能】（索引常驻；命中触发词时 harness 会自动加载正文，"
    "未命中时模型可调用 load_skill）"
)
_ALLOWED_FILE_DIRS = ("references", "scripts")


class SkillError(ValueError):
    """技能不存在、路径非法/越界、文件过大等技能层错误。"""


@dataclass(frozen=True)
class Skill:
    """一个技能的完整元数据与正文（SKILL.md frontmatter 之后的文本）。"""

    name: str
    description: str
    when_to_use: str
    triggers: tuple[str, ...]
    version: str
    body: str
    path: Path

    @property
    def dir(self) -> Path:
        """技能目录，即 SKILL.md 所在目录。"""
        return self.path.parent

    def to_public_dict(self) -> dict[str, Any]:
        """给事件日志 / UI 的公开信息（不含正文，避免索引与日志膨胀）。"""
        return {
            "name": self.name,
            "description": self.description,
            "when_to_use": self.when_to_use,
            "triggers": list(self.triggers),
            "version": self.version,
            "chars": len(self.body),
            "path": f"skills/{self.name}/SKILL.md",
        }


def _strip_paired_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1].strip()
    return value


def _parse_triggers(raw: str) -> tuple[str, ...]:
    """按中英文逗号/顿号/分号切分触发词，strip、去空、去重（英文忽略大小写）并保序。

    契约是 `triggers: a, b, c` 单行写法；额外容忍 `[a, b]` / `["a", "b"]` 这种行内 YAML 列表。
    """
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == "[" and raw[-1] == "]":
        raw = raw[1:-1]
    triggers: list[str] = []
    seen: set[str] = set()
    for part in _TRIGGER_SPLIT_RE.split(raw):
        trigger = _strip_paired_quotes(part.strip())
        if not trigger:
            continue
        key = trigger.lower()
        if key in seen:
            continue
        seen.add(key)
        triggers.append(trigger)
    return tuple(triggers)


def _one_line(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _parse_skill_file(skill_md: Path, fallback_name: str) -> Skill:
    """解析一个 SKILL.md；任何格式/读取问题都抛 SkillError，由扫描方跳过并记 warning。"""
    try:
        text = skill_md.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise SkillError(f"读取 SKILL.md 失败：{exc}") from exc

    # 兼容 CRLF / 旧 Mac CR，再套 frontmatter 正则。
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    match = _FRONTMATTER_RE.match(normalized)
    if match is None:
        raise SkillError("缺少合法的 --- frontmatter")
    header, body = match.group(1), match.group(2)

    meta: dict[str, str] = {}
    collecting_key: str | None = None
    for raw_line in header.split("\n"):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # 容忍 YAML 块列表：`triggers:` 后跟若干 `- 值`（按逗号拼接后交给 _parse_triggers）。
        if line.startswith("- ") and collecting_key is not None:
            item = _strip_paired_quotes(line[2:].strip())
            if item:
                existing = meta.get(collecting_key, "")
                meta[collecting_key] = f"{existing},{item}" if existing else item
            continue
        collecting_key = None
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip().lower()
        if not key:
            continue
        value = _strip_paired_quotes(raw_value)
        meta[key] = value
        collecting_key = key if value == "" else None

    name = (meta.get("name") or "").strip() or fallback_name
    if not _NAME_RE.fullmatch(name):
        raise SkillError(f"非法技能名 {name!r}（要求匹配 ^[a-z][a-z0-9_]{{2,40}}$）")

    return Skill(
        name=name,
        description=(meta.get("description") or "").strip(),
        when_to_use=(meta.get("when_to_use") or "").strip(),
        triggers=_parse_triggers(meta.get("triggers") or ""),
        version=(meta.get("version") or "").strip() or "1",
        body=body.strip(),
        path=skill_md,
    )


def _as_path_text(value: object, label: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise SkillError(f"{label} 必须是字符串路径")


def _split_relative(raw: str) -> list[str]:
    """校验并切分相对路径：拒绝空路径、NUL、绝对路径/盘符/UNC、冒号与 '..' 段。"""
    if not isinstance(raw, str) or not raw.strip():
        raise SkillError("路径不能为空")
    if "\x00" in raw:
        raise SkillError("路径包含非法字符 NUL")
    normalized = raw.replace("\\", "/")
    # 绝对路径：POSIX 前导 /、Windows 盘符（C:/... 或 C:...）、UNC/设备路径。
    if (
        normalized.startswith("/")
        or os.path.isabs(raw)
        or PureWindowsPath(raw).drive
        or PureWindowsPath(raw).anchor
    ):
        raise SkillError(f"不允许绝对路径：{raw!r}")
    # 冒号在 Windows 上可能是盘符或 NTFS 备用数据流，统一拒绝。
    if ":" in normalized:
        raise SkillError(f"路径包含非法字符 ':'：{raw!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise SkillError(f"不允许使用 '..' 穿越目录：{raw!r}")
    if not parts:
        raise SkillError(f"路径无效：{raw!r}")
    return parts


def _is_within(path: Path, root: Path) -> bool:
    """path 是否等于 root 或位于 root 之下（两者均应为 resolve() 后的绝对路径）。"""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _is_link_like(path: Path) -> bool:
    """符号链接或 Windows junction/reparse point。

    os.walk(followlinks=False) 在部分 Windows/Python 组合下仍会进入 junction，
    因此 list_files 自己再判一次；lstat 失败时按「不可信链接」处理。
    """
    try:
        if path.is_symlink():
            return True
        isjunction = getattr(os.path, "isjunction", None)
        if isjunction is not None:
            return bool(isjunction(path))
        attrs = getattr(os.lstat(path), "st_file_attributes", 0)
        return bool(attrs & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT
    except OSError:
        return True


class SkillRegistry:
    """扫描 skills/ 目录并提供索引、触发词匹配、正文与资源读取。

    - 每次 list_skills()/get() 等都重新扫描目录，新增技能立即可见（热更新，成本可忽略）。
    - 坏目录/坏 SKILL.md 只跳过自己并记入 warnings，不影响其他技能。
    - read_file / resolve_script 做路径与符号链接越界校验。
    """

    def __init__(self, skills_dir: str | Path | None = None) -> None:
        if skills_dir is None:
            skills_dir = Path(__file__).resolve().parent.parent / "skills"
        self.skills_dir: Path = Path(skills_dir).expanduser().resolve()
        self.warnings: list[str] = []

    # ---------- 扫描 ----------

    def _scan(self) -> list[Skill]:
        """重新扫描 skills_dir；每次扫描都重置 warnings。"""
        warnings: list[str] = []
        skills: dict[str, Skill] = {}

        if not self.skills_dir.is_dir():
            warnings.append(f"技能目录不存在或不是目录：{self.skills_dir}")
            self.warnings = warnings
            return []

        try:
            entries = sorted(self.skills_dir.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            warnings.append(f"无法列出技能目录 {self.skills_dir}：{exc}")
            self.warnings = warnings
            return []

        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
            except OSError as exc:
                warnings.append(f"跳过技能目录 {entry.name}：无法访问（{exc}）")
                continue
            # 隐藏目录（如 .git / .DS_Store 的目录形态）不当作技能，也不报警。
            if entry.name.startswith("."):
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                warnings.append(f"跳过技能目录 {entry.name}：缺少 SKILL.md")
                continue
            try:
                skill = _parse_skill_file(skill_md, entry.name)
            except SkillError as exc:
                warnings.append(f"跳过技能目录 {entry.name}：{exc}")
                continue
            if skill.name in skills:
                warnings.append(
                    f"跳过技能目录 {entry.name}：技能名 {skill.name!r} "
                    f"与目录 {skills[skill.name].dir.name} 重复"
                )
                continue
            skills[skill.name] = skill

        self.warnings = warnings
        return sorted(skills.values(), key=lambda skill: skill.name)

    # ---------- 索引与查询 ----------

    def list_skills(self) -> list[Skill]:
        """返回当前所有合法技能（每次调用重新扫描；按 name 升序）。"""
        return self._scan()

    def names(self) -> list[str]:
        return [skill.name for skill in self.list_skills()]

    def get(self, name: str) -> Skill | None:
        for skill in self.list_skills():
            if skill.name == name:
                return skill
        return None

    @staticmethod
    def _render_index(skills: list[Skill]) -> str:
        if not skills:
            return ""
        lines = [_INDEX_HEADER]
        for skill in skills:
            lines.append(
                f"- {skill.name}：{_one_line(skill.description)}"
                f"｜何时用：{_one_line(skill.when_to_use)}"
            )
        return "\n".join(lines)

    def index_block(self) -> str:
        """常驻 system prompt 的技能索引：只有 name / description / when_to_use。"""
        return self._render_index(self.list_skills())

    def index_stats(self) -> dict[str, Any]:
        skills = self.list_skills()
        block = self._render_index(skills)
        return {
            "count": len(skills),
            "names": [skill.name for skill in skills],
            "chars": len(block),
        }

    def match(self, question: str, *, threshold: int = 1) -> list[dict[str, Any]]:
        """按触发词子串命中问题；返回按 (score 降序, name 升序) 排序的命中列表。

        - 英文触发词/问题都 lower 后比较（大小写不敏感），中文按子串；
        - score = 命中的触发词个数；matched 为命中的触发词（保持 triggers 原顺序）；
        - threshold <= 0 时按 1 处理：至少命中一个触发词才算命中。
        """
        effective_threshold = max(1, int(threshold))
        text = str(question or "").lower()
        if not text:
            return []
        hits: list[dict[str, Any]] = []
        for skill in self.list_skills():
            matched = [trigger for trigger in skill.triggers if trigger.lower() in text]
            score = len(matched)
            if score >= effective_threshold:
                hits.append({"name": skill.name, "score": score, "matched": matched})
        hits.sort(key=lambda item: (-item["score"], item["name"]))
        return hits

    def load(self, name: str) -> str:
        """返回技能正文（已 strip）；技能不存在返回 ""，不抛异常。"""
        skill = self.get(name)
        return skill.body if skill is not None else ""

    # ---------- 第三层：references/ 与 scripts/ ----------

    def _require_skill(self, name: str) -> Skill:
        skills = self.list_skills()
        for skill in skills:
            if skill.name == name:
                return skill
        available = "、".join(skill.name for skill in skills) or "（无）"
        raise SkillError(f"技能不存在：{name!r}；可用技能：{available}")

    def list_files(self, name: str) -> list[str]:
        """列出技能目录 references/ 与 scripts/ 下所有普通文件（相对 skill.dir 的 posix 路径，排序）。"""
        skill = self.get(name)
        if skill is None:
            return []
        root = skill.dir.resolve()
        files: list[str] = []
        for sub in _ALLOWED_FILE_DIRS:
            base = skill.dir / sub
            try:
                if not base.is_dir():
                    continue
                base_resolved = base.resolve()
            except OSError:
                continue
            # references/ 或 scripts/ 本身若是指向技能目录外的符号链接，整体忽略。
            if not _is_within(base_resolved, root):
                continue
            for current, dirnames, filenames in os.walk(base, followlinks=False):
                # 显式剪掉符号链接/junction 目录（含指向目录内其他位置的链接，防环），
                # 以及 resolve 后落在本资源目录之外的目录；逃逸链接下的文件名也不能泄露。
                kept_dirs: list[str] = []
                for dirname in sorted(dirnames):
                    # 不把 __pycache__ / 隐藏目录暴露给模型（测试导入脚本会生成 .pyc）。
                    if dirname == "__pycache__" or dirname.startswith("."):
                        continue
                    full_dir = Path(current) / dirname
                    try:
                        if _is_link_like(full_dir):
                            continue
                        if not _is_within(full_dir.resolve(), base_resolved):
                            continue
                    except OSError:
                        continue
                    kept_dirs.append(dirname)
                dirnames[:] = kept_dirs
                for filename in sorted(filenames):
                    if filename.startswith(".") or filename.endswith((".pyc", ".pyo")):
                        continue
                    full = Path(current) / filename
                    try:
                        if _is_link_like(full):
                            target = full.resolve()
                            # 只列出仍落在本资源目录内的文件符号链接；逃逸链接不列出。
                            if not target.is_file() or not _is_within(target, base_resolved):
                                continue
                        elif not full.is_file():
                            continue
                    except OSError:
                        continue
                    files.append(f"{sub}/{full.relative_to(base).as_posix()}")
        return sorted(files)

    def read_file(self, name: str, relative_path: str, *, max_bytes: int = 200_000) -> str:
        """读取 references/ 或 scripts/ 下的文本文件（UTF-8, errors="replace"）。

        拒绝绝对路径、盘符/UNC、':'、'..' 段、references/scripts 之外的路径以及逃逸技能目录的
        符号链接；不存在、不是普通文件、超过 max_bytes 或读取失败都抛 SkillError。
        """
        skill = self._require_skill(name)
        raw = _as_path_text(relative_path, "relative_path")
        parts = _split_relative(raw)
        if len(parts) < 2 or parts[0] not in _ALLOWED_FILE_DIRS:
            raise SkillError(
                f"只允许读取 references/ 或 scripts/ 下的文件：{relative_path}"
            )

        root = skill.dir.resolve()
        base = (skill.dir / parts[0]).resolve()
        if not _is_within(base, root):
            raise SkillError(f"路径越界：{relative_path}")

        target = skill.dir.joinpath(*parts)
        try:
            resolved = target.resolve()
        except OSError as exc:
            raise SkillError(f"无法解析技能文件路径 {name}/{relative_path}：{exc}") from exc
        if not _is_within(resolved, root) or not _is_within(resolved, base):
            raise SkillError(f"路径越界（可能是符号链接逃逸）：{relative_path}")
        if not resolved.exists():
            raise SkillError(f"技能文件不存在：{name}/{relative_path}")
        if not resolved.is_file():
            raise SkillError(f"不是普通文件：{name}/{relative_path}")

        try:
            size = resolved.stat().st_size
        except OSError as exc:
            raise SkillError(f"无法读取技能文件 {name}/{relative_path}：{exc}") from exc
        if max_bytes is not None and size > max_bytes:
            raise SkillError(
                f"技能文件过大：{name}/{relative_path}（{size} 字节，上限 {max_bytes} 字节）"
            )
        try:
            data = resolved.read_bytes()
        except OSError as exc:
            raise SkillError(f"无法读取技能文件 {name}/{relative_path}：{exc}") from exc
        if max_bytes is not None and len(data) > max_bytes:
            raise SkillError(
                f"技能文件过大：{name}/{relative_path}（{len(data)} 字节，上限 {max_bytes} 字节）"
            )
        return data.decode("utf-8", errors="replace")

    def resolve_script(self, name: str, script: str) -> Path:
        """解析 scripts/ 下的 .py 脚本（script 相对 scripts/，也容忍 'scripts/xxx.py'）。

        拒绝绝对路径、盘符/UNC、'..'、非 .py、references/ 以及逃逸 scripts/ 的符号链接；
        不存在或不是普通文件抛 SkillError；返回 resolve() 后的绝对 Path。
        """
        skill = self._require_skill(name)
        raw = _as_path_text(script, "script")
        parts = _split_relative(raw)
        if parts[0] == "scripts":
            parts = parts[1:]
        if not parts or parts[0] == "references":
            raise SkillError(f"只能运行技能 scripts/ 下的脚本：{script}")
        if Path(parts[-1]).suffix.lower() != ".py":
            raise SkillError(f"只能运行 .py 脚本：{script}")

        root = skill.dir.resolve()
        scripts_dir = (skill.dir / "scripts").resolve()
        if not _is_within(scripts_dir, root):
            raise SkillError(f"技能 scripts 目录越界：{name}")

        target = skill.dir / "scripts" / Path(*parts)
        try:
            resolved = target.resolve()
        except OSError as exc:
            raise SkillError(f"无法解析脚本路径 {name}/{raw}：{exc}") from exc
        if not _is_within(resolved, scripts_dir) or not _is_within(resolved, root):
            raise SkillError(f"脚本路径越界（可能是符号链接逃逸）：{script}")
        if not resolved.exists():
            raise SkillError(f"技能脚本不存在：{name}/scripts/{'/'.join(parts)}")
        if not resolved.is_file():
            raise SkillError(f"不是普通文件：{name}/scripts/{'/'.join(parts)}")
        # 符号链接可能把 .py 名字指向非 .py 目标，resolve 后再检查一次。
        if resolved.suffix.lower() != ".py":
            raise SkillError(f"只能运行 .py 脚本：{script}")
        return resolved


__all__ = ["Skill", "SkillError", "SkillRegistry"]
