"""把历史问答保存在 Markdown 中，用 SQLite 索引原文位置。"""

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import unicodedata

TITLE = "# 历史会话记忆\n".encode("utf-8")
HEADER = b"<!-- harness-history "
HEADER_END = b" -->\n"
QUESTION_LABEL = "\n### 问题\n\n".encode("utf-8")
ANSWER_LABEL = "\n\n### 回答\n\n".encode("utf-8")
RECORD_END = b"\n\n<!-- /harness-history -->\n"


class HistoryError(RuntimeError):
    """历史文件或索引无法读写。"""


@dataclass(frozen=True)
class HistoryEntry:
    question: str
    answer: str
    skill: str | None


def question_key(question: str, skill: str | None) -> str:
    normalized = unicodedata.normalize("NFC", question.strip())
    data = json.dumps([skill, normalized], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_entry(file: BinaryIO, header: bytes, file_size: int) -> HistoryEntry | None:
    if not header.startswith(HEADER) or not header.endswith(HEADER_END):
        return None
    try:
        question_size, answer_size, skill = json.loads(header[len(HEADER):-len(HEADER_END)])
        if type(question_size) is not int or type(answer_size) is not int:
            return None
        if question_size < 1 or answer_size < 1 or (skill is not None and not isinstance(skill, str)):
            return None
        record_size = sum((len(QUESTION_LABEL), question_size, len(ANSWER_LABEL), answer_size, len(RECORD_END)))
        if record_size > file_size - file.tell() or file.read(len(QUESTION_LABEL)) != QUESTION_LABEL:
            return None
        question = file.read(question_size).decode("utf-8")
        if file.read(len(ANSWER_LABEL)) != ANSWER_LABEL:
            return None
        answer = file.read(answer_size).decode("utf-8")
        if file.read(len(RECORD_END)) != RECORD_END:
            return None
        return HistoryEntry(question, answer, skill)
    except (UnicodeError, ValueError, TypeError):
        return None


def file_stamp(file: BinaryIO) -> tuple[int, str]:
    stat = os.fstat(file.fileno())
    return stat.st_size, f"{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


class HistoryStore:
    def __init__(self, directory: Path):
        self.markdown = directory / "history.md"
        self.index = directory / "history_index.sqlite3"

    @contextmanager
    def _open(self):
        try:
            with closing(sqlite3.connect(self.index, timeout=10)) as db, db:
                # 锁住索引事务期间同步 Markdown，避免两个终端同时追加时位置交错。
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, offset INTEGER NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, stamp TEXT NOT NULL)")
                with self.markdown.open("a+b") as file:
                    self._sync(file, db)
                    yield file, db
        except (OSError, sqlite3.Error) as exc:
            raise HistoryError(f"无法读写历史会话文件或索引（{exc}）") from exc

    @staticmethod
    def _index_entry(db: sqlite3.Connection, entry: HistoryEntry, offset: int) -> None:
        db.execute(
            "INSERT OR REPLACE INTO entries (key, offset) VALUES (?, ?)",
            (question_key(entry.question, entry.skill), offset),
        )

    def _sync(self, file: BinaryIO, db: sqlite3.Connection) -> None:
        size, stamp = file_stamp(file)
        if db.execute("SELECT stamp FROM metadata WHERE id = 1").fetchone() == (stamp,):
            return

        db.execute("DELETE FROM entries")
        file.seek(0)
        while file.tell() < size:
            offset = file.tell()
            header = file.readline()
            next_line = file.tell()
            entry = read_entry(file, header, size)
            if entry is None:
                file.seek(next_line)
                continue
            self._index_entry(db, entry, offset)
        db.execute("INSERT OR REPLACE INTO metadata (id, stamp) VALUES (1, ?)", (stamp,))

    def find(self, question: str, skill: str | None = None) -> HistoryEntry | None:
        key = question_key(question, skill)
        with self._open() as (file, db):
            row = db.execute("SELECT offset FROM entries WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            size, _ = file_stamp(file)
            file.seek(row[0])
            entry = read_entry(file, file.readline(), size)
            if entry is not None and question_key(entry.question, entry.skill) == key:
                return entry
            return None

    def save(self, question: str, answer: str, skill: str | None = None) -> None:
        question_bytes = question.encode("utf-8")
        answer_bytes = answer.encode("utf-8")
        metadata = json.dumps([len(question_bytes), len(answer_bytes), skill]).encode("ascii")
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._open() as (file, db):
            size = file.seek(0, os.SEEK_END)
            prefix = (TITLE if size == 0 else b"") + f"\n\n## {timestamp}\n\n".encode("ascii")
            file.write(prefix + HEADER + metadata + HEADER_END + QUESTION_LABEL + question_bytes
                       + ANSWER_LABEL + answer_bytes + RECORD_END)
            file.flush()
            os.fsync(file.fileno())
            self._index_entry(db, HistoryEntry(question, answer, skill), size + len(prefix))
            db.execute("UPDATE metadata SET stamp = ? WHERE id = 1", (file_stamp(file)[1],))
