"""Application engineer Q&A storage and immediate retrieval."""
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

from .documents import RUNTIME
from .index import tokens

DB = RUNTIME / "knowledge.sqlite3"


class Entry(BaseModel):
    question: str = Field(min_length=3,max_length=260)
    answer: str = Field(min_length=3,max_length=4500)
    model: str = Field(default="",max_length=72)
    available_to_customers: bool = False

    @field_validator("question","answer","model",mode="before")
    @classmethod
    def trim(cls,value):
        return value.strip() if isinstance(value,str) else value


def database():
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS qa (
        id INTEGER PRIMARY KEY,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        model TEXT NOT NULL,
        available_to_customers INTEGER NOT NULL,
        modified TEXT NOT NULL
    )""")
    return db


def entries():
    with closing(database()) as db:
        return [dict(row) for row in db.execute("SELECT * FROM qa ORDER BY modified DESC,id DESC")]


def save(entry, identity=None):
    data = (*entry.model_dump().values(),datetime.now(timezone.utc).isoformat())
    with closing(database()) as db, db:
        if identity is None:
            identity = db.execute("INSERT INTO qa(question,answer,model,available_to_customers,modified) VALUES(?,?,?,?,?)",data).lastrowid
        else:
            count = db.execute("UPDATE qa SET question=?,answer=?,model=?,available_to_customers=?,modified=? WHERE id=?",
                               (*data,identity)).rowcount
            if not count:
                return None
        return dict(db.execute("SELECT * FROM qa WHERE id=?",(identity,)).fetchone())


def delete(identity):
    with closing(database()) as db, db:
        return bool(db.execute("DELETE FROM qa WHERE id=?",(identity,)).rowcount)


def normalized(value):
    return re.sub(r"[^\w]","",value.lower())


def recall(query,role,models):
    keywords = set(tokens(query))
    query_key = normalized(query)
    models = {model.upper() for model in models}
    results = []
    for row in entries():
        if role != "engineer" and not row["available_to_customers"]:
            continue
        model = row["model"].upper()
        if model and models and model not in models:
            continue
        words = set(tokens(row["question"]))
        previous = normalized(row["question"])
        exact = bool(query_key and previous == query_key)
        overlap = words & keywords
        similarity = len(overlap) / max(len(words),len(keywords),1)
        if exact or similarity >= .58 and len(overlap)>=2:
            results.append((exact,similarity,row))
    ranked = sorted(results,key=lambda item: (-item[0],-item[1],-item[2]["id"]))
    return [{"id":f"qa:{row['id']}", "filename":"", "title":row["question"], "page":None, "source":"knowledge",
             "section":"应用工程师问答", "content":row["answer"], "exact":exact, "score":round(score,3)}
            for exact,score,row in ranked[:3]]
