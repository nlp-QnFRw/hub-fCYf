"""Bounded, client-carried observations for a single diagnostic conversation."""
import re

from pydantic import BaseModel, Field

from .diagnosis import MODEL, interpret


class Incident(BaseModel):
    model: str = Field("", max_length=100)
    alarm: str = Field("", max_length=24)
    phase: str = Field("", max_length=16)
    axis: str = Field("", max_length=24)
    symptoms: str = Field("", max_length=120)
    change: str = Field("", max_length=100)


PHASE = re.compile(r"上电|使能|启动|加速|匀速|恒速|运行中|减速|换向|停机时")
AXIS = re.compile(r"(?<![A-Z0-9])(?:[XYZABC]|第?\d{1,3}|送料|切刀|封口)轴", re.I)
CHANGE = re.compile(r"(?:没(?:有)?改|未改|改了|改过|调整了|换了|更换了|动过)[^，。！？\n]{0,48}")
SYMPTOM = re.compile(r"过电?流|过压|欠压|短路|抖动|振[动荡]|超[调冲]|飞车|跳闸")


def reported(pattern, text):
    return [m.group() for m in pattern.finditer(text)
            if not re.search(r"(?:不是|没有|并非|未发生|无|没)$", text[:m.start()].rstrip())]


def advance(text, selected, previous=None):
    """Return a snapshot and retrieval query. Unrelated questions leave the case."""
    explicit = list(dict.fromkeys(m.upper() for m in MODEL.findall(text)))
    intent = interpret(text, selected)
    phases = reported(PHASE, text)
    axes = reported(AXIS, text)
    changes = reported(CHANGE, text)
    if re.search(r"新故障|另一个问题|另一台", text):
        previous = None
    if previous and previous.model and not explicit:
        selected = [previous.model]
    if len(explicit) > 1 or (not explicit and len(selected) > 1):
        return None, text, True
    model = next(iter(explicit or selected), "")
    if previous and ((model and previous.model and model != previous.model)
                     or (axes and previous.axis and axes[-1].upper() != previous.axis)):
        previous = None
    followup = phases or axes or changes or explicit or re.search(r"继续|还是|已检查|空载|带载|偶发|每次", text)
    if not intent and (not previous or not followup or re.search(r"铭牌|选型|型号说明|查手册|学习|产品介绍|规格|多少钱", text)):
        return None, text, True
    case = previous.model_copy() if previous else Incident()
    case.model = model[:100] or case.model
    if phases:
        case.phase = phases[-1]
    if axes:
        case.axis = axes[-1].upper()
    if changes:
        case.change = changes[-1]
    if intent and intent["alarms"]:
        case.alarm = intent["alarms"][-1]
    symptoms = case.symptoms.split()
    for match in SYMPTOM.finditer(text):
        word = match.group()
        if word in symptoms:
            symptoms.remove(word)
        if not re.search(r"(?:不是|没有|并非|未发生|无|没)$", text[:match.start()].rstrip()):
            symptoms.append(word)
    case.symptoms = " ".join(symptoms)
    if not previous:
        return case, text, True
    context = " ".join(value for value in case.model_dump().values() if value)
    return case, f"{context} 故障 {text}", False
