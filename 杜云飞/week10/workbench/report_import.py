"""Extract reviewable equipment candidates locally, without sending reports to an LLM."""
import base64
import hashlib
import json
import sqlite3
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pymupdf

MODEL = re.compile(r"(?:SV\d{3}|MS\d|AM\d{3}|MD\d{3}|SC\d{3}|SR\d{2})[A-Z0-9-]*", re.I)
AXIS = re.compile(r"([XYZABCUVW])轴?(\d*)轴?$", re.I)


def compact(text):
    return re.sub(r"\s+", "", text)


def words(element):
    return compact("".join(item.text or "" for item in element.findall(".//{*}t")))


def axis_name(value):
    match = AXIS.fullmatch(value)
    return "".join(match.groups()).upper() if match else ""


def office_parts(data, ppt):
    with ZipFile(BytesIO(data)) as archive:
        names = [name for name in archive.namelist() if re.fullmatch(
            r"ppt/slides/slide\d+\.xml" if ppt else r"word/document\.xml", name)]
        if not names or sum(archive.getinfo(n).file_size for n in names) > 24_000_000:
            raise ValueError("无法解析正文或正文过大")
        for name in sorted(names, key=lambda n: int(re.search(r"\d+", n)[0]) if ppt else 0):
            root = ET.fromstring(archive.read(name))
            location = "幻灯片 " + re.search(r"\d+", name)[0] if ppt else "Word 正文"
            paragraphs = [words(x) for x in root.findall(".//{*}p")]
            yield location, "\n".join(p for p in paragraphs if p), root


def read_tables(root, location):
    for table in root.findall(".//{*}tbl"):
        rows = [[words(c) for c in r.findall("{*}tc")] for r in table.findall("{*}tr")]
        if not rows:
            continue
        axes = {i: axis_name(v) for i, v in enumerate(rows[0]) if axis_name(v)}
        power = next((r for r in rows if r and "额定功率" in r[0]), [])
        for row in rows:
            if not row or "驱动器型号" not in row[0]:
                continue
            for i, axis in axes.items():
                if i < len(row) and MODEL.fullmatch(row[i]):
                    yield axis, row[i].upper(), power[i] if i < len(power) else "", location


def diagram_groups(root, location):
    # Use horizontal order only for repeated picture groups paired with model labels.
    groups, labels = [], []
    for shape in root.iter():
        kind = shape.tag.split("}")[-1]
        if kind not in ("grpSp", "sp"):
            continue
        offset = shape.find(".//{*}xfrm/{*}off")
        if offset is None:
            continue
        x, text = int(offset.get("x")), words(shape)
        match = re.fullmatch(r"(\d+[Ww])([XYZABCUVW]轴\d*)", text)
        if kind == "grpSp" and match and len(shape.findall(".//{*}pic")) >= 2:
            groups.append((x, axis_name(match[2]), match[1]))
        if kind == "sp" and MODEL.fullmatch(text) and text.startswith("SV"):
            labels.append((x, text))
    if not groups or len(groups) != len(labels):
        return
    counts = Counter(item[1] for item in groups)
    seen = Counter()
    for (_, name, power), (_, model) in zip(sorted(groups), sorted(labels)):
        seen[name] += 1
        axis = name + str(seen[name]) if counts[name] > 1 else name
        yield axis, model, power, location + " 图组顺序"


def pdf_parts(data, result):
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass or len(doc) > 300:
            raise ValueError("仅支持未加密且不超过 300 页的报告")
        for number, page in enumerate(doc, 1):
            location = f"PDF 第 {number} 页"
            text = page.get_text()
            if "拓扑图" in compact(text):
                result["evidence"].append(location+" · 拓扑图")
                images = [pymupdf.Rect(img["bbox"]) for img in page.get_image_info()]
                if images and not result.get("preview"):
                    box = max(images, key=lambda r: r.get_area()) & page.rect
                    if box.get_area() > page.rect.get_area() * .05:
                        scale = min(3, 1400/max(box.width, box.height))
                        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=box)
                        result["preview"] = base64.b64encode(pix.tobytes("jpeg")).decode()
            yield location, text, None


def extract(filename, data):
    ext = Path(filename).suffix.lower()
    if ext not in {".pptx", ".docx", ".pdf"}:
        raise ValueError("请选择 PPTX、DOCX 或 PDF")
    result = dict(file=Path(filename).name, maker="", machine="", evidence=[], warnings=[],
                  nodes=[], links=[], alternatives={})
    evidence, warnings = result["evidence"], result["warnings"]
    parts = pdf_parts(data, result) if ext == ".pdf" else office_parts(data, ext == ".pptx")
    axes, motors, candidates, controls, drives = {}, {}, {}, {}, []
    all_models = {}
    pendant = False
    for location, text, root in parts:
        flat = compact(text)
        lines = [compact(line) for line in text.splitlines() if line.strip()]
        if not result["maker"]:
            company_text = re.sub(r"\n(?=有限公司)", "", "\n".join(lines))
            match = re.search(r"[\u4e00-\u9fa5A-Za-z0-9（）]{2,30}有限公司", company_text)
            if match:
                result["maker"] = match[0]
                evidence.append(location+" · 公司名称")
        if not result["machine"]:
            match = re.search(r"(?:设备名称|主要产品)[：:]?([^\s：:，。]{2,40})", "\n".join(lines))
            if match:
                result["machine"] = match[1]
            elif "设备名称" in lines and lines.index("设备名称")+1 < len(lines):
                result["machine"] = lines[lines.index("设备名称")+1]
            if result["machine"]:
                evidence.append(location+" · 设备名称")
        for line in lines:
            for model in MODEL.findall(line):
                all_models.setdefault(model.upper(), location)
            match = re.search(r"([XYZABCUVW]\d*轴\d*|其他轴)[：:](SV[A-Z0-9-]+)(?:[+＋](MS[A-Z0-9-]+))?",line,re.I)
            if match:
                axis = axis_name(match[1]) or match[1]
                axes[axis] = (match[2].upper(), "", location)
                if match[3]:
                    motors[axis] = match[3].upper()
        if "上位机" in flat:
            controls.setdefault("上位机", "")
        if root is not None:
            for axis, code, power, source in read_tables(root, location):
                candidates.setdefault(axis, []).append((code,power,source))
            if "拓扑图" in flat:
                evidence.append(f"{location} · 拓扑图，{len(root.findall('.//{*}cxnSp'))} 条绘图连接线")
                for axis, code, power, source in diagram_groups(root, location):
                    candidates.setdefault(axis, []).append((code,power,source))
                for code in MODEL.findall("\n".join(lines)):
                    if code.upper().startswith(("SC","SR")):
                        label = "主板" if code.upper().startswith("SC") else "I/O 板"
                        controls.setdefault(label, re.sub(r"I$", "", code) if code+"/O" in flat else code.upper())
                pendant = "示教器" in flat
        else:
            for code, axis, count in re.findall(r"(MS\d[A-Z0-9-]+)[^\d]{0,8}([XYZ])轴[^\d]{0,12}(\d{1,2})位置模式",flat):
                for i in range(min(int(count),32)):
                    motors[axis+(str(i+1) if int(count)>1 else "")] = code
            for code, count in re.findall(r"(SV[A-Z0-9-]+)电控柜(\d{1,2})EtherCAT", flat,re.I):
                drives.extend([code.upper()]*min(int(count),32))
                evidence.append(f"{location} · {code} × {count} · EtherCAT")
            pendant |= "示教器" in flat
            for code, power in re.findall(r"驱动器型号(SV[A-Z0-9-]+).{0,240}?额定功率(\d+W)",flat):
                evidence.append(f"{location} · {code} · {power}")
    if not result["maker"] and result["machine"]:
        prefix = Path(filename).stem.split(result["machine"])[0]
        if prefix and prefix != Path(filename).stem:
            result["maker"] = prefix
            warnings.append("主机厂来自文件名，请核对公司全称。")
    for axis, options in candidates.items():
        # Prefer agreement between multiple pages, then the diagram. Retain every alternative.
        counts = Counter(item[0] for item in options)
        best = max(reversed(options),key=lambda item: counts[item[0]])
        axes[axis] = best
        result["alternatives"][axis] = options
        if len(counts)>1:
            warnings.append(axis+" 型号冲突，请在节点中选择来源。")
    if drives and motors:
        powers = {a.split(" · ")[1]:a.split(" · ")[2] for a in evidence if re.search(r" · \d+W$",a)}
        for axis, motor in motors.items():
            match = re.search(r"-(\d+)B", motor)
            power = str(int(match[1])*10)+"W" if match and motor.startswith("MS1H4-") else ""
            code = next((d for d in drives if power and powers.get(d)==power), "")
            if code:
                axes[axis] = (code,power,"PDF 配置表与功率匹配")
                drives.remove(code)
        warnings.append("轴与驱动器按功率和数量推配，请对照原图核实。")
    for i, code in enumerate(drives,1):
        axes[f"待定{i}"] = (code,"","PDF 配置表")
    nodes, links = result["nodes"], result["links"]
    def node(label, model, kind, x, y, source="", power="", axis=""):
        key = str(len(nodes)+1)
        nodes.append(dict(id=key,label=label,model=model,kind=kind,x=x,y=y,source=source,power=power,axis=axis,ports={}))
        return key

    def link(a,b,net="待确认"):
        links.append(dict(a=a,b=b,net=net,port=1,review=True))

    if axes or motors:
        main = controls.get("主板","")
        host = node("主板" if main else "通用上位机", main,"主控",40,32,"报告" if main else "待确认")
        if "I/O 板" in controls:
            link(host,node("I/O 板",controls["I/O 板"],"I/O",290,32))
        if pendant:
            link(host,node("示教器","","人机界面",540,32))
        for i, axis in enumerate(dict.fromkeys([*axes,*motors])):
            code, power, source = axes.get(axis,("","","待核对"))
            x = 40+i*218
            label = axis if "轴" in axis or "待定" in axis else axis+" 轴"
            servo = node(label+" · 伺服",code,"伺服",x,245,source,power,axis)
            link(host,servo,"EtherCAT" if code.startswith("SV630N") else "待确认")
            if axis in motors or "图组" in source:
                motor = node(label+" · 电机",motors.get(axis,""),"执行机构",x,452,source,power)
                link(servo,motor,"驱动输出")
        warnings.append("连线为逻辑关系草稿，端口、总线顺序和未标明的型号待核对。")
    else:
        for i,(model,source) in enumerate(list(all_models.items())[:48]):
            node("候选设备",model,"设备",38+i%4*220,32+i//4*160,source)
        warnings.append("未识别到轴配置，请核对候选设备并手动连线。")
    if "其他轴" in axes:
        warnings.append("“其他轴”数量未知，暂用一个占位节点。")
    return result


def library_db():
    folder = Path(__file__).resolve().parents[1] / ".runtime"
    folder.mkdir(exist_ok=True)
    db = sqlite3.connect(folder / "report-drafts.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    return db


def archive(filename, data):
    record = extract(filename, data)
    key = hashlib.sha256(data).hexdigest()
    with library_db() as db:
        db.execute("INSERT OR REPLACE INTO drafts VALUES (?,?)", (key,json.dumps(record,ensure_ascii=False)))
    return key


def stored():
    with library_db() as db:
        return [dict(json.loads(payload),key=key) for key,payload in
                db.execute("SELECT id,payload FROM drafts ORDER BY rowid DESC")]


if __name__ == "__main__":
    import sys
    for path in map(Path,sys.argv[1:]):
        print(path.name, archive(path.name,path.read_bytes())[:12])
