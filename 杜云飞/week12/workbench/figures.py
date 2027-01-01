"""Caption-aware PDF crops and an independent figure recall index."""
import hashlib
import json
import re
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf

from .documents import atomic_json, manual_path
from .index import ROOT, RUNTIME, device_for, read_manifest, tokens

CATALOG = RUNTIME / "figures.json"
CACHE = RUNTIME / "figure-cache"
LAYOUT_VERSION = 3
CAPTION = re.compile(r"^(?:附?图\s*[\d一二三四五六七八九十]+(?:[.．-]\d+)*\s*[:：.]?\s*|Figure\s+\d+\s*[:.]?\s*)\S", re.I)
HEAD = re.compile(r"^(?:[■◆●]\s*|\d+(?:[.．-]\d+){0,4}\s+)?(?:产品信息|型号[与和及]?铭牌|铭牌说明|型号命名|产品型号|(?:[\u4e00-\u9fff]{0,10})(?:框图|接线图|外形图|结构图))")
MODEL = re.compile(r"(?<![A-Za-z0-9])(?:SV|IS|MD|AM|IT|GL|H)\d{2,4}[A-Z0-9]*(?:-[A-Z0-9]+)*", re.I)
INTENT = {
    "nameplate": r"铭牌|型号命名|型号说明|型号怎么看|产品型号|看型号|查看型号|型号图",
    "wiring": r"接线|配线|端子|布线|引脚",
    "dimensions": r"外形|安装尺寸|尺寸图",
    "control": r"框图|控制原理|电流环|速度环|位置环|架构",
    "figure": r"截图|原图|示意图|图解|图示|看图|配图",
}


def lines_on(page):
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    return sorted([(pymupdf.Rect(line["bbox"]), "".join(span["text"] for span in line["spans"]).strip())
                   for block in blocks for line in block.get("lines", [])],
                  key=lambda entry: (entry[0].y0, entry[0].x0))


def categories(text):
    return {name for name, pattern in INTENT.items() if re.search(pattern, text, re.I)}


def graphic_boxes(graphics, band, width, height):
    return [rect & band for rect in graphics if rect.width <= width*1.07
            and rect.height < height*.67 and rect.intersects(band)
            and (rect & band).get_area() > 0]


def has_graphics(rectangles):
    if any(rect.width >= 20 and rect.height >= 16 for rect in rectangles):
        return True
    return len(rectangles) >= 12


def find_regions(page):
    bounds = page.rect * page.derotation_matrix
    lines = lines_on(page)
    anchors = [(box, text) for box, text in lines if len(text) <= 96 and
               (CAPTION.search(text) or HEAD.search(text))]
    if not anchors:
        return []
    pictures = [pymupdf.Rect(image["bbox"]) for image in page.get_image_info()]
    # Drawing paths can be thousands of strokes in a product illustration.
    # They guide bounds only. Rendering the PDF region composites paths and glyphs together.
    paths = [item["rect"] for item in page.get_drawings() if item["rect"].width >= 2 or item["rect"].height >= 2]
    graphics = [*paths, *pictures]
    regions = []
    for box, text in anchors:
        is_caption = bool(CAPTION.search(text))
        column_count = 3 if bounds.width >= 1000 and bounds.width > bounds.height else 1
        width = bounds.width / column_count
        left = int(box.x0 / width) * width
        right = min(left+width, bounds.x1)
        neighbors = [(rect, label) for rect, label in anchors
                     if left <= (rect.x0 + rect.x1) / 2 <= right and rect != box]
        if is_caption:
            above = [(rect, label) for rect, label in neighbors if rect.y0 < box.y0 - 7]
            previous = max(above, key=lambda item: item[0].y0, default=None)
            heading = previous[1] if previous and HEAD.search(previous[1]) else ""
            lower = box.y1
            upper = max(bounds.y0 + 18, box.y0 - min(320, bounds.height * .42))
            if previous:
                upper = max(upper, previous[0].y0 if heading else previous[0].y1 + 5)
            if heading and "铭牌" in heading:
                section = next(((rect, label) for rect, label in reversed(above) if label == "产品信息"), None)
                if section and 0 < previous[0].y0-section[0].y0 < 32:
                    upper = section[0].y0 + 7
        else:
            # An explicit figure caption is the stronger anchor. Use a title
            # by itself when the page has a graphics region directly below it.
            if any(CAPTION.search(label) and 10 < rect.y0-box.y0 < 300 for rect,label in neighbors):
                continue
            heading = text
            lower = min(bounds.y1 - 18, box.y1 + min(245, bounds.height*.32),
                        min((rect.y0-3 for rect,_ in neighbors if rect.y0>box.y1+8), default=bounds.y1))
            upper = box.y0
            if "铭牌" in heading and column_count == 1:
                lower = min(bounds.y1 - 25, min((rect.y0-3 for rect,_ in neighbors
                                                  if rect.y0>box.y1+8), default=bounds.y1))
        if lower - upper < 33 and not is_caption:
            continue
        band = pymupdf.Rect(left + 4, upper - 2, right - 4, lower + 1)
        graphic = graphic_boxes(graphics, band, width, bounds.height) if lower - upper >= 33 else []
        if is_caption and not has_graphics(graphic):
            # Some manuals set the figure label over the drawing.
            stop = min(bounds.y1 - 20, box.y1 + min(280, bounds.height*.35),
                       min((rect.y0-3 for rect,_ in neighbors if rect.y0>box.y1+7), default=bounds.y1))
            candidate = pymupdf.Rect(left+4,box.y0-3,right-4,stop)
            if candidate.height >= 34:
                below = graphic_boxes(graphics, candidate, width, bounds.height)
                if has_graphics(below):
                    band, graphic, heading = candidate, below, ""
        if not has_graphics(graphic):
            continue
        enclosing = pymupdf.Rect(box)
        # A title or caption fixes the vertical band. Ignore remote strokes,
        # full-height borders and horizontal separators at the band margins.
        for rect in graphic:
            enclosing |= rect
        if upper < box.y0 and (not is_caption or heading):
            enclosing.y0 = upper
        outside = [rect for rect, label in neighbors if heading and label == heading]
        for rect in outside:
            enclosing |= rect
        clip = pymupdf.Rect(enclosing.x0-6, enclosing.y0-3, enclosing.x1+6, enclosing.y1+2) & band
        if clip.width >= 42 and clip.height >= 34:
            regions.append((clip * page.rotation_matrix, text, heading))
    return regions


def scan():
    jobs = []
    for filename, meta in read_manifest().items():
        if Path(filename).suffix.lower() == ".pdf":
            jobs.append((manual_path(filename), meta["title"], "official", meta.get("url","")))
    for folder, source in ((ROOT / "汇川官方文档", "official"), (ROOT / "data/learning/textbooks", "textbook")):
        jobs.extend((path, path.stem, source, "") for path in folder.rglob("*.pdf"))
    cached = catalog()
    reusable = {}
    for item in cached.values():
        reusable.setdefault(item["path"], []).append(item)
    records = []
    for path, title, source, url in jobs:
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        stat = path.stat()
        signature = hashlib.sha256(json.dumps([LAYOUT_VERSION, stat.st_size, stat.st_mtime_ns, title, source, url],
                                              ensure_ascii=False).encode()).hexdigest()
        previous = reusable.get(relative, [])
        if previous and previous[0].get("signature") == signature:
            records.extend(previous)
            continue
        try:
            parsed = []
            with pymupdf.open(path) as doc:
                for page in doc:
                    for clip, caption, heading in find_regions(page):
                        bounds = [round(value,2) for value in clip]
                        raw = f"{path.name}:{page.number}:{bounds}"
                        identity = hashlib.sha256(raw.encode()).hexdigest()[:20]
                        parsed.append({"id":identity, "path":relative, "signature":signature, "filename":path.name,
                                        "title":title, "source":source, "page":page.number+1, "caption":caption,
                                        "heading":heading, "bbox":bounds, "device":device_for(title), "url":url})
            records.extend(parsed)
        except (RuntimeError, OSError, ValueError) as error:
            print(f"{path.name}: {error}")
    unique = {}
    for item in records:
        previous = unique.get(item["id"])
        if previous is None or CAPTION.search(item["caption"]):
            unique[item["id"]] = item
    records = list(unique.values())
    atomic_json(CATALOG, records)
    return records


@lru_cache(maxsize=1)
def load(modified):
    items = json.loads(CATALOG.read_text("utf-8"))
    return {item["id"]:item for item in items}


def catalog():
    return load(CATALOG.stat().st_mtime_ns) if CATALOG.exists() else {}


def recall(query, scope, sources, mode, limit=3):
    requested = categories(query)
    models = {value.upper() for value in MODEL.findall(query)} or set(scope)
    q_tokens = set(tokens(query))
    pages = {(item.get("filename"), item.get("page")) for item in sources}
    candidates = []
    for item in catalog().values():
        if item["source"] == "textbook" and mode != "learn":
            continue
        label = " ".join([item["caption"],item["heading"]])
        related = (item["filename"],item["page"]) in pages
        model_hit = any(re.search(rf"(?<![A-Z0-9]){re.escape(model)}(?![A-Z0-9-])", item["title"], re.I)
                        for model in models)
        topic = requested & categories(label) - {"figure"}
        overlap = len(q_tokens & set(tokens(label)))
        if models and not model_hit:
            continue
        if "nameplate" in requested and "nameplate" not in topic:
            continue
        if not (topic or (related and (overlap or "figure" in requested)) or overlap >= 2):
            continue
        if not requested and overlap < 2:
            continue
        score = 9*len(topic) + 6*model_hit + 3*related + min(overlap,5)
        candidates.append((score,item))
    ranked = sorted(candidates, key=lambda pair: (-pair[0],pair[1]["filename"],pair[1]["page"]))
    output = []
    seen = set()
    for score,item in ranked:
        key = (item["filename"], item["page"])
        if key in seen:
            continue
        seen.add(key)
        output.append({k:v for k,v in item.items() if k not in {"path","signature"}} |
                      {"image_url":f"/api/figures/{item['id']}.png", "score":score})
        if len(output) >= limit:
            break
    return output


def figure_evidence(items):
    for summary in items:
        item = catalog().get(summary["id"])
        if not item:
            continue
        path = ROOT / item["path"]
        if not path.is_file():
            continue
        try:
            with pymupdf.open(path) as doc:
                page = doc[item["page"]-1]
                clip = pymupdf.Rect(item["bbox"]) * page.derotation_matrix
                body = page.get_text(clip=clip,sort=True).strip()
        except (RuntimeError, ValueError, OSError, IndexError):
            continue
        if body:
            yield {"id":f"figure:{item['id']}", "source":item["source"], "filename":item["filename"],
                   "title":item["title"], "page":item["page"], "section":item["caption"], "url":item["url"],
                   "content":body[:1500]}


def render(identity):
    item = catalog().get(identity)
    if not item:
        return None
    path = ROOT / item["path"]
    if not path.is_file():
        return None
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / f"{identity}-{path.stat().st_mtime_ns}.png"
    if not dest.exists():
        with pymupdf.open(path) as doc:
            page = doc[item["page"]-1]
            clip = pymupdf.Rect(item["bbox"])
            zoom = min(3.8, 1600 / max(clip.width,clip.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom), clip=clip, alpha=False)
            # Remove only white padding beyond the bounds of rendered content.
            rgb = np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
            y,x = np.where(np.min(rgb,axis=2)<223)
            if x.size and y.size:
                bounds = pymupdf.IRect(max(0,int(x.min())-9), max(0,int(y.min())-9),
                                      min(pix.width,int(x.max())+10),min(pix.height,int(y.max())+10))
                trimmed = rgb[bounds.y0:bounds.y1,bounds.x0:bounds.x1].tobytes()
                pix = pymupdf.Pixmap(pymupdf.csRGB, bounds.width,bounds.height,trimmed,False)
            atomic = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")
            atomic.write_bytes(pix.tobytes("png"))
            atomic.replace(dest)
    return dest


if __name__ == "__main__":
    print(f"{len(scan())} figures")
