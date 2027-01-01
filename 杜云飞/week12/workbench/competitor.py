"""竞品信息库：抓取、证据校验、差异追踪与替换方案报告。

用法：
  python -m workbench.competitor fetch           抓取官网页面 → 校验证据短语 → 更新快照与变更日志
  python -m workbench.competitor report          生成对比与替换方案 Markdown 报告
  python -m workbench.competitor run             fetch + report（默认）
  python -m workbench.competitor status          查看当前竞品库状态
  python -m workbench.competitor diff A.json B.json   对比两份快照

数据文件：
  data/competitors/siemens.json        竞品库（结构化字段 + 证据短语 + 来源）
  data/competitors/mappings.json       汇川对标数据、竞品对比、替换方案
  data/competitors/snapshots/*.json    按日快照（用于差异追踪）
  data/competitors/changelog.jsonl     追加式变更日志
  data/competitors/reports/*.md        生成的可读报告
  .runtime/competitor/raw/             抓取原文缓存（html + 纯文本）
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competitors"
SNAPSHOTS = DATA / "snapshots"
REPORTS = DATA / "reports"
ASSETS = DATA / "assets"
RAW = ROOT / ".runtime" / "competitor" / "raw"
CHANGELOG = DATA / "changelog.jsonl"

# 每个产品挑图时优先匹配的 URL/文件名关键词（官方 CDN 文件名自带系列名）
IMAGE_KEYS = {
    "siemens_sinamics_v90": ["v90"],
    "siemens_sinamics_s200": ["s200"],
    "siemens_sinamics_g120c": ["g120c"],
    "siemens_sinamics_g120x": ["g120x"],
    "siemens_sinamics_v20": ["v20"],
    "siemens_simatic_s7_1200": ["s7-1200-g2", "s7-1200", "s71200g2"],
    "siemens_simatic_s7_200_smart": ["s7-200", "cpu-module"],
    "siemens_ktp700_basic": ["ktp700"],
    "siemens_simatic_et200sp": ["et-200sp", "et200sp"],
}
IMAGE_URL = re.compile(r"https?://[^\"'<>\\\s]+?\.(?:jpg|jpeg|png|webp)(?:\?[^\"'<>\\\s]*)?", re.I)
IMAGE_BAD = ("logo", "placeholder", "favicon", "sprite", "s210", "s120", "s7-1500", "smart-access",
             "iop-2", "cloudconnector", "cybersecurity", "security-concept", "certificate", "epdhi", "epdlo", "icon")

UA_TOKEN = "LocalAutomationCompetitorWatch"
UA = f"Mozilla/5.0 (compatible; {UA_TOKEN}/0.1; local research)"
REQUEST_DELAY = 1.5
TIMEOUT = httpx.Timeout(40, connect=12)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def normalize(text: str) -> str:
    """统一空白，供证据短语做包含判断。"""
    return re.sub(r"\s+", " ", text or "").strip()


def clean_html(html: str) -> str:
    """去掉脚本/样式后的页面可读文本。"""
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(["script", "style", "noscript", "svg"]):
        node.decompose()
    return normalize(soup.get_text(" "))


def read_json(path: Path):
    return json.loads(path.read_text("utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf-8")


def snapshot_path(brand: str) -> Path:
    return DATA / f"{brand}.json"


def latest_snapshot(brand: str, exclude: Path | None = None) -> Path | None:
    """找到当前品牌最新的历史快照文件（排除当天将要写入的那份）。"""
    files = sorted(SNAPSHOTS.glob(f"{brand}-*.json"))
    files = [f for f in files if exclude is None or f.resolve() != exclude.resolve()]
    return files[-1] if files else None


def append_changelog(entry: dict) -> None:
    CHANGELOG.parent.mkdir(parents=True, exist_ok=True)
    with CHANGELOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _robots(client: httpx.Client, url: str, cache: dict[str, RobotFileParser | None]) -> bool:
    """按 robots.txt 判断是否允许抓取；读不到 robots 时保守拒绝。"""
    origin = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    if origin not in cache:
        try:
            response = client.get(f"{origin}/robots.txt")
            if response.status_code >= 400 and response.status_code != 404:
                cache[origin] = None
            else:
                parser = RobotFileParser()
                parser.parse(response.text.splitlines() if response.status_code == 200 else [])
                cache[origin] = parser
        except httpx.HTTPError:
            cache[origin] = None
    parser = cache[origin]
    return bool(parser and parser.can_fetch(UA_TOKEN, url))


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", text).strip("-")[:80] or "page"


def image_candidates(htmls: list[str], product_id: str) -> list[str]:
    """从产品页 HTML 中提取候选产品图 URL，按系列关键词打分排序。"""
    keys = IMAGE_KEYS.get(product_id, [])
    urls: set[str] = set()
    for html in htmls:
        text = html_lib.unescape(html)
        for match in IMAGE_URL.finditer(text):
            url = match.group(0).replace("\\u002F", "/").rstrip("\\,);")
            # 图片 CDN 对非浏览器 TLS 指纹不稳定，官方资源在同一路径的 assets.new.siemens.com 有镜像
            url = url.replace("https://images.sw.cdn.siemens.com/", "https://assets.new.siemens.com/")
            if any(bad in url.lower() for bad in ("logo", "placeholder", "favicon", "sprite", "icon")):
                continue
            urls.add(url)

    def score(url: str) -> int:
        lower = url.lower()
        value = sum(20 for key in keys if key in lower)
        if "product" in lower:
            value += 4
        if any(word in lower for word in ("promo", "family", "system", "device")):
            value += 2
        value -= sum(30 for bad in IMAGE_BAD if bad in lower)
        return value

    return sorted(urls, key=lambda url: (-score(url), len(url)))[:8] if any(score(u) >= 10 for u in urls) else []


def _download_binary(client: httpx.Client, url: str) -> tuple[bytes | None, str]:
    """下载二进制图片：优先 httpx，遇到 TLS 握手失败时退回系统 curl。"""
    try:
        response = client.get(url)
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if response.status_code == 200 and content_type.startswith("image/") and len(response.content) >= 2000:
            return response.content, content_type
    except httpx.HTTPError:
        pass
    curl = shutil.which("curl")
    if not curl:
        return None, ""
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "image"
        try:
            proc = subprocess.run(
                [curl, "-sL", "--max-time", "45", "-A", UA, "-o", str(output), "-w", "%{http_code} %{content_type}", url],
                capture_output=True, text=True, timeout=60,
            )
            head = proc.stdout.strip().split(" ", 1)
            status = head[0] if head else ""
            content_type = (head[1] if len(head) > 1 else "").split(";")[0].strip().lower()
            if status == "200" and content_type.startswith("image/") and output.exists() and output.stat().st_size >= 2000:
                return output.read_bytes(), content_type
        except (OSError, subprocess.SubprocessError):
            return None, ""
    return None, ""


def _save_image(client: httpx.Client, product: dict, htmls: list[str], brand: str, stamp: str) -> dict | None:
    """下载评分最高且可用的产品图，保存到 data/competitors/assets/<brand>/。"""
    candidates = [url for url in image_candidates(htmls, product["id"])
                  if sum(20 for key in IMAGE_KEYS.get(product["id"], []) if key in url.lower()) > 0]
    directory = ASSETS / brand
    directory.mkdir(parents=True, exist_ok=True)
    for url in candidates[:6]:
        data, content_type = _download_binary(client, url)
        if not data:
            continue
        ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(content_type, "jpg")
        filename = f"{_slug(product['id'])}.{ext}"
        (directory / filename).write_bytes(data)
        return {"url": url, "path": f"{brand}/{filename}", "sha": hashlib.sha256(data).hexdigest()[:12],
                "bytes": len(data), "content_type": content_type, "fetched_at": stamp}
    return None


def fetch(brand: str = "siemens", delay: float = REQUEST_DELAY) -> dict:
    """抓取全部官方来源 → 校验证据短语 → 写快照与 changelog。"""
    data_path = snapshot_path(brand)
    snapshot = read_json(data_path)
    raw_dir = RAW / brand
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = now()
    previous_path = latest_snapshot(brand, exclude=SNAPSHOTS / f"{brand}-{today()}.json")
    previous = read_json(previous_path) if previous_path else None
    previous_by_id = {p["id"]: p for p in (previous or {}).get("products", [])}

    changes: list[dict] = []
    robots_cache: dict[str, RobotFileParser | None] = {}
    total_ok = total_sources = 0
    missing_all: dict[str, list[str]] = {}

    with httpx.Client(headers={"User-Agent": UA}, timeout=TIMEOUT, follow_redirects=True) as client:
        for product in snapshot["products"]:
            texts: list[str] = []
            htmls: list[str] = []
            ok = 0
            for index, source in enumerate(product.get("sources", [])):
                if not source.get("fetch", True):
                    continue
                total_sources += 1
                url = source["url"]
                source["fetched_at"] = stamp
                try:
                    if not _robots(client, url, robots_cache):
                        source.update({"http_status": None, "error": "robots_disallowed"})
                        continue
                    time.sleep(delay)
                    response = client.get(url)
                    source["http_status"] = response.status_code
                    if response.status_code != 200:
                        source["error"] = f"http_{response.status_code}"
                        continue
                    text = clean_html(response.text)
                    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
                    slug = f"{_slug(product['id'])}-{index}-{_slug(urlparse(url).path or urlparse(url).netloc)}"
                    (raw_dir / f"{slug}.html").write_text(response.text, "utf-8")
                    (raw_dir / f"{slug}.txt").write_text(text, "utf-8")
                    source.update({"content_hash": digest, "chars": len(text), "error": None})
                    texts.append(text)
                    htmls.append(response.text)
                    ok += 1
                except httpx.HTTPError as exc:
                    source.update({"http_status": None, "error": type(exc).__name__})
                except Exception as exc:  # 单个来源失败不拖垮整批
                    source.update({"http_status": None, "error": f"{type(exc).__name__}: {exc}"[:120]})
            total_ok += ok
            combined = normalize(" ".join(texts))
            checks = product.get("checks", [])
            missing = [quote for quote in checks if normalize(quote) not in combined]
            product["last_fetch"] = {
                "at": stamp,
                "sources_ok": ok,
                "sources_fetched": sum(1 for s in product.get("sources", []) if s.get("fetch", True)),
                "checks_total": len(checks),
                "checks_missing": missing,
                "status": "ok" if not missing and ok == sum(1 for s in product.get("sources", []) if s.get("fetch", True)) else "needs_review",
            }
            if missing:
                missing_all[product["id"]] = missing

            prior = previous_by_id.get(product["id"])
            old_image = (prior or {}).get("image") or {}
            new_image = _save_image(client, product, htmls, brand, stamp)
            if new_image:
                product["image"] = new_image
                product["image_note"] = ""
            else:
                product["image"] = product.get("image") or None
                product["image_note"] = "官方页面未找到可识别的产品图，或图片下载失败"

            if prior:
                if (old_image.get("sha") != (product.get("image") or {}).get("sha")) and product.get("image"):
                    changes.append({"type": "image_changed", "product": product["id"],
                                    "old": old_image.get("sha"), "new": product["image"].get("sha")})
            if prior:
                changed_keys = [key for key in ("specs", "checks", "highlights", "lifecycle", "positioning")
                                if prior.get(key) != product.get(key)]
                if changed_keys:
                    changes.append({"type": "facts_changed", "product": product["id"], "keys": changed_keys})
                for old_src, new_src in zip(prior.get("sources", []), product.get("sources", [])):
                    if old_src.get("url") == new_src.get("url") and old_src.get("content_hash") != new_src.get("content_hash"):
                        changes.append({"type": "source_changed", "product": product["id"], "url": new_src.get("url"),
                                        "old_hash": old_src.get("content_hash"), "new_hash": new_src.get("content_hash")})
                old_missing = set((prior.get("last_fetch") or {}).get("checks_missing") or [])
                new_missing = [q for q in missing if q not in old_missing]
                if new_missing:
                    changes.append({"type": "evidence_missing", "product": product["id"], "quotes": new_missing})

    snapshot["updated_at"] = today()
    snapshot["meta"] = {**snapshot.get("meta", {}), "last_fetch_at": stamp, "last_brand": brand}
    write_json(data_path, snapshot)
    dated = SNAPSHOTS / f"{brand}-{today()}.json"
    write_json(dated, snapshot)

    if previous is None:
        append_changelog({"at": stamp, "brand": brand, "type": "baseline", "products": len(snapshot["products"]),
                          "checks_missing": missing_all})
    else:
        for change in changes:
            append_changelog({"at": stamp, "brand": brand, **change})

    return {
        "brand": brand, "at": stamp, "products": len(snapshot["products"]),
        "sources_ok": total_ok, "sources_fetched": total_sources,
        "checks_missing": missing_all, "changes": changes,
        "snapshot": str(dated), "previous": str(previous_path) if previous_path else None,
    }


def brief(brand: str = "siemens") -> str:
    """给 harness 注入的竞品库摘要（尽量短，够模型做对比与替换判断）。"""
    snapshot = read_json(snapshot_path(brand))
    mappings = read_json(DATA / "mappings.json")
    refs = mappings.get("inovance_ref", {})
    products = snapshot["products"]
    meta = snapshot.get("meta") or {}
    need_review = [p["series"] for p in products if (p.get("last_fetch") or {}).get("status") != "ok"]
    lines = [
        f"【竞品库摘要】品牌：{snapshot.get('brand_cn', brand)}；快照日期：{snapshot.get('updated_at')}；"
        f"最近抓取：{meta.get('last_fetch_at', '未抓取')}；系列数：{len(products)}；"
        f"待复核：{'、'.join(need_review) or '无'}。",
        "产品速查（未列字段即未核，不得补全）：",
    ]
    for product in products:
        specs = product.get("specs", {})
        keys = ["power_range", "voltage", "comms", "display", "memory", "io", "software"]
        summary = "；".join(f"{k}={specs[k]}" for k in keys if specs.get(k))
        life = (product.get("lifecycle") or {}).get("label", "未标注")
        lines.append(f"- [{product['category_cn']}] {product['series']}｜{summary}｜生命周期：{life}")
    lines.append("汇川对标速查（来自项目内官方手册/产品目录，具体型号按样本核对）：")
    for ref in refs.values():
        specs = ref.get("specs", {})
        keys = ["power_range", "comms", "encoder", "safety", "axes", "io", "memory", "display", "protocols", "form", "bus"]
        summary = "；".join(f"{k}={specs[k]}" for k in keys if specs.get(k))
        lines.append(f"- {ref['series']}（{ref['category']}）：{summary}")
    lines.append("对标与替换口径：")
    for item in mappings.get("comparisons", []):
        inovance = " / ".join(refs[r]["series"] for r in item["inovance_ref"] if r in refs)
        risks = "；".join(item.get("risks", [])[:2])
        lines.append(f"- {item['siemens_series']} → {inovance}｜{item['verdict']}（置信度{item['confidence']}）｜风险：{risks}")
    lines.append("场景替换方案：")
    for route in mappings.get("replacement_routes", []):
        lines.append(f"- {route['scenario']} → {' + '.join(route['recommend'])}")
    lines.append("使用要求：只引用本摘要与用户给定信息；每个结论带抓取日期与来源；写“未核”而不是猜数字；"
                 "最近抓取超过 7 天或待复核时先提示用户运行 `python -m workbench.competitor run`。")
    return "\n".join(lines)


def _spec_summary(product: dict) -> str:
    specs = product.get("specs", {})
    keys = ["power_range", "voltage", "comms", "control", "axes", "io", "memory", "display", "system_type",
            "form", "bus", "protocols", "software", "safety", "features", "encoder", "positioning"]
    return "；".join(str(specs[k]) for k in keys if specs.get(k)) or "—"


def report(brand: str = "siemens") -> Path:
    """根据竞品库、对标映射与最近抓取结果生成 Markdown 报告。"""
    snapshot = read_json(snapshot_path(brand))
    mappings = read_json(DATA / "mappings.json")
    refs = mappings.get("inovance_ref", {})
    report_date = today()
    products = snapshot["products"]
    lines: list[str] = []
    stamp = (snapshot.get("meta") or {}).get("last_fetch_at") or "尚未抓取"

    def add(text: str = "") -> None:
        lines.append(text)

    add(f"# 西门子竞品库、对比与替换方案（{report_date}）")
    add()
    add(f"> 数据来源：西门子中国官网产品页 / 官方参数门户 / 西门子工业商城技术数据；汇川侧来自项目内官方手册切片与 `data/products.json`。抓取时间：{stamp}。")
    add("> 结论性质：售前初筛。替换前须逐项核验功率段、通讯接口、功能安全与认证；标“未核”的字段不得当作承诺。")
    add()
    add("## 1. 本期概览")
    add()
    status_rows = []
    bad = 0
    for product in products:
        state = product.get("last_fetch") or {}
        missing = state.get("checks_missing") or []
        if missing or state.get("status") != "ok":
            bad += 1
        status_rows.append(f"| {product['category_cn']} | {product['series']} | {state.get('status', '未抓取')} | "
                           f"{state.get('checks_total', 0) - len(missing)}/{state.get('checks_total', 0)} | "
                           f"{'、'.join(missing) or '—'} |")
    add(f"- 覆盖产品系列：{len(products)} 个；证据短语全部命中的系列：{len(products) - bad} 个；需复核：{bad} 个。")
    add(f"- 快照文件：`data/competitors/snapshots/{brand}-{report_date}.json`；变更日志：`data/competitors/changelog.jsonl`。")
    add()
    add("| 类别 | 系列 | 校验状态 | 命中/总数 | 缺失短语 |")
    add("|---|---|---|---|---|")
    lines.extend(status_rows)
    add()

    add("## 2. 西门子产品矩阵")
    add()
    add("| 类别 | 系列 | 定位 | 关键规格 | 生命周期 |")
    add("|---|---|---|---|---|")
    for product in products:
        life = product.get("lifecycle") or {}
        add(f"| {product['category_cn']} | {product['series']} | {product['positioning']} | {_spec_summary(product)} | "
            f"{life.get('label', '—')}：{life.get('note', '—')} |")
    add()

    add("## 2.1 产品图（抓自官方页面）")
    add()
    add("| 系列 | 官方产品图 | 说明 |")
    add("|---|---|---|")
    for product in products:
        image = product.get("image") or {}
        if image.get("path"):
            alt = product["series"].replace("|", "/")
            add(f"| {product['series']} | ![{alt}](../assets/{image['path']}) | 抓取于 {image.get('fetched_at')}，{image.get('bytes', 0)} 字节，sha `{image.get('sha')}` |")
        else:
            add(f"| {product['series']} | 未采集 | {product.get('image_note') or '—'} |")
    add()

    add("## 3. 竞品对比（西门子 vs 汇川）")
    add()
    for index, item in enumerate(mappings.get("comparisons", []), 1):
        inovance_names = " / ".join(refs[r]["series"] for r in item["inovance_ref"] if r in refs)
        cat_cn = {"servo": "伺服驱动", "inverter": "变频器", "plc": "PLC / 控制器", "hmi": "人机界面", "io": "远程 I/O"}.get(item["category"], item["category"])
        add(f"### 3.{index} {cat_cn}：{item['siemens_series']} vs {inovance_names} —— {item['verdict']}（置信度：{item['confidence']}）")
        add()
        add("| 西门子要点 | 汇川要点 |")
        add("|---|---|")
        for left, right in zip(item.get("siemens_edge", []), item.get("inovance_edge", []) + [""] * 10):
            add(f"| {left} | {right} |")
        if len(item.get("inovance_edge", [])) > len(item.get("siemens_edge", [])):
            for right in item["inovance_edge"][len(item.get("siemens_edge", [])):]:
                add(f"| — | {right} |")
        add()
        add("**主要风险与待核验项：**")
        for risk in item.get("risks", []):
            add(f"- {risk}")
        add()
        add("**迁移步骤：**")
        for step_no, step in enumerate(item.get("migration_steps", []), 1):
            add(f"{step_no}. {step}")
        add()

    add("## 4. 替换方案（按场景）")
    add()
    add("| 场景 | 推荐组合 | 依据 | 主要风险 |")
    add("|---|---|---|---|")
    for route in mappings.get("replacement_routes", []):
        add(f"| {route['scenario']} | {' + '.join(route['recommend'])} | {route['why']} | {route['risk']} |")
    add()
    for route in mappings.get("replacement_routes", []):
        add(f"### {route['scenario']}")
        add(f"- 推荐：{' + '.join(route['recommend'])}")
        if route.get("alternative"):
            alternatives = route["alternative"]
            add(f"- 备选：{'；'.join(alternatives) if isinstance(alternatives, list) else alternatives}")
        add(f"- 依据：{route['why']}")
        add(f"- 风险：{route['risk']}")
        add(f"- 验收项：{'；'.join(route.get('verify', []))}")
        add()

    add("## 5. 不建议或高门槛场景")
    add()
    for item in mappings.get("not_recommended", []):
        add(f"- **{item['scenario']}**：{item['reason']}")
    add()

    add("## 6. 汇川对标产品速查")
    add()
    add("| 系列 | 类别 | 关键规格 |")
    add("|---|---|---|")
    for ref_id, ref in refs.items():
        category = {"servo": "伺服驱动", "inverter": "变频器", "plc": "PLC / 控制器", "hmi": "人机界面", "io": "远程 I/O"}.get(ref["category"], ref["category"])
        add(f"| {ref['series']} | {category} | {_spec_summary({'specs': ref.get('specs', {})})} |")
    add()

    add("## 7. 数据限制")
    add()
    add("- 抓取对象为西门子公开官网页面/官方参数门户/商城技术数据；价格、交期、区域库存不在采集范围。")
    add("- `fetch: false` 的来源（如 G120X 官方 PDF 样本、V90 生命周期商城页）为人工核对的补充证据，不参与自动校验；下单前请以官方最新资料为准。")
    add("- 汇川侧规格来自入库手册与产品目录快照，功率段/选型型号请以最新选型样本核对。")
    add()
    add("## 8. 来源清单")
    add()
    for product in products:
        add(f"### {product['series']}")
        for source in product.get("sources", []):
            state = "已抓取" if source.get("http_status") == 200 else (source.get("error") or "未抓取")
            add(f"- [{source['title']}]({source['url']}) — {state}，hash `{source.get('content_hash') or '—'}`，抓取于 {source.get('fetched_at') or '—'}")
        life = product.get("lifecycle") or {}
        if life.get("source_url"):
            add(f"- [生命周期依据]({life['source_url']}) — {life.get('note', '')}（{life.get('verified_by', '人工')}核对 {life.get('verified_at', '')}）")
        add()

    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{brand}-{report_date}.md"
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path


def status(brand: str = "siemens") -> None:
    snapshot = read_json(snapshot_path(brand))
    print(f"品牌：{snapshot.get('brand_cn', brand)}（{brand}）  更新：{snapshot.get('updated_at')}  最近抓取：{(snapshot.get('meta') or {}).get('last_fetch_at')}")
    for product in snapshot["products"]:
        state = product.get("last_fetch") or {}
        missing = state.get("checks_missing") or []
        print(f"  [{product['category_cn']}] {product['series']:<32} {state.get('status', '未抓取'):<12} "
              f"缺失校验：{len(missing)}")


def diff_files(old_path: str, new_path: str) -> None:
    """对比两份快照中每个产品的结构化字段与来源 hash。"""
    old, new = read_json(Path(old_path)), read_json(Path(new_path))
    old_by_id = {p["id"]: p for p in old.get("products", [])}
    for product in new.get("products", []):
        prior = old_by_id.get(product["id"])
        if not prior:
            print(f"+ 新增产品 {product['series']}")
            continue
        for key in ("specs", "checks", "highlights", "lifecycle", "positioning"):
            if prior.get(key) != product.get(key):
                print(f"~ {product['series']} 字段变化：{key}")
        for old_src, new_src in zip(prior.get("sources", []), product.get("sources", [])):
            if old_src.get("content_hash") != new_src.get("content_hash"):
                print(f"~ {product['series']} 来源内容变化：{new_src['url']} ({old_src.get('content_hash')} → {new_src.get('content_hash')})")
    new_ids = {p["id"] for p in new.get("products", [])}
    for product_id in old_by_id:
        if product_id not in new_ids:
            print(f"- 删除产品 {product_id}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="西门子竞品库：抓取、校验、报告")
    sub = parser.add_subparsers(dest="command")
    for name in ("fetch", "report", "run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--brand", default="siemens")
    p_diff = sub.add_parser("diff")
    p_diff.add_argument("old")
    p_diff.add_argument("new")
    args = parser.parse_args(argv)
    command = args.command or "run"

    if command == "diff":
        diff_files(args.old, args.new)
        return 0
    if command == "status":
        status(args.brand)
        return 0
    if command in ("fetch", "run"):
        result = fetch(args.brand)
        print(f"抓取完成：{result['products']} 个系列，{result['sources_ok']}/{result['sources_fetched']} 个来源成功；"
              f"校验缺失 {sum(len(v) for v in result['checks_missing'].values())} 条；变化 {len(result['changes'])} 项")
        for product_id, quotes in result["checks_missing"].items():
            print(f"  需复核 {product_id}: {'、'.join(quotes)}")
        print(f"  快照：{result['snapshot']}")
        if command == "fetch":
            return 0
    if command in ("report", "run"):
        path = report(args.brand)
        print(f"报告已生成：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
