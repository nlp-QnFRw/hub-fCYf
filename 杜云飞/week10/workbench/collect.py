"""Collect the official public catalog and a bounded, restartable PDF batch."""
import argparse
import json
import re
import time
from collections import deque
from hashlib import sha256
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from .catalog import DEVICES, DOWNLOADS, OFFICIAL, SOLUTIONS
from .documents import MANUALS, english_name
from .index import ROOT, RUNTIME, read_manifest

DEST = RUNTIME / "public"
MEDIA = ROOT / "web" / "media"
GROUPS = {"servo": 13, "inverter": 7, "plc": 26, "hmi": 5, "io": 347}
INDUSTRY_IDS = {77, 76, 75, 74, 55, 67, 122, 58, 52, 53, 54, 51, 50, 108, 44, 45, 62, 60, 59}
EXCLUDED_STARS = {154, 159, 251, 219, 220, 224, 227, 228, 229}
ATTACHMENT = re.compile(r"https?://[^\s\"<>]+?\.pdf(?:\?[^\s\"<>]*)?|/[^\s\"<>]+?\.pdf", re.I)
FOREIGN = re.compile(r"英文|日文|韩文|英语|西语|English|(?:^|[-_ (])EN(?:[-_ .)]|$)", re.I)
CHINESE = re.compile(r"[\u3400-\u9fff]")


def foreign_document(title, url):
    return bool(FOREIGN.search(f"{title} {url}") or not CHINESE.search(title))


def official_url(value):
    absolute = urljoin(OFFICIAL, value)
    host = urlparse(absolute).hostname or ""
    return absolute if absolute.startswith("https://") and (host == "inovance.com" or host.endswith(".inovance.com")) else ""


class Collector:
    def __init__(self, delay):
        self.delay = max(1.5, delay)
        self.last_request = 0.0
        self.client = httpx.Client(timeout=httpx.Timeout(45, connect=12), headers={
            "User-Agent": "Mozilla/5.0 (compatible; LocalAutomationPortfolio/0.1)",
            "Referer": DOWNLOADS,
        })
        self.manifest = read_manifest()
        self.queue = {}
        self.robots = {}

    def get(self, url, **params):
        time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        response = self.client.get(url, params=params)
        if response.status_code == 429:
            raise SystemExit("官网返回 HTTP 429。采集已停止，待站点恢复后再运行。")
        return response

    def permitted(self, url):
        origin = f"https://{urlparse(url).netloc}"
        if origin not in self.robots:
            response = self.get(f"{origin}/robots.txt")
            if response.status_code >= 400 and response.status_code != 404:
                return False
            robot = RobotFileParser()
            robot.parse(response.text.splitlines() if response.status_code == 200 else [])
            self.robots[origin] = robot
        return self.robots[origin].can_fetch("LocalAutomationPortfolio", url)

    def api(self, path, **params):
        url = f"{OFFICIAL}/front/api/{path}"
        if not self.permitted(url):
            return {}
        try:
            response = self.get(url, **params)
            data = response.json() if response.status_code == 200 else {}
            if data.get("code") == 200:
                return data
            self.queue[url] = {"title": path, "url": url, "status": f"官网接口 {data.get('code', response.status_code)}"}
        except (httpx.HTTPError, ValueError) as exc:
            self.queue[url] = {"title": path, "url": url, "status": type(exc).__name__}
        return {}

    def save_text(self, filename, title, url, fragments, device=""):
        parts = []
        for name, html in fragments:
            if not isinstance(html, str) or not html.strip():
                continue
            soup = BeautifulSoup(html, "html.parser")
            for link in soup.find_all("a", href=True):
                if ".pdf" in link["href"].lower():
                    self.discover(link.get_text(strip=True) or title, link["href"], device)
            for match in ATTACHMENT.findall(html):
                self.discover(title, match, device)
            text = soup.get_text("\n", strip=True)
            if text:
                parts.append(f"## {name}\n\n{text}\n")
        if not parts:
            self.queue[url] = {"title": title, "url": url, "status": "图文方案，待图中内容识别"}
            return
        (DEST / filename).write_text(f"# {title}\n\n" + "\n".join(parts), "utf-8")
        self.manifest[filename] = {"title": title, "url": url, "device": device}

    def discover(self, title, value, device="", **metadata):
        url = official_url(value)
        if not url or ".pdf" not in url.lower() or foreign_document(title,url):
            return
        status = "待下载"
        if metadata.get("defaultAuth") not in (None, "", 0, "0") or metadata.get("isOpen") in (0, "0"):
            status = "需登录或授权"
        self.queue.setdefault(url, {"title": title, "url": url, "device": device, "status": status,
                                    "code": metadata.get("docCode"), "size": metadata.get("fileSize"),
                                    "english": metadata.get("docNameEn") or ""})

    def solutions(self, all_solutions):
        menu = self.api("solution/index").get("result") or []
        industries = [item for group in menu for item in (group.get("children") or []) if item["id"] in INDUSTRY_IDS]
        for item in industries if all_solutions else [item for item in industries if item["id"] in {58, 76, 77, 52, 122}]:
            data = self.api(f"solution/info/{item['id']}", showChannel=2)
            for group in data.get("result") or []:
                info = group.get("info") or {}
                if "id" not in info:
                    continue
                title = info.get("titleSlogan") or item["typeName"]
                self.save_solution(info, title, f"{OFFICIAL}/portal/solution?active={item['id']}")
        star = (self.api("solution/star").get("data") or {}).get("list", [])
        cards = []
        for item in star:
            if item["id"] in EXCLUDED_STARS:
                continue
            url = official_url("/portal" + item["solutionDetail"])
            if "/detail/" in url:
                detail = self.api(f"solution/info/detail/{item['id']}", showChannel=2).get("data") or {}
                item = {**item, **{key: value for key, value in detail.items() if value}}
            title = item["titleSlogan"]
            self.save_solution(item, title, url)
            if item.get("solutionDetailPic"):
                cards.append({"name": title, "url": url, "image": item["solutionDetailPic"]})
        for item in cards:
            if item["name"] == "龙门驱动平台":
                self.image(item["image"], "gantry.webp")
                break
        return [item["typeName"] for item in industries] + ["其他通用自动化"]

    def save_solution(self, item, title, url):
        self.save_text(f"solution-{item['id']}.md", title, url, [
            ("方案概览", item.get("titleDetail") or item.get("solutionSummary")),
            ("应用说明", item.get("solutionDetail") if not str(item.get("solutionDetail")).startswith("/") else ""),
            ("方案优势", item.get("solutionAdvantage")),
            ("系统架构", item.get("solutionStructure")),
        ])

    def image(self, value, filename):
        url = official_url(value)
        if not url or not self.permitted(url) or (MEDIA / filename).exists():
            return
        try:
            response = self.get(url)
            if (response.is_success and response.headers.get("content-type", "").startswith("image/")
                    and len(response.content) < 5_000_000):
                (MEDIA / filename).write_bytes(response.content)
                sources = MEDIA / "sources.json"
                media = json.loads(sources.read_text("utf-8")) if sources.exists() else {}
                media[filename] = url
                sources.write_text(json.dumps(media, ensure_ascii=False, indent=2), "utf-8")
        except httpx.HTTPError:
            pass

    def products(self):
        for device, group in GROUPS.items():
            models = DEVICES[device]["models"]
            result = self.api(f"product/type/list/{group}").get("product") or {}
            for items in result.values():
                if not isinstance(items, list):
                    continue
                for product in items:
                    title = product.get("productName") or ""
                    if not any(re.search(rf"\b{model}(?![a-z0-9])", title, re.I) for model in models):
                        continue
                    identity = product["productId"]
                    url = f"{OFFICIAL}/portal/product?typeId={group}&productId={identity}"
                    extra = []
                    try:
                        for field in json.loads(product.get("detailParams") or "[]"):
                            extra.append((field.get("title") or "产品特点", field.get("desc")))
                    except (TypeError, ValueError):
                        pass
                    self.save_text(f"product-{identity}.md", title, url, [
                        ("产品概述", product.get("productFunDetail")),
                        ("产品详情", product.get("productDetail")), *extra,
                    ], device)
                    for field in ("productMainPic", "pic", "coverPic", "productPic", "smallPic"):
                        value = product.get(field)
                        if not isinstance(value, str):
                            continue
                        if value.startswith("["):
                            try:
                                value = json.loads(value)[0]["url"]
                            except (KeyError, IndexError, ValueError):
                                continue
                        self.image(value.split(",")[0], f"{device}.webp")
                        if (MEDIA / f"{device}.webp").exists():
                            break

    def manuals(self, models, all_matches):
        queries = [(device, model) for device, group in DEVICES.items() for model in group["models"]
                   if (not models or model.upper() in models)]
        for device, model in queries:
            data = self.api("support/doc/search", key=model, showChannel=2).get("data") or {}
            for classes in data.values():
                if not isinstance(classes, dict):
                    continue
                for docs in classes.values():
                    for doc in docs if isinstance(docs, list) else []:
                        title, url = doc.get("docName") or "", doc.get("docUrl") or ""
                        if re.search(rf"\b{model}(?![a-z0-9])", title, re.I) or (
                            all_matches and re.search(rf"\b{model}(?![a-z0-9])", url, re.I)
                        ):
                            self.discover(title, url, device, **doc)

    def download(self, limit, max_bytes=180_000_000):
        previous = {item.get("catalog_url", item["url"]): name for name,item in self.manifest.items()
                    if item.get("type") == "pdf" and (MANUALS / name).is_file()}
        previous.update({item["url"]: name for name,item in self.manifest.items()
                         if item.get("type") == "pdf" and (MANUALS / name).is_file()})
        priority = lambda item: (not bool(re.search("用户|故障|调试|安装|使用", item["title"])),
                                 item.get("size") or 0)
        groups = {}
        for item in sorted(self.queue.values(), key=priority):
            if item.get("size") and foreign_document(item["title"],item["url"]):
                item["status"] = "外文资料 · 已排除"
                continue
            filename = previous.get(item.get("download_url") or item["url"])
            if filename:
                item["status"] = "已下载"
                item["filename"] = filename
            elif item["status"] in {"已下载","待下载"} or "404" in item["status"] or item["status"].startswith("超过"):
                item["status"] = "待下载"
            if item["status"] == "待下载":
                groups.setdefault(item.get("device", ""), deque()).append(item)
        candidates = []
        while any(groups.values()):
            for group in groups.values():
                if group:
                    candidates.append(group.popleft())
        downloaded = 0
        for item in candidates:
            url = item["url"]
            if limit and downloaded >= limit:
                break
            if (item.get("size") or 0) > max_bytes:
                item["status"] = f"超过 {max_bytes // 1_000_000} MB，待补录"
                continue
            try:
                hostpath = urlparse(url)
                candidates_urls = [url]
                if hostpath.hostname == "www.inovance.com" and hostpath.path.startswith("/filevault-ext/"):
                    candidates_urls.insert(0, url.replace("www.inovance.com/filevault-ext/", "newweb.inovance.com/owfile/", 1))
                filename = english_name(item["title"], item.get("code") or "", item.get("english", ""))
                if (MANUALS / filename).exists():
                    filename = f"{Path(filename).stem}-{sha256(url.encode()).hexdigest()[:8]}.pdf"
                temporary = MANUALS / (filename + ".part")
                for actual in candidates_urls:
                    item["status"] = self.save_pdf(actual, temporary, max_bytes)
                    if item["status"] != "HTTP 404 · 待核实":
                        break
                if item["status"] != "已下载":
                    continue
                temporary.replace(MANUALS / filename)
                item.update(filename=filename, download_url=actual)
                self.manifest[filename] = {**item, "type":"pdf", "catalog_url":url, "url":actual}
                downloaded += 1
                if downloaded % 10 == 0:
                    print(f"已新增 {downloaded} 份官网 PDF", flush=True)
            except (httpx.HTTPError, ValueError, OSError) as exc:
                item["status"] = type(exc).__name__

    def save_pdf(self, url, temporary, max_bytes):
        if not self.permitted(url):
            return "robots.txt 限制"
        time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        with self.client.stream("GET", url) as response:
            if response.status_code == 429:
                raise SystemExit("官网返回 HTTP 429。采集已停止。")
            if response.status_code in (401, 403, 302, 303, 307, 308):
                return f"需登录或人工核实 · HTTP {response.status_code}"
            if response.status_code != 200:
                return f"HTTP {response.status_code} · 待核实"
            pieces = response.iter_bytes()
            first = next(pieces, b"")
            if not first.startswith(b"%PDF-"):
                return "访问返回网页 · 待检查登录状态"
            with temporary.open("wb") as stream:
                stream.write(first)
                for block in pieces:
                    if stream.tell() + len(block) > max_bytes:
                        raise ValueError("文件超过本批大小上限")
                    stream.write(block)
        return "已下载"

    def report(self, industries):
        for name, value in [
            ("sources.json", self.manifest), ("catalog.json", {"industries": industries}),
            ("acquisition.json", list(self.queue.values())),
        ]:
            path = RUNTIME / name
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
            temporary.replace(path)

    def archive_foreign(self):
        storage = RUNTIME / "excluded"
        storage.mkdir(exist_ok=True)
        for filename,item in list(self.manifest.items()):
            original = MANUALS / filename
            if item.get("type") != "pdf" or not original.is_file() or not foreign_document(item["title"],item["url"]):
                continue
            original.replace(storage / filename)
            self.manifest.pop(filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=2)
    parser.add_argument("--limit", type=int, default=6, help="PDF 数量上限，0 处理全部已发现条目")
    parser.add_argument("--models", nargs="*", default=["SV660N", "MD500", "AM600", "H5U", "IT7000", "GL20"])
    parser.add_argument("--all-solutions", action="store_true")
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--resume", action="store_true", help="使用已发现的官网下载清单")
    parser.add_argument("--max-mb", type=int, default=180)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    MANUALS.mkdir(exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    collector = Collector(args.delay)
    industries = []
    try:
        if args.resume:
            previous = json.loads((RUNTIME / "acquisition.json").read_text("utf-8"))
            collector.queue = {item["url"]:item for item in previous}
            industries = json.loads((RUNTIME / "catalog.json").read_text("utf-8")).get("industries", [])
        else:
            industries = collector.solutions(args.all_solutions)
            collector.products()
            collector.manuals(set() if args.all_models else {word.upper() for word in args.models}, args.all_models)
        collector.archive_foreign()
        collector.download(args.limit, args.max_mb * 1_000_000)
    finally:
        collector.report(industries)
        collector.client.close()
    print(json.dumps({"official_files": len(collector.manifest), "statuses": {
        status: sum(item["status"] == status for item in collector.queue.values())
        for status in sorted({item["status"] for item in collector.queue.values()})
    }}, ensure_ascii=False))


if __name__ == "__main__":
    main()
