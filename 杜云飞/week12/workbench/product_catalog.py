"""Build the offline product-card catalog from the public automation directory."""
import json
import re
from collections import defaultdict

from .catalog import DEVICES, OFFICIAL
from .collect import Collector, official_url
from .index import ROOT, RUNTIME

SNAPSHOT = ROOT / "data" / "products.json"
MODEL = re.compile(r"(?<![A-Z0-9-])[A-Z][A-Z0-9-]{3,43}(?![A-Z0-9-])")
# The family and SKU formats below occur in the official product images or document inventory.
VARIANTS = {"SV660": ["SV660A", "SV660C", "SV660F", "SV660N", "SV660P"]}
VERIFIED_MODELS = {
    "H5U": {"H5U-1614MTD-A8": "https://icup.inovance.com/Content/pdf/exam3.pdf"},
    "IT7000": {
        "IT7100E-INT": f"{OFFICIAL}/global/content/details_816_556335.html",
        "IT7070T-INT": f"{OFFICIAL}/global/content/details_816_556337.html",
    },
}
FEATURED = {263, 270, 75, 52, 54, 47, 489, 320, 53, 55, 492, 72, 74}
GROUP_KEYS = {7:"inverter",13:"servo",26:"plc",5:"hmi",347:"io"}


def snapshot():
    return json.loads(SNAPSHOT.read_text("utf-8")) if SNAPSHOT.exists() else []


def variants_from_downloads(collector, records):
    models = {re.match(r"^[A-Z]+\d+", model)[0] for group in DEVICES.values() for model in group["models"]}
    for family in sorted(models):
        data = collector.api("support/doc/search", key=family, showChannel=2).get("data") or {}
        for group in data.values():
            if not isinstance(group, dict):
                continue
            for entries in group.values():
                for item in entries if isinstance(entries, list) else []:
                    code = (item.get("specModel") or "").strip().upper()
                    suffix = code[len(family):] if code.startswith(family) else ""
                    if not suffix or suffix[0].isdigit() or len(suffix) < 2 or not MODEL.fullmatch(code):
                        continue
                    source = official_url(item["docUrl"]) if item.get("docUrl") else ""
                    if source:
                        records[family][code] = source


def make_catalog():
    collector = Collector(1.6)
    records = defaultdict(dict)
    inventory = RUNTIME / "acquisition.json"
    for item in json.loads(inventory.read_text("utf-8")) if inventory.exists() else []:
        if item.get("status") == "英文证书 · 已排除":
            continue
        for model in MODEL.findall(item["title"].upper()):
            for family in re.findall(r"^[A-Z]+\d+", model):
                if (len(model) > len(family) and not model.endswith(("-INT", "-PLUS"))
                        and not re.search(r"(?:MD|IS|SV|AM)\d{3}", model[len(family):])):
                    records[family].setdefault(model, item["url"])

    result = []
    try:
        variants_from_downloads(collector, records)
        tree = collector.api("product/type/tree").get("data") or []
        automation = next(group for group in tree if group["id"] == 1)
        for group in automation.get("children") or []:
            identity = group["id"]
            devices = collector.api(f"product/type/list/{identity}").get("product") or {}
            seen = set()
            for products in devices.values():
                for product in products if isinstance(products, list) else []:
                    product_id = product["productId"]
                    title = (product.get("productName") or "").strip()
                    if product_id in seen or not title or str(product.get("isPublish")) == "0":
                        continue
                    seen.add(product_id)
                    label = re.sub(r"\s*系列$", "", (product.get("title1") or title).strip())
                    family = label.upper()
                    url = f"{OFFICIAL}/portal/product/details?productId={product_id}"
                    models = {variant: url for variant in VARIANTS.get(family, [])}
                    models.update(records.get(family, {}))
                    models.update(VERIFIED_MODELS.get(family, {}))
                    explicit = product.get("productModel")
                    if isinstance(explicit, str):
                        models.update((value, url) for value in MODEL.findall(explicit.upper())
                                      if any(char.isdigit() for char in value) and value != family)
                    photo = ""
                    if product_id in FEATURED and product.get("productMainPic"):
                        photo = f"product-{product_id}.webp"
                        collector.image(product["productMainPic"].split(",")[0], photo)
                        if not (ROOT / "web" / "media" / photo).exists():
                            photo = ""
                    result.append({"id": str(product_id), "code": label, "title": title,
                                   "group": group["typeName"], "device": GROUP_KEYS.get(identity, ""),
                                   "image": photo, "url": url,
                                   "models": [{"code": value, "url": models[value]} for value in sorted(models)]})
    finally:
        collector.client.close()
    if not result:
        raise RuntimeError("公开产品目录为空")
    result.sort(key=lambda row: (int(row["id"]) not in FEATURED, row["group"], row["code"]))
    temporary = SNAPSHOT.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(SNAPSHOT)
    print(f"{len(result)} series, {sum(len(item['models']) for item in result)} model entries")


if __name__ == "__main__":
    make_catalog()
