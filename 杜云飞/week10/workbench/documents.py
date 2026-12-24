"""English PDF filenames and migration of existing local references."""
import hashlib
import json
import re
import shutil
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / ".runtime"
PUBLIC = RUNTIME / "public"
MANUALS = PUBLIC / "manuals"
NAMES = {
    "19010259":"am600-ps2-power-supply-user-manual",
    "19010260":"am600-4ad-analog-input-user-manual",
    "19010261":"am600-4da-analog-output-user-manual",
    "19010264":"am600-rtu-cop-canopen-module-user-manual",
    "19010267":"am600-1600end-digital-input-user-manual",
    "19010268":"am600-rtu-ect-ethercat-module-user-manual",
    "19010308":"am600-0016etn-digital-output-user-manual",
    "19010309":"am600-0016er-digital-output-user-manual",
    "19010353":"md500-azj-a3t10-cabinet-rail-installation-guide",
    "19010393":"am600-rtu-dp-communication-module-user-manual",
    "19010474":"am600-temperature-sensing-expansion-user-manual",
    "19010475":"am600-4pt-temperature-module-user-manual",
    "19010476":"am600-0032etn-digital-output-user-manual",
    "19010477":"am600-3200end-digital-input-user-manual",
    "19010546":"am600-0808etne-ethercat-io-user-manual",
    "19010547":"am600-1616etne-ethercat-io-user-manual",
    "19010644":"am600-2hce-ethercat-counter-user-manual",
    "19010645":"am600-4pme-ethercat-positioning-user-manual",
    "19010700":"am600-4pm-local-pulse-positioning-user-manual",
    "19011049":"md500-wire-drawing-inverter-user-manual",
    "PS00001781":"sv660n-servo-function-guide-cn-d01",
    "PS00004141":"sv660p-c-ps-servo-user-manual-cn-a04",
    "PS00005512":"sv660n-servo-user-manual-cn-d01",
    "PS00008477":"md520-pg-s1-sincos-encoder-card-user-manual",
    "KCC-00012444":"sv660p-size-b-kcc-certificate",
    "KCC-00012445":"sv660-size-c-kcc-certificate",
    "KCC-00012446":"sv660-size-d-kcc-certificate",
    "KCC-00012448":"sv660p-size-e-kcc-certificate",
    "KCC-00012450":"sv660n-size-b-kcc-certificate",
    "KCC-00012917":"sv660p-size-a-kcc-certificate",
    "00012773":"it7000-ul-certificate",
    "00021172":"it7000-ul-cul-certificate",
}


def english_name(title, code="", english=""):
    found = next((slug for key, slug in NAMES.items() if key in code), "")
    if found:
        return found + ".pdf"
    safe = lambda text: re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if english and re.search(r"[A-Za-z]", english):
        return safe(english)[:110] + ".pdf"
    models = re.findall(r"\b[A-Z]{1,8}\d[A-Z\d-]*", title)
    kinds = {"故障":"troubleshooting-guide", "功能":"function-guide", "硬件":"hardware-guide",
             "选型":"selection-guide", "安装":"installation-guide", "用户":"user-manual", "彩页":"brochure"}
    kind = next((value for term, value in kinds.items() if term in title), "technical-document")
    distinct = safe(code) or hashlib.sha256(title.encode()).hexdigest()[:8]
    return "-".join(filter(None, [safe("-".join(models)), kind, distinct]))[:110] + ".pdf"


def manual_path(filename):
    name = Path(filename).name
    path = MANUALS / name
    return path if path.is_file() else PUBLIC / name


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), "utf-8")
    temporary.replace(path)


def migrate():
    path = RUNTIME / "sources.json"
    manifest = json.loads(path.read_text("utf-8"))
    mappings = {}
    MANUALS.mkdir(parents=True, exist_ok=True)
    for old, meta in list(manifest.items()):
        if Path(old).suffix.lower() != ".pdf":
            continue
        new = old if (MANUALS / old).is_file() else english_name(meta["title"], meta.get("code") or old, meta.get("english", ""))
        existing, destination = manual_path(old), MANUALS / new
        if existing.exists() and existing != destination:
            if destination.exists():
                raise FileExistsError(destination)
            try:
                existing.rename(destination)
            except PermissionError:
                # A PDF viewer may deny renaming while still allowing reads.
                # The old path is excluded from future corpus builds.
                shutil.copy2(existing, destination)
                print(f"Viewer holds {old}; using the English-named copy.")
        if not destination.exists():
            continue
        mappings[old] = new
        manifest.pop(old)
        manifest[new] = {**meta, "original_filename":meta.get("original_filename", old)}
    for file in (RUNTIME / "excluded").glob("*.pdf"):
        new = english_name(file.stem, file.stem)
        target = file.with_name(new)
        if target != file and not target.exists() and any(code in file.name for code in NAMES):
            file.rename(target)
    atomic_json(path, manifest)
    snapshot = RUNTIME / "index.json"
    if snapshot.exists():
        index = json.loads(snapshot.read_text("utf-8"))
        for chunk in index["chunks"]:
            chunk["filename"] = mappings.get(chunk["filename"], chunk["filename"])
        atomic_json(snapshot, index)
    acquisition = RUNTIME / "acquisition.json"
    if acquisition.exists():
        entries = json.loads(acquisition.read_text("utf-8"))
        filenames = {meta.get("url"): name for name,meta in manifest.items() if name.endswith(".pdf")}
        for entry in entries:
            name = filenames.get(entry.get("download_url") or entry.get("url"))
            if name:
                entry["filename"] = name
        atomic_json(acquisition, entries)
    print(f"{len(mappings)} official PDFs in {MANUALS}")


if __name__ == "__main__":
    migrate()
