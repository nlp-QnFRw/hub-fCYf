r"""下载知识库检索需要的本地模型。

模型权重不进 git，默认放到仓库外的 artifacts 目录：
  F:\...\作业\artifacts\范智铭\week10\models

支持 HF_ENDPOINT 覆盖镜像地址，默认使用 https://hf-mirror.com。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = PROJECT_ROOT.parent.parent.parent / "artifacts" / "范智铭" / "week10" / "models"

MODELS = {
    "qwen3-embedding-0.6b": {
        "repo": "Qwen/Qwen3-Embedding-0.6B",
        "files": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "modules.json",
            "1_Pooling/config.json",
        ],
    },
    "mmarco-mMiniLMv2-L12-H384-v1": {
        "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "files": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
        ],
    },
}


def download_parallel(url: str, target: Path, total: int, connections: int) -> bool:
    """大文件用 Range 分段并行下载，镜像单连接限速时能明显加速。"""
    if target.exists():
        target.unlink()
    with target.open("wb") as handle:
        handle.truncate(total)

    def fetch(start: int, end: int) -> int:
        expected = end - start + 1
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    stream=True,
                    timeout=180,
                )
                if response.status_code != 206:
                    raise RuntimeError(f"expected 206, got {response.status_code}")
                got = 0
                with target.open("r+b") as handle:
                    handle.seek(start)
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        got += len(chunk)
                if got != expected:
                    raise RuntimeError(f"range {start}-{end}: got {got}, expected {expected}")
                return got
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < 2:
                    time.sleep(2 + attempt * 2)
        raise RuntimeError(f"range {start}-{end} failed: {last_error}")

    segment = (total + connections - 1) // connections
    jobs = [
        (start, min(total - 1, start + segment - 1))
        for start in range(0, total, segment)
    ]
    try:
        with ThreadPoolExecutor(max_workers=connections) as pool:
            futures = [pool.submit(fetch, start, end) for start, end in jobs]
            done = 0
            for future in as_completed(futures):
                done += future.result()
                print(
                    f"[get] {target.name}: {done / 1048576:.1f}/{total / 1048576:.1f} MB",
                    flush=True,
                )
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    return True


def download(url: str, target: Path, connections: int = 6) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"[skip] {target} ({target.stat().st_size} bytes)")
        return True
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        head = requests.head(url, allow_redirects=True, timeout=30)
        if head.status_code == 404:
            print(f"[miss] {url}")
            return False
        head.raise_for_status()
        total = int(head.headers.get("content-length") or 0)
        if connections > 1 and total > 8 * 1024 * 1024:
            print(
                f"[start] {target.name}: {total / 1048576:.1f} MB, "
                f"{connections} connections",
                flush=True,
            )
            download_parallel(url, tmp, total, connections)
            tmp.replace(target)
            print(f"[ok] {target} ({target.stat().st_size} bytes)", flush=True)
            return True

        with requests.get(url, stream=True, timeout=120) as response:
            if response.status_code == 404:
                print(f"[miss] {url}")
                return False
            response.raise_for_status()
            done = 0
            started = time.time()
            last_report = started
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_report >= 15:
                        rate = done / max(now - started, 0.01) / 1048576
                        pct = f"{done / total * 100:.1f}%" if total else "?"
                        print(
                            f"[get] {target.name}: {done / 1048576:.1f} MB ({pct}), {rate:.2f} MB/s",
                            flush=True,
                        )
                        last_report = now
        tmp.replace(target)
        print(f"[ok] {target} ({target.stat().st_size} bytes)", flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - 脚本给用户看可读失败
        print(f"[fail] {url}: {type(exc).__name__}: {exc}", flush=True)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dest",
        default=os.environ.get("KNOWLEDGE_MODELS_DIR", str(DEFAULT_DEST)),
    )
    parser.add_argument("--only", default="", help="只下载某个模型目录名")
    parser.add_argument("--connections", type=int, default=6, help="大文件分段并发数")
    args = parser.parse_args()
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    dest = Path(args.dest)
    selected = [name for name in MODELS if not args.only or name == args.only]
    if not selected:
        print(f"unknown model: {args.only}", file=sys.stderr)
        sys.exit(2)

    failures = 0
    for name in selected:
        spec = MODELS[name]
        model_dir = dest / name
        print(f"=== {name} ({spec['repo']}) -> {model_dir}", flush=True)
        for filename in spec["files"]:
            url = f"{endpoint}/{spec['repo']}/resolve/main/{filename}"
            if not download(url, model_dir / filename, connections=max(1, args.connections)):
                failures += 1
    if failures:
        print(f"done with {failures} missing/failed files", file=sys.stderr)
        sys.exit(1)
    print("all requested files downloaded")


if __name__ == "__main__":
    main()
