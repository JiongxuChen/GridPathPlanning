#!/usr/bin/env python3
"""固定清单的断点下载和文件校验工具；公开入口为fetch_pinned_models.py。"""

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
MANIFEST = ROOT / "manifests/models.json"
FILES = (
    "config.json", "generation_config.json", "tokenizer_config.json",
    "special_tokens_map.json", "tokenizer.json", "spiece.model", "model.safetensors",
)
HTTP_HEADERS = {"User-Agent": "curl/8.5.0"}


def read_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HTTP_HEADERS), timeout=30) as response:
        return json.load(response)


def verify_file(path, artifact):
    size = path.stat().st_size
    if artifact.get("size") is not None and size != artifact["size"]:
        raise ValueError(f"{path.name} 大小不符：{size} != {artifact['size']}")
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha256.update(chunk)
            git_sha1.update(chunk)
    digest = sha256.hexdigest()
    expected = artifact.get("expected_sha256")
    if expected and digest != expected:
        raise ValueError(f"{path.name} SHA-256 校验失败")
    if not expected and artifact.get("git_blob_id") and git_sha1.hexdigest() != artifact["git_blob_id"]:
        raise ValueError(f"{path.name} Git blob 校验失败")
    return digest


def download(endpoint, entry, artifact):
    target = ROOT / entry["local_directory"] / artifact["name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        artifact["sha256"] = verify_file(target, artifact)
        artifact["downloaded"] = True
        return
    partial = target.with_name(target.name + ".part")
    size = artifact.get("size")
    if partial.exists() and size is not None and partial.stat().st_size == size:
        artifact["sha256"] = verify_file(partial, artifact)
        partial.replace(target)
        artifact["downloaded"] = True
        return
    offset = partial.stat().st_size if partial.exists() else 0
    url = f"{endpoint}/{entry['repo_id']}/resolve/{entry['revision']}/{artifact['name']}"
    headers = dict(HTTP_HEADERS)
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=30) as response:
        if offset and response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("断点响应的 Content-Range 不匹配")
            mode = "ab"
        else:
            mode = "wb"
        artifact["resolved_host"] = urllib.parse.urlsplit(response.url).hostname
        with partial.open(mode) as stream:
            progress_mark = stream.tell() // (64 * 1024 * 1024)
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                if stream.tell() // (64 * 1024 * 1024) > progress_mark:
                    progress_mark = stream.tell() // (64 * 1024 * 1024)
                    print(f"下载 {entry['repo_id']}/{artifact['name']}: {stream.tell()} / {size} bytes", flush=True)
    artifact["sha256"] = verify_file(partial, artifact)
    partial.replace(target)
    artifact["downloaded"] = True
    artifact["download_seconds"] = round(time.monotonic() - started, 3)
    print(f"完成 {entry['repo_id']}/{artifact['name']} ({target.stat().st_size} bytes)", flush=True)
