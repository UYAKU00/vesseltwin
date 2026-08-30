from __future__ import annotations

import shutil
from pathlib import Path
from typing import AsyncIterator

from .config import Settings


def _safe_object_path(settings: Settings, object_key: str) -> Path:
    root = Path(settings.object_store_root).resolve()
    target = (root / object_key).resolve()
    if target != root and root not in target.parents:
        raise ValueError("unsafe object key")
    return target


def object_path(settings: Settings, object_key: str) -> Path:
    return _safe_object_path(settings, object_key)


def download_object(settings: Settings, object_key: str, target: Path) -> Path:
    source = _safe_object_path(settings, object_key)
    if not source.is_file():
        raise FileNotFoundError(f"stored object not found: {object_key}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def upload_object(settings: Settings, source: Path, object_key: str) -> str:
    destination = _safe_object_path(settings, object_key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return object_key


async def save_request_stream(
    settings: Settings,
    object_key: str,
    chunks: AsyncIterator[bytes],
) -> str:
    destination = _safe_object_path(settings, object_key)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".uploading")
    try:
        with temporary.open("wb") as stream:
            async for chunk in chunks:
                if chunk:
                    stream.write(chunk)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
    return object_key
