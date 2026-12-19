"""Async downloader for the official PhysioNet / CinC 2019 dataset on AWS S3."""

from __future__ import annotations

import asyncio
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp

from sepsis_icu.config import (
    PHYSIONET_PREFIX_A,
    PHYSIONET_PREFIX_B,
    PHYSIONET_S3_BASE,
    RAW_DATA_DIR,
    ensure_project_dirs,
)

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_s3_keys(prefix: str, max_keys_total: int = 0) -> List[str]:
    """Enumerate object keys under a public S3 prefix using ListObjectsV2."""
    keys: List[str] = []
    continuation_token: Optional[str] = None

    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if continuation_token:
            params["continuation-token"] = continuation_token
        url = f"{PHYSIONET_S3_BASE}/?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "sepsis-risk-prediction/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        for el in root.findall(".//s3:Contents/s3:Key", S3_NS):
            if el.text and el.text.endswith(".psv"):
                keys.append(el.text)
                if max_keys_total > 0 and len(keys) >= max_keys_total:
                    return keys

        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_trunc.lower() != "true":
            break
        continuation_token = root.findtext("s3:NextContinuationToken", namespaces=S3_NS)
        if not continuation_token:
            break

    return keys


async def _download_one(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    key: str,
    dest_path: Path,
    retries: int = 3,
) -> Tuple[bool, str]:
    """Download a single .psv patient file with exponential-backoff retries."""
    if dest_path.exists() and dest_path.stat().st_size > 100:
        return True, "cached"

    url = f"{PHYSIONET_S3_BASE}/{key}"
    async with semaphore:
        for attempt in range(retries):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=20)) as resp:
                    if resp.status == 200:
                        data = await resp.read()
                        dest_path.write_bytes(data)
                        return True, "downloaded"
            except Exception:
                pass
            await asyncio.sleep(0.25 * (2**attempt))
    return False, f"failed:{key}"


async def _download_batch(
    key_dest_pairs: List[Tuple[str, Path]],
    concurrency: int = 128,
) -> Dict[str, int]:
    """Download a list of S3 keys concurrently over pooled HTTP connections."""
    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
    headers = {"User-Agent": "sepsis-risk-prediction/0.1"}

    downloaded = 0
    cached = 0
    failed = 0

    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        tasks = [
            _download_one(session, semaphore, key, dest)
            for key, dest in key_dest_pairs
        ]
        for coro in asyncio.as_completed(tasks):
            ok, status = await coro
            if ok and status == "downloaded":
                downloaded += 1
            elif ok and status == "cached":
                cached += 1
            else:
                failed += 1

    return {"downloaded": downloaded, "cached": cached, "failed": failed}


def download_physionet_2019(
    raw_dir: Path = RAW_DATA_DIR,
    max_per_hospital: int = 0,
    concurrency: int = 128,
) -> Dict[str, object]:
    """Download PhysioNet / CinC 2019 Training Set A & B .psv files from AWS S3.

    Args:
        raw_dir: Root directory where `training_setA/` and `training_setB/` will be stored.
        max_per_hospital: Cap per hospital (0 downloads all 20,336 Set A + 20,000 Set B stays).
        concurrency: Max concurrent HTTP connections.
    """
    ensure_project_dirs()
    dir_a = raw_dir / "training_setA"
    dir_b = raw_dir / "training_setB"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)

    keys_a = list_s3_keys(PHYSIONET_PREFIX_A, max_keys_total=max_per_hospital)
    keys_b = list_s3_keys(PHYSIONET_PREFIX_B, max_keys_total=max_per_hospital)

    pairs: List[Tuple[str, Path]] = []
    for k in keys_a:
        pairs.append((k, dir_a / Path(k).name))
    for k in keys_b:
        pairs.append((k, dir_b / Path(k).name))

    summary = asyncio.run(_download_batch(pairs, concurrency=concurrency))
    manifest = {
        "source": f"{PHYSIONET_S3_BASE}/challenge-2019/1.0.0/training/",
        "set_a_requested": len(keys_a),
        "set_b_requested": len(keys_b),
        "total_requested": len(pairs),
        **summary,
    }
    (raw_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
