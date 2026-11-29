"""Resolve OmniVCus training videos to VIDGEN ZIP entries and fetch only those entries."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import threading
import zipfile
import zlib

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TRAIN_REPO = "CaiYuanhao/OmniVCus-Train"
VIDEO_REPO = "Fudan-FUXI/VIDGEN-1M"
VIDEO_PREFIX = "T2V_data/VIDGEN-1M_unzip"
ZIP_LOCAL_HEADER = struct.Struct("<4s5H3I2H")
TAIL_SIZE = 65536
THREAD = threading.local()
signed_urls: dict[str, str] = {}
url_lock = threading.Lock()
url_gates = defaultdict(threading.Lock)


def session() -> requests.Session:
    if not hasattr(THREAD, "session"):
        retry = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods={"GET"},
        )
        THREAD.session = requests.Session()
        THREAD.session.mount("https://", HTTPAdapter(max_retries=retry))
        THREAD.session.headers["Accept-Encoding"] = "identity"
    return THREAD.session


def resolve(url: str, refresh: bool = False) -> str:
    with url_lock:
        gate = url_gates[url]
    with gate:
        if not refresh and url in signed_urls:
            return signed_urls[url]
        with session().get(url, allow_redirects=False, stream=True, timeout=(12, 60)) as response:
            response.raise_for_status()
            location = response.headers.get("Location", url)
        signed_urls[url] = location
        return location


def read_range(url: str, size: int, start: int, end: int) -> bytes:
    headers = {"Range": f"bytes={start}-{end}"}
    expected_range = f"bytes {start}-{end}/{size}"
    for refresh in (False, True):
        location = resolve(url, refresh)
        with session().get(location, headers=headers, stream=True, timeout=(12, 90)) as response:
            if response.status_code in (401, 403) and not refresh:
                continue
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != expected_range:
                raise OSError(f"{url}: expected partial response {expected_range}")
            data = response.content
        if len(data) != end - start + 1:
            raise OSError(f"{url}: truncated byte range {start}-{end}")
        return data
    raise OSError(f"{url}: range endpoint rejected the resolved URL")


class ZipDirectoryReader(io.RawIOBase):
    """Expose the ZIP tail and central directory to Python's ZIP parser."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.offset = 0
        self.tail_start = max(0, size - TAIL_SIZE)
        self.tail = read_range(url, size, self.tail_start, size - 1)

    def tell(self) -> int:
        return self.offset

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self.offset, os.SEEK_END: self.size}[whence]
        position = origin + offset
        if position < 0:
            raise OSError("Negative ZIP seek")
        self.offset = position
        return position

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def read(self, length: int = -1) -> bytes:
        start = self.offset
        stop = self.size if length < 0 else min(start + length, self.size)
        if stop <= start:
            return b""
        self.offset = stop
        if start >= self.tail_start:
            return self.tail[start - self.tail_start : stop - self.tail_start]
        if stop - start > 8 * 1024 * 1024:
            raise OSError(f"Unexpectedly large ZIP directory request: {stop - start} bytes")
        return read_range(self.url, self.size, start, stop - 1)


def read_pairs(csv_path: Path) -> tuple[int, dict[str, int]]:
    pairs = Counter()
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            path = PurePosixPath(row["video"])
            if str(path.parent) != VIDEO_PREFIX or path.suffix != ".mp4":
                raise ValueError(f"Unexpected video path in {csv_path}: {path}")
            pairs[path.name] += 1
    if not pairs:
        raise ValueError(f"No video paths in {csv_path}")
    return sum(pairs.values()), dict(pairs)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def list_shards(pointer_dir: Path, video_revision: str) -> list[dict]:
    shards = []
    for pointer in pointer_dir.glob("VidGen_video_*.zip"):
        if not re.fullmatch(r"VidGen_video_[0-9]+\.zip", pointer.name):
            continue
        with pointer.open("rb") as stream:
            match = re.search(rb"^size (\d+)$", stream.read(1024), re.MULTILINE)
        if match is None:
            raise ValueError(f"Expected Git LFS pointer: {pointer}")
        shards.append({
            "archive": pointer.name,
            "archive_size_bytes": int(match[1]),
            "url": f"https://huggingface.co/datasets/{VIDEO_REPO}/resolve/{video_revision}/{pointer.name}",
        })
    if not shards:
        raise ValueError(f"No VIDGEN ZIP pointers in {pointer_dir}")
    return sorted(shards, key=lambda shard: int(shard["archive"].removesuffix(".zip").rsplit("_", 1)[1]))


def index_shard(shard: dict, pairs: dict[str, int]) -> list[dict]:
    raw = ZipDirectoryReader(shard["url"], shard["archive_size_bytes"])
    matches = []
    with zipfile.ZipFile(raw) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename).name
            if info.is_dir() or name not in pairs:
                continue
            matches.append({
                "vid": PurePosixPath(name).stem,
                "video_path": f"{VIDEO_PREFIX}/{name}",
                "zip_member": info.filename,
                "header_offset": info.header_offset,
                "compressed_size_bytes": info.compress_size,
                "size_bytes": info.file_size,
                "crc32": f"{info.CRC:08x}",
                "zip_compression": info.compress_type,
                "training_pairs": pairs[name],
            })
    return matches


def write_json(path: Path, value: dict) -> None:
    staging = path.with_name(path.name + ".incomplete")
    with staging.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    staging.replace(path)


def build_manifest(args: argparse.Namespace) -> dict:
    rows, pairs = read_pairs(args.csv)
    shards = list_shards(args.pointers, args.vidgen_revision)
    index_dir = args.manifest.parent / "vidgen-zip-index"
    index_dir.mkdir(parents=True, exist_ok=True)
    csv_digest = sha256_file(args.csv)

    def read_or_index(shard: dict) -> list[dict]:
        cache = index_dir / (shard["archive"] + ".json")
        if cache.exists():
            record = json.loads(cache.read_text())
            if record["url"] == shard["url"] and record["csv_sha256"] == csv_digest:
                return record["entries"]
        entries = index_shard(shard, pairs)
        write_json(cache, {"url": shard["url"], "csv_sha256": csv_digest, "entries": entries})
        return entries

    by_video = defaultdict(list)
    errors = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(read_or_index, shard): shard for shard in shards}
        for number, future in enumerate(as_completed(futures), start=1):
            shard = futures[future]
            try:
                for entry in future.result():
                    by_video[entry["video_path"]].append((shard, entry))
            except Exception as error:
                errors[shard["archive"]] = f"{type(error).__name__}: {error}"
            if number % 100 == 0 or number == len(shards):
                print(f"Indexed {number}/{len(shards)} ZIPs, found {len(by_video)} videos, "
                      f"{len(errors)} ZIP errors", flush=True)

    chosen = defaultdict(list)
    duplicates = []
    ambiguous = []
    for video_path, locations in sorted(by_video.items()):
        locations.sort(key=lambda item: item[0]["archive"])
        fingerprints = {(entry["size_bytes"], entry["crc32"]) for _, entry in locations}
        if len(locations) > 1:
            record = {
                "video_path": video_path,
                "locations": [
                    {"archive": shard["archive"], "zip_member": entry["zip_member"],
                     "size_bytes": entry["size_bytes"], "crc32": entry["crc32"]}
                    for shard, entry in locations
                ],
            }
            (ambiguous if len(fingerprints) > 1 else duplicates).append(record)
        if len(fingerprints) == 1:
            shard, entry = locations[0]
            chosen[shard["archive"]].append(entry)

    selected = [
        {**shard, "videos": sorted(chosen[shard["archive"]], key=lambda entry: entry["header_offset"])}
        for shard in shards
        if shard["archive"] in chosen
    ]
    entries = [entry for shard in selected for entry in shard["videos"]]
    unresolved = [path for path in sorted(f"{VIDEO_PREFIX}/{name}" for name in pairs) if path not in by_video]
    manifest = {
        "version": 1,
        "training_data": {"repository": TRAIN_REPO, "revision": args.train_revision,
                          "csv": f"train_csv/{args.csv.name}", "csv_sha256": csv_digest},
        "vidgen": {"repository": VIDEO_REPO, "revision": args.vidgen_revision},
        "summary": {
            "training_pairs": rows,
            "unique_requested_videos": len(pairs),
            "mapped_videos": len(entries),
            "mapped_training_pairs": sum(entry["training_pairs"] for entry in entries),
            "shards_total": len(shards),
            "shards_indexed": len(shards) - len(errors),
            "shards_selected": len(selected),
            "archive_size_bytes": sum(shard["archive_size_bytes"] for shard in shards),
            "download_payload_bytes": sum(entry["compressed_size_bytes"] for entry in entries),
            "output_size_bytes": sum(entry["size_bytes"] for entry in entries),
            "identical_duplicate_videos": len(duplicates),
            "ambiguous_videos": len(ambiguous),
            "unresolved_videos": len(unresolved),
        },
        "shards": selected,
        "unresolved_video_paths": unresolved,
        "ambiguous_videos": ambiguous,
        "identical_duplicate_videos": duplicates,
        "zip_index_errors": errors,
    }
    write_json(args.manifest, manifest)
    print(json.dumps(manifest["summary"], indent=2), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} ZIP directories could not be read. Rerun to finish indexing.")
    return manifest


def checked_file(path: Path, info: dict) -> bool:
    if not path.is_file() or path.stat().st_size != info["size_bytes"]:
        return False
    crc = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
    return f"{crc:08x}" == info["crc32"]


def fetch_video(shard: dict, info: dict, target: Path) -> bool:
    if checked_file(target, info):
        return False
    url, size = shard["url"], shard["archive_size_bytes"]
    start = info["header_offset"]
    header = read_range(url, size, start, start + ZIP_LOCAL_HEADER.size - 1)
    signature, _, flags, method, _, _, _, _, _, name_bytes, extra_bytes = ZIP_LOCAL_HEADER.unpack(header)
    if signature != b"PK\x03\x04" or flags & 1 or method != info["zip_compression"]:
        raise OSError(f"Invalid or encrypted local ZIP header for {info['zip_member']}")
    name_start = start + ZIP_LOCAL_HEADER.size
    data_start = name_start + name_bytes + extra_bytes
    end = data_start + info["compressed_size_bytes"] - 1
    payload = read_range(url, size, name_start, end)
    encoding = "utf-8" if flags & 2048 else "cp437"
    if payload[:name_bytes].decode(encoding) != info["zip_member"]:
        raise OSError(f"Local ZIP member name mismatch for {info['zip_member']}")
    compressed = payload[data_start - name_start :]
    if method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(compressed, -zlib.MAX_WBITS)
    elif method == zipfile.ZIP_STORED:
        data = compressed
    else:
        raise ValueError(f"Unsupported ZIP compression: {method}")
    if len(data) != info["size_bytes"] or f"{zlib.crc32(data):08x}" != info["crc32"]:
        raise OSError(f"ZIP CRC or size mismatch for {info['zip_member']}")
    staged = target.with_name(target.name + ".incomplete")
    staged.write_bytes(data)
    staged.replace(target)
    return True


def download(args: argparse.Namespace, manifest: dict) -> None:
    if not args.only_vid and (manifest["unresolved_video_paths"] or manifest["ambiguous_videos"]):
        raise ValueError(f"The manifest contains unresolved or ambiguous videos: {args.manifest}")
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [
        (shard, info)
        for shard in manifest["shards"]
        for info in shard["videos"]
        if not args.only_vid or info["vid"] in args.only_vid
    ]
    if args.only_vid:
        absent = set(args.only_vid) - {info["vid"] for _, info in selected}
        if absent:
            raise ValueError(f"Videos absent from manifest: {sorted(absent)}")
    required = sum(info["size_bytes"] for _, info in selected
                   if not (args.output / PurePosixPath(info["video_path"]).name).exists())
    if shutil.disk_usage(args.output).free < required:
        raise OSError(f"Destination needs {required} additional bytes")

    counts = Counter()
    failures = {}
    total = len(selected)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        cursor = iter(selected)

        def submit_next() -> bool:
            for shard, info in cursor:
                target = args.output / PurePosixPath(info["video_path"]).name
                pending[pool.submit(fetch_video, shard, info, target)] = info
                return True
            return False

        for _ in range(min(total, args.workers * 3)):
            submit_next()
        while pending:
            future = next(as_completed(pending))
            info = pending.pop(future)
            try:
                counts["downloaded" if future.result() else "already_verified"] += 1
            except Exception as error:
                failures[info["video_path"]] = f"{type(error).__name__}: {error}"
                counts["failed"] += 1
            processed = sum(counts.values())
            if processed % 250 == 0 or processed == total:
                print(f"Verified {counts['downloaded'] + counts['already_verified']}/{total}, "
                      f"downloaded {counts['downloaded']}, failed {counts['failed']}", flush=True)
            submit_next()

    receipt = {
        "manifest": str(args.manifest.resolve()),
        "output_directory": str(args.output.resolve()),
        "requested_videos": total,
        "downloaded": counts["downloaded"],
        "already_verified": counts["already_verified"],
        "failed": failures,
    }
    write_json(args.receipt, receipt)
    if failures:
        raise RuntimeError(f"{len(failures)} videos failed. Rerun to check and resume.")
    if total == 0:
        raise RuntimeError("The manifest contains no selected videos")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("index", "download", "all"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--pointers", type=Path, help="VIDGEN clone with LFS smudging skipped")
    parser.add_argument("--train-revision")
    parser.add_argument("--vidgen-revision")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Destination for the extracted MP4 files")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--only-vid", action="append", default=[])
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.mode in ("index", "all") and not all(
        (args.csv, args.pointers, args.train_revision, args.vidgen_revision)
    ):
        parser.error("Indexing requires --csv, --pointers, --train-revision and --vidgen-revision")
    if args.mode in ("download", "all"):
        if not args.output or not args.receipt:
            parser.error("Downloading requires --output and --receipt")
        args.receipt.parent.mkdir(parents=True, exist_ok=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.mode in ("index", "all"):
        manifest = build_manifest(args)
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest["zip_index_errors"]:
            raise RuntimeError("The ZIP index is incomplete. Finish the index before downloading.")
    if args.mode != "index":
        download(args, manifest)


if __name__ == "__main__":
    main()
