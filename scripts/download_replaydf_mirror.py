#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Download ReplayDF through a reachable Hugging Face mirror")
    parser.add_argument("--repo_id", type=str, default="mueller91/ReplayDF")
    parser.add_argument("--endpoint", type=str, default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--target_root", type=Path, default=Path("/root/shared-nvme/data/ReplayDF"))
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--allow_patterns", nargs="+", default=["wav/**", "README.md"])
    parser.add_argument("--retries", type=int, default=20)
    parser.add_argument("--retry_wait_seconds", type=float, default=10.0)
    return parser.parse_args()


def ensure_target_link(target_root: Path, snapshot_root: Path) -> None:
    target_root.parent.mkdir(parents=True, exist_ok=True)
    if target_root.is_symlink():
        if target_root.resolve() == snapshot_root.resolve():
            return
        target_root.unlink()
    elif target_root.exists():
        if target_root.resolve() == snapshot_root.resolve():
            return
        if any(target_root.iterdir()):
            raise RuntimeError(f"{target_root} already exists and is not empty")
        target_root.rmdir()
    target_root.symlink_to(snapshot_root, target_is_directory=True)


def main() -> None:
    args = parse_args()
    snapshot_root: Path | None = None
    last_error: Exception | None = None
    for attempt in range(1, max(int(args.retries), 1) + 1):
        try:
            snapshot_root = Path(
                snapshot_download(
                    repo_id=args.repo_id,
                    repo_type="dataset",
                    endpoint=args.endpoint,
                    allow_patterns=args.allow_patterns,
                    max_workers=max(int(args.max_workers), 1),
                )
            )
            break
        except Exception as exc:
            last_error = exc
            payload = {
                "event": "download_retry",
                "attempt": attempt,
                "retries": int(args.retries),
                "error": repr(exc),
            }
            print(json.dumps(payload, ensure_ascii=False), flush=True)
            if attempt >= int(args.retries):
                raise
            time.sleep(max(float(args.retry_wait_seconds), 0.0))

    if snapshot_root is None:
        raise RuntimeError("ReplayDF download did not produce a snapshot root") from last_error

    ensure_target_link(args.target_root, snapshot_root)
    payload = {
        "repo_id": args.repo_id,
        "endpoint": args.endpoint,
        "snapshot_root": str(snapshot_root),
        "target_root": str(args.target_root),
        "download_timeout": os.environ.get("HF_HUB_DOWNLOAD_TIMEOUT"),
        "etag_timeout": os.environ.get("HF_HUB_ETAG_TIMEOUT"),
    }
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
