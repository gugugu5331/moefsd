#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv.audio import crop_or_pad_waveform, normalize_waveform
from fresh_moe_asv.data import WaveformAugmentor, _discover_audio_files, _load_waveform, load_cfad_metadata, load_replaydf_metadata

_WORKER_CONTEXT: Dict[str, object] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build an offline cached CFAD training set with replay/noise augmentation applied ahead of time")
    parser.add_argument("--cfad_root", type=Path, default=Path("/root/shared-nvme/data/CFAD/FAD"))
    parser.add_argument("--variant", type=str, default="noise", choices=["noise", "clean"])
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev", "test"])
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--use_replaydf", action="store_true", default=False)
    parser.add_argument("--replaydf_root", type=Path, default=Path("/root/shared-nvme/data/ReplayDF"))
    parser.add_argument("--rir_root", type=Path, default=Path("/root/shared-nvme/data/RIRS_NOISES"))
    parser.add_argument("--noise_root", type=Path, default=Path("/root/shared-nvme/data/MUSAN"))
    parser.add_argument("--rir_prob", type=float, default=0.35)
    parser.add_argument("--noise_prob", type=float, default=0.35)
    parser.add_argument("--replay_prob", type=float, default=0.0)
    parser.add_argument("--snr_min_db", type=float, default=5.0)
    parser.add_argument("--snr_max_db", type=float, default=20.0)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--max_length", type=int, default=64600)
    parser.add_argument("--num_workers", type=int, default=max((os.cpu_count() or 8) // 2, 1))
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser.parse_args()


def _sanitize_fragment(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", value)
    return cleaned.strip("._") or "item"


def _init_worker(config: Dict[str, object]) -> None:
    global _WORKER_CONTEXT
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER_CONTEXT = dict(config)
    _WORKER_CONTEXT["augmentor"] = WaveformAugmentor(
        sample_rate=int(config["sample_rate"]),
        rir_files=config.get("rir_files"),
        noise_files=config.get("noise_files"),
        rir_prob=float(config["rir_prob"]),
        noise_prob=float(config["noise_prob"]),
        replay_prob=float(config["replay_prob"]),
        snr_min_db=float(config["snr_min_db"]),
        snr_max_db=float(config["snr_max_db"]),
    )


def _process_sample(task: Tuple[int, Dict[str, object]]) -> Dict[str, object]:
    sample_index, sample = task
    seed = int(_WORKER_CONTEXT["seed"]) + sample_index
    torch.manual_seed(seed)

    waveform = _load_waveform(Path(sample["audio_path"]), sample_rate=int(_WORKER_CONTEXT["sample_rate"]))
    waveform = crop_or_pad_waveform(waveform, int(_WORKER_CONTEXT["max_length"]), random_crop=True)
    augmentor = _WORKER_CONTEXT["augmentor"]
    if augmentor.enabled:
        waveform = augmentor(waveform)
    waveform = normalize_waveform(waveform).squeeze(0).cpu()

    label_name = _sanitize_fragment(str(sample.get("label_name", "unknown")))
    fake_type = _sanitize_fragment(str(sample.get("fake_type", "unknown")))
    source_dataset = _sanitize_fragment(str(sample.get("source_dataset", "dataset")))
    utt_id = _sanitize_fragment(str(sample.get("utt_id", f"sample_{sample_index:07d}")))
    file_name = f"{sample_index:07d}_{utt_id}.wav"
    output_path = Path(_WORKER_CONTEXT["output_root"]) / "audio" / source_dataset / label_name / fake_type / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), waveform.numpy(), int(_WORKER_CONTEXT["sample_rate"]), subtype="PCM_16")

    record = dict(sample)
    record["audio_path"] = str(output_path.resolve())
    record["source_audio_path"] = str(sample["audio_path"])
    record["cache_index"] = sample_index
    record["cache_kind"] = "offline_augmented_fixed_length"
    return record


def _load_samples(args: argparse.Namespace) -> List[Dict[str, object]]:
    samples = load_cfad_metadata(cfad_root=args.cfad_root, variant=args.variant, split=args.split)
    if args.use_replaydf:
        samples.extend(load_replaydf_metadata(args.replaydf_root))
    if args.limit > 0:
        samples = samples[: int(args.limit)]
    if not samples:
        raise RuntimeError("No samples collected for offline caching")
    return samples


def _write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    manifest_path = args.output_root / "manifest.jsonl"
    summary_path = args.output_root / "summary.json"

    if args.output_root.exists():
        if not args.overwrite and any(args.output_root.iterdir()):
            raise RuntimeError(f"Output root already exists and is not empty: {args.output_root}")
        if args.overwrite:
            shutil.rmtree(args.output_root)

    args.output_root.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args)
    rir_files = [str(path) for path in _discover_audio_files(args.rir_root)]
    noise_files = [str(path) for path in _discover_audio_files(args.noise_root)]
    worker_config = {
        "output_root": str(args.output_root.resolve()),
        "sample_rate": args.sample_rate,
        "max_length": args.max_length,
        "seed": args.seed,
        "rir_files": rir_files,
        "noise_files": noise_files,
        "rir_prob": args.rir_prob,
        "noise_prob": args.noise_prob,
        "replay_prob": args.replay_prob,
        "snr_min_db": args.snr_min_db,
        "snr_max_db": args.snr_max_db,
    }

    print(
        json.dumps(
            {
                "event": "cache_start",
                "output_root": str(args.output_root),
                "manifest_path": str(manifest_path),
                "num_samples": len(samples),
                "num_workers": args.num_workers,
                "use_replaydf": args.use_replaydf,
                "variant": args.variant,
                "split": args.split,
                "rir_prob": args.rir_prob,
                "noise_prob": args.noise_prob,
                "replay_prob": args.replay_prob,
                "rir_files": len(rir_files),
                "noise_files": len(noise_files),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    started_at = time.time()
    source_counts: Dict[str, int] = {}
    with open(manifest_path, "w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=args.num_workers, initializer=_init_worker, initargs=(worker_config,)) as executor:
            inflight_limit = max(int(args.num_workers) * 4, 1)
            pending: Dict[object, int] = {}
            next_index = 0
            while next_index < len(samples) and len(pending) < inflight_limit:
                future = executor.submit(_process_sample, (next_index, samples[next_index]))
                pending[future] = next_index
                next_index += 1

            finished = 0
            while pending:
                done, _ = wait(tuple(pending.keys()), return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future, None)
                    record = future.result()
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    finished += 1
                    source_dataset = str(record.get("source_dataset", "unknown"))
                    source_counts[source_dataset] = source_counts.get(source_dataset, 0) + 1

                    if next_index < len(samples):
                        next_future = executor.submit(_process_sample, (next_index, samples[next_index]))
                        pending[next_future] = next_index
                        next_index += 1

                    if finished % 200 == 0 or finished == len(samples):
                        handle.flush()
                        elapsed = max(time.time() - started_at, 1e-6)
                        print(
                            json.dumps(
                                {
                                    "event": "cache_progress",
                                    "finished": finished,
                                    "total": len(samples),
                                    "elapsed_sec": round(elapsed, 2),
                                    "samples_per_sec": round(finished / elapsed, 3),
                                },
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )

    elapsed = time.time() - started_at
    summary = {
        "output_root": str(args.output_root.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "num_samples": len(samples),
        "num_workers": args.num_workers,
        "variant": args.variant,
        "split": args.split,
        "use_replaydf": args.use_replaydf,
        "rir_prob": args.rir_prob,
        "noise_prob": args.noise_prob,
        "replay_prob": args.replay_prob,
        "rir_files": len(rir_files),
        "noise_files": len(noise_files),
        "max_length": args.max_length,
        "sample_rate": args.sample_rate,
        "elapsed_sec": elapsed,
        "samples_per_sec": len(samples) / max(elapsed, 1e-6),
        "source_counts": source_counts,
    }
    _write_json(summary_path, summary)
    print(json.dumps({"event": "cache_done", **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
