#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from xml.etree import ElementTree as ET

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv import ASVspoof2019Dataset, CFADDataset, FreshFourChannelMoE, MetadataAudioDataset, collate_audio_batch
from fresh_moe_asv.score_fusion import classification_metrics, compute_eer_threshold


NS_XLSX = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
AUDIO_EXTENSIONS = ("*.wav", "*.flac", "*.mp3", "*.ogg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate the completed CFAD noisy checkpoint on five test sets.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/runs_cfad/best_scheme_cfad_noise_effbs128_e100/checkpoints/best.pt"),
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/runs_cfad/best_scheme_cfad_noise_effbs128_e100/checkpoints/summary.json"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=64600)
    parser.add_argument(
        "--fs-root",
        type=Path,
        default=Path("/root/shared-nvme/detectors/fs_d8_16k16bit_v2.0_unpacked2/fs_d8_16k16bit_v2.0"),
    )
    parser.add_argument("--aggregate-root", type=Path, default=Path("/root/shared-nvme/Uncertainty/聚合"))
    parser.add_argument("--aggregate-label-xlsx", type=Path, default=Path("/root/shared-nvme/Uncertainty/结果.xlsx"))
    parser.add_argument("--jd-root", type=Path, default=Path("/root/shared-nvme/Uncertainty/tmp/jd_extract/jd"))
    parser.add_argument("--asvspoof2019-root", type=Path, default=Path("/root/shared-nvme/data/LA"))
    parser.add_argument("--cfad-root", type=Path, default=Path("/root/shared-nvme/data/CFAD/FAD"))
    parser.add_argument("--cfad-variant", type=str, default="noise", choices=["noise", "clean"])
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fs_d8_16k16bit_v2.0", "聚合", "jd", "asvspoof19", "cfad"],
        choices=["fs_d8_16k16bit_v2.0", "聚合", "jd", "asvspoof19", "cfad"],
    )
    parser.add_argument("--output-json", type=Path, default=Path("/root/shared-nvme/Uncertainty/logs/cfad_noise_multi_eval.json"))
    parser.add_argument("--output-tsv", type=Path, default=Path("/root/shared-nvme/Uncertainty/logs/cfad_noise_multi_eval.tsv"))
    parser.add_argument("--write-score-dir", type=Path, default=Path("/root/shared-nvme/Uncertainty/logs/cfad_noise_multi_eval_scores"))
    return parser.parse_args()


def load_checkpoint(model_path: Path, device: torch.device) -> FreshFourChannelMoE:
    payload = torch.load(model_path, map_location="cpu")
    model = FreshFourChannelMoE(**payload["model_config"])
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    if missing and not all(key.startswith("expert_1.backbone.") for key in missing):
        raise RuntimeError(f"Missing checkpoint keys: {missing}")
    return model.to(device)


def load_summary(summary_path: Path) -> Dict[str, object]:
    return json.loads(summary_path.read_text(encoding="utf-8"))


def discover_audio(root: Path) -> List[Path]:
    files: List[Path] = []
    for pattern in AUDIO_EXTENSIONS:
        files.extend(root.rglob(pattern))
    return sorted(path for path in files if path.is_file())


def build_folder_samples(paths: Iterable[Path], label: int, label_name: str, attack_type: str, source_dataset: str) -> List[Dict[str, object]]:
    samples: List[Dict[str, object]] = []
    for audio_path in paths:
        samples.append(
            {
                "speaker": attack_type,
                "utt_id": audio_path.stem,
                "fake_type": attack_type if label == 1 else "bonafide",
                "attack_type": attack_type,
                "label_name": label_name,
                "label": label,
                "audio_path": audio_path,
                "source_dataset": source_dataset,
            }
        )
    return samples


def parse_aggregate_labels(xlsx_path: Path, audio_root: Path) -> List[Dict[str, object]]:
    with zipfile.ZipFile(xlsx_path) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            shared_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in shared_root.findall(f"{NS_XLSX}si"):
                texts = [node.text or "" for node in si.iterfind(f".//{NS_XLSX}t")]
                shared_strings.append("".join(texts))

        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))

    label_map: Dict[str, int] = {}
    for row in sheet_root.iterfind(f".//{NS_XLSX}row"):
        values: Dict[str, str] = {}
        for cell in row.findall(f"{NS_XLSX}c"):
            ref = cell.attrib.get("r", "")
            value_node = cell.find(f"{NS_XLSX}v")
            if value_node is None:
                continue
            value = value_node.text or ""
            if cell.attrib.get("t") == "s":
                value = shared_strings[int(value)]
            values[ref] = value

        real_value = values.get(f"A{row.attrib.get('r', '')}", "").strip()
        fake_value = values.get(f"D{row.attrib.get('r', '')}", "").strip()
        if real_value and real_value.isdigit():
            label_map[real_value] = 0
        if fake_value and fake_value.isdigit():
            label_map[fake_value] = 1

    samples: List[Dict[str, object]] = []
    missing_audio: List[str] = []
    for utt_id, label in sorted(label_map.items(), key=lambda item: int(item[0])):
        audio_path = audio_root / f"{utt_id}.wav"
        if not audio_path.exists():
            missing_audio.append(utt_id)
            continue
        samples.append(
            {
                "speaker": "aggregate",
                "utt_id": utt_id,
                "fake_type": "aggregate_ai" if label == 1 else "bonafide",
                "attack_type": "aggregate_ai" if label == 1 else "bonafide",
                "label_name": "spoof" if label == 1 else "bonafide",
                "label": label,
                "audio_path": audio_path,
                "source_dataset": "aggregate",
            }
        )
    if missing_audio:
        raise FileNotFoundError(f"Missing aggregate audio files for ids: {missing_audio[:10]}")
    return samples


def build_fs_dataset(root: Path, max_length: int) -> Tuple[MetadataAudioDataset, Dict[str, object]]:
    fake_root = root / "fake"
    normal_root = root / "normal"
    fake_files = discover_audio(fake_root)
    normal_files = discover_audio(normal_root)
    samples = []
    samples.extend(build_folder_samples(fake_files, label=1, label_name="spoof", attack_type="fake", source_dataset="fs_d8"))
    samples.extend(build_folder_samples(normal_files, label=0, label_name="bonafide", attack_type="bonafide", source_dataset="fs_d8"))
    train_subdir_count = sum(1 for path in normal_files if "/train/" in path.as_posix())
    verify_subdir_count = sum(1 for path in normal_files if "/verify/" in path.as_posix())
    dataset = MetadataAudioDataset(samples=samples, max_length=max_length, random_crop=False, sample_rate=16000, enable_augment=False)
    metadata = {
        "num_fake": len(fake_files),
        "num_bonafide": len(normal_files),
        "num_normal_train_subdir_files": train_subdir_count,
        "num_normal_verify_subdir_files": verify_subdir_count,
    }
    return dataset, metadata


def build_aggregate_dataset(root: Path, label_xlsx: Path, max_length: int) -> Tuple[MetadataAudioDataset, Dict[str, object]]:
    samples = parse_aggregate_labels(label_xlsx, root)
    dataset = MetadataAudioDataset(samples=samples, max_length=max_length, random_crop=False, sample_rate=16000, enable_augment=False)
    metadata = {
        "num_trials": len(samples),
        "num_bonafide": sum(1 for sample in samples if int(sample["label"]) == 0),
        "num_spoof": sum(1 for sample in samples if int(sample["label"]) == 1),
    }
    return dataset, metadata


def build_jd_dataset(root: Path, max_length: int) -> Tuple[MetadataAudioDataset, Dict[str, object]]:
    fake_files = discover_audio(root / "jd_fake")
    bona_files = discover_audio(root / "jd_bonafide")
    samples = []
    samples.extend(build_folder_samples(fake_files, label=1, label_name="spoof", attack_type="jd_fake", source_dataset="jd"))
    samples.extend(build_folder_samples(bona_files, label=0, label_name="bonafide", attack_type="bonafide", source_dataset="jd"))
    dataset = MetadataAudioDataset(samples=samples, max_length=max_length, random_crop=False, sample_rate=16000, enable_augment=False)
    metadata = {"num_fake": len(fake_files), "num_bonafide": len(bona_files)}
    return dataset, metadata


def build_asvspoof19_dataset(root: Path, max_length: int) -> Tuple[ASVspoof2019Dataset, Dict[str, object]]:
    dataset = ASVspoof2019Dataset(database_root=root, protocols_root=root, split="eval", max_length=max_length, random_crop=False)
    metadata = {
        "num_trials": len(dataset),
        "num_bonafide": sum(1 for sample in dataset.samples if int(sample["label"]) == 0),
        "num_spoof": sum(1 for sample in dataset.samples if int(sample["label"]) == 1),
    }
    return dataset, metadata


def build_cfad_test_dataset(root: Path, variant: str, max_length: int) -> Tuple[CFADDataset, Dict[str, object]]:
    dataset = CFADDataset(cfad_root=root, variant=variant, split="test", max_length=max_length, random_crop=False)
    metadata = {
        "num_trials": len(dataset),
        "num_bonafide": sum(1 for sample in dataset.samples if int(sample["label"]) == 0),
        "num_spoof": sum(1 for sample in dataset.samples if int(sample["label"]) == 1),
    }
    return dataset, metadata


@torch.no_grad()
def collect_scores(model: FreshFourChannelMoE, loader: DataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    raw_scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    utt_ids: List[str] = []
    fake_types: List[str] = []
    for batch in loader:
        waveforms = batch["waveforms"].to(device)
        outputs = model(waveforms)
        batch_scores = model.score_from_outputs(outputs).detach().cpu().numpy()
        raw_scores.append(batch_scores)
        labels.append(batch["labels"].numpy())
        utt_ids.extend(batch["utt_ids"])
        fake_types.extend(batch["fake_types"])
    return {
        "raw_scores": np.concatenate(raw_scores, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "utt_ids": utt_ids,
        "fake_types": fake_types,
    }


def summarize_spoof_positive(
    raw_scores: np.ndarray,
    labels: np.ndarray,
    fixed_bonafide_threshold: float,
) -> Dict[str, object]:
    spoof_scores = -raw_scores
    fixed_spoof_threshold = -fixed_bonafide_threshold
    negative_scores = spoof_scores[labels == 0]
    positive_scores = spoof_scores[labels == 1]
    eer, eer_threshold = compute_eer_threshold(negative_scores=negative_scores, positive_scores=positive_scores)
    fixed_metrics = classification_metrics(spoof_scores, labels, fixed_spoof_threshold)
    eer_metrics = classification_metrics(spoof_scores, labels, eer_threshold)
    return {
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "fixed_threshold": float(fixed_spoof_threshold),
        "precision": float(fixed_metrics["precision"]),
        "missing_rate": float(fixed_metrics["missing_rate"]),
        "spoof_accuracy": float(fixed_metrics["spoof_accuracy"]),
        "bonafide_accuracy": float(fixed_metrics["bonafide_accuracy"]),
        "overall_accuracy": float(fixed_metrics["overall_accuracy"]),
        "tp": int(fixed_metrics["tp"]),
        "fp": int(fixed_metrics["fp"]),
        "fn": int(fixed_metrics["fn"]),
        "tn": int(fixed_metrics["tn"]),
        "precision_at_eer_threshold": float(eer_metrics["precision"]),
        "missing_rate_at_eer_threshold": float(eer_metrics["missing_rate"]),
    }


def write_scores(output_path: Path, outputs: Dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["utt_id", "fake_type", "label", "raw_score_bonafide", "score_spoof_positive"])
        for utt_id, fake_type, label, raw_score in zip(
            outputs["utt_ids"],
            outputs["fake_types"],
            outputs["labels"],
            outputs["raw_scores"],
        ):
            label_name = "spoof" if int(label) == 1 else "bonafide"
            writer.writerow([utt_id, fake_type, label_name, float(raw_score), float(-raw_score)])


def percent(value: float) -> float:
    return value * 100.0


def main() -> None:
    global args
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    summary = load_summary(args.summary_json)
    fixed_bonafide_threshold = float(summary["dev"]["threshold"])

    model = load_checkpoint(args.checkpoint, device)

    dataset_builders = [
        ("fs_d8_16k16bit_v2.0", lambda: build_fs_dataset(args.fs_root, args.max_length)),
        ("聚合", lambda: build_aggregate_dataset(args.aggregate_root, args.aggregate_label_xlsx, args.max_length)),
        ("jd", lambda: build_jd_dataset(args.jd_root, args.max_length)),
        ("asvspoof19", lambda: build_asvspoof19_dataset(args.asvspoof2019_root, args.max_length)),
        ("cfad", lambda: build_cfad_test_dataset(args.cfad_root, args.cfad_variant, args.max_length)),
    ]
    selected_datasets = set(args.datasets)

    overall: Dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "summary_json": str(args.summary_json),
        "device": str(device),
        "fixed_bonafide_threshold_from_cfad_dev": fixed_bonafide_threshold,
        "fixed_spoof_positive_threshold": -fixed_bonafide_threshold,
        "datasets": {},
    }
    rows: List[Dict[str, object]] = []

    for dataset_name, builder in dataset_builders:
        if dataset_name not in selected_datasets:
            continue
        print(json.dumps({"event": "dataset_start", "dataset": dataset_name}, ensure_ascii=False), flush=True)
        dataset, metadata = builder()
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_audio_batch,
        )
        outputs = collect_scores(model, loader, device)
        metrics = summarize_spoof_positive(outputs["raw_scores"], outputs["labels"], fixed_bonafide_threshold=fixed_bonafide_threshold)
        write_scores(args.write_score_dir / f"{dataset_name}.tsv", outputs)
        entry = {
            "dataset": dataset_name,
            "metadata": metadata,
            "metrics": metrics,
        }
        overall["datasets"][dataset_name] = entry
        print(
            json.dumps(
                {
                    "event": "dataset_done",
                    "dataset": dataset_name,
                    "num_trials": len(outputs["labels"]),
                    "eer": percent(metrics["eer"]),
                    "precision": percent(metrics["precision"]),
                    "missing_rate": percent(metrics["missing_rate"]),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        rows.append(
            {
                "dataset": dataset_name,
                "num_trials": len(outputs["labels"]),
                "num_bonafide": int(np.sum(outputs["labels"] == 0)),
                "num_spoof": int(np.sum(outputs["labels"] == 1)),
                "eer": percent(metrics["eer"]),
                "precision": percent(metrics["precision"]),
                "missing_rate": percent(metrics["missing_rate"]),
                "spoof_accuracy": percent(metrics["spoof_accuracy"]),
                "bonafide_accuracy": percent(metrics["bonafide_accuracy"]),
                "overall_accuracy": percent(metrics["overall_accuracy"]),
                "fixed_threshold": metrics["fixed_threshold"],
                "eer_threshold": metrics["eer_threshold"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tn": metrics["tn"],
            }
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(overall, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "num_trials",
        "num_bonafide",
        "num_spoof",
        "eer",
        "precision",
        "missing_rate",
        "spoof_accuracy",
        "bonafide_accuracy",
        "overall_accuracy",
        "fixed_threshold",
        "eer_threshold",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    with args.output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"output_json": str(args.output_json), "output_tsv": str(args.output_tsv), "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
