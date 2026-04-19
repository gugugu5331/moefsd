#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple
import sys

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv import ASVspoof2019Dataset, ASVspoof2021EvalDataset, FreshFourChannelMoE, build_model_config, collate_audio_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Fresh four-channel MoE + uncertainty training for ASVspoof")
    parser.add_argument("--database_path", type=Path, default=Path("/root/shared-nvme/data/LA"))
    parser.add_argument("--protocols_path", type=Path, default=Path("/root/shared-nvme/data/LA"))
    parser.add_argument("--asvspoof2021_path", type=Path, default=Path("/root/shared-nvme/data/asvspoof2021"))
    parser.add_argument("--keys_path", type=Path, default=Path("/root/shared-nvme/SLS_with_evidence/keys"))
    parser.add_argument("--fusion_method", type=str, default="soft_moe", choices=["soft_moe", "hard_top1_moe", "sparse_top2_moe", "uncertainty_aware_moe"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=64600)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--score_dir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default="fresh_four_expert_moe")
    parser.add_argument("--freeze_xlsr", action="store_true", default=False)
    parser.add_argument("--xlsr_bundle", type=str, default="WAV2VEC2_XLSR_300M")
    parser.add_argument("--resnet_pretrained", action="store_true", default=False)
    parser.add_argument("--expert_dim", type=int, default=256)
    parser.add_argument("--router_hidden_dim", type=int, default=256)
    parser.add_argument("--loss_name", type=str, default="ocsoftmax", choices=["ocsoftmax", "nll"])
    parser.add_argument("--ocsoftmax_alpha", type=float, default=20.0)
    parser.add_argument("--ocsoftmax_r_real", type=float, default=0.9)
    parser.add_argument("--ocsoftmax_r_fake", type=float, default=0.2)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--balance_weight", type=float, default=0.01)
    parser.add_argument("--uncertainty_weight", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--eval_df_if_available", action="store_true", default=False)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_eer_threshold(bona_scores: np.ndarray, spoof_scores: np.ndarray) -> Tuple[float, float]:
    thresholds = np.unique(np.concatenate([bona_scores, spoof_scores]))
    best_gap = float("inf")
    best_eer = 1.0
    best_threshold = 0.0
    for threshold in thresholds:
        miss_rate = float(np.mean(bona_scores <= threshold))
        false_accept = float(np.mean(spoof_scores > threshold))
        gap = abs(miss_rate - false_accept)
        if gap < best_gap:
            best_gap = gap
            best_eer = 0.5 * (miss_rate + false_accept)
            best_threshold = float(threshold)
    return best_eer, best_threshold


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred_bona = scores > threshold
    true_bona = labels == 0
    tp = float(np.sum(pred_bona & true_bona))
    fp = float(np.sum(pred_bona & ~true_bona))
    fn = float(np.sum((~pred_bona) & true_bona))
    precision = tp / max(tp + fp, 1.0)
    missing_rate = fn / max(float(np.sum(true_bona)), 1.0)
    return {
        "precision": precision,
        "missing_rate": missing_rate,
    }


def build_model(args: argparse.Namespace) -> FreshFourChannelMoE:
    config = build_model_config(
        fusion_method=args.fusion_method,
        loss_name=args.loss_name,
        expert_dim=args.expert_dim,
        router_hidden_dim=args.router_hidden_dim,
        freeze_xlsr=args.freeze_xlsr,
        xlsr_bundle=args.xlsr_bundle,
        resnet_pretrained=args.resnet_pretrained,
        ocsoftmax_alpha=args.ocsoftmax_alpha,
        ocsoftmax_r_real=args.ocsoftmax_r_real,
        ocsoftmax_r_fake=args.ocsoftmax_r_fake,
    )
    return FreshFourChannelMoE(**config)


def checkpoint_state_dict(model: FreshFourChannelMoE, freeze_xlsr: bool) -> Dict[str, torch.Tensor]:
    state_dict = model.state_dict()
    if not freeze_xlsr:
        return {key: value.detach().cpu() for key, value in state_dict.items()}
    filtered: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("expert_1.backbone."):
            continue
        filtered[key] = value.detach().cpu()
    return filtered


def save_checkpoint(
    model: FreshFourChannelMoE,
    args: argparse.Namespace,
    output_path: Path,
    epoch: int,
    best_dev_eer: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "best_dev_eer": best_dev_eer,
        "model_config": model.config,
        "state_dict": checkpoint_state_dict(model, freeze_xlsr=args.freeze_xlsr),
        "freeze_xlsr": args.freeze_xlsr,
    }
    torch.save(payload, output_path)


def load_checkpoint(model_path: Path, device: torch.device) -> FreshFourChannelMoE:
    payload = torch.load(model_path, map_location="cpu")
    model = FreshFourChannelMoE(**payload["model_config"])
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    if missing and not all(key.startswith("expert_1.backbone.") for key in missing):
        raise RuntimeError(f"Missing checkpoint keys: {missing}")
    return model.to(device)


def build_dataloaders(args: argparse.Namespace) -> Dict[str, DataLoader]:
    train_dataset = ASVspoof2019Dataset(
        database_root=args.database_path,
        protocols_root=args.protocols_path,
        split="train",
        max_length=args.max_length,
        random_crop=True,
    )
    dev_dataset = ASVspoof2019Dataset(
        database_root=args.database_path,
        protocols_root=args.protocols_path,
        split="dev",
        max_length=args.max_length,
        random_crop=False,
    )
    eval_dataset = ASVspoof2019Dataset(
        database_root=args.database_path,
        protocols_root=args.protocols_path,
        split="eval",
        max_length=args.max_length,
        random_crop=False,
    )
    eval21_la_dataset = ASVspoof2021EvalDataset(
        asvspoof2021_root=args.asvspoof2021_path,
        keys_root=args.keys_path,
        track="LA",
        phase="eval",
        max_length=args.max_length,
    )

    loaders = {
        "train": DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_audio_batch),
        "dev": DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_audio_batch),
        "eval": DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_audio_batch),
        "la21_eval": DataLoader(eval21_la_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_audio_batch),
    }

    df_dir = args.asvspoof2021_path / "ASVspoof2021_DF_eval"
    if args.eval_df_if_available and df_dir.exists():
        df_dataset = ASVspoof2021EvalDataset(
            asvspoof2021_root=args.asvspoof2021_path,
            keys_root=args.keys_path,
            track="DF",
            phase="eval",
            max_length=args.max_length,
        )
        loaders["df21_eval"] = DataLoader(df_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_audio_batch)
    return loaders


def run_epoch(
    model: FreshFourChannelMoE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "fused_loss": 0.0, "expert_loss": 0.0, "balance": 0.0, "uncertainty": 0.0}
    seen = 0
    for batch in loader:
        waveforms = batch["waveforms"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=args.amp):
            outputs = model(waveforms)
            loss_dict = model.compute_loss(
                outputs,
                labels,
                aux_weight=args.aux_weight,
                balance_weight=args.balance_weight,
                uncertainty_weight=args.uncertainty_weight,
            )
            loss = loss_dict["total"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        seen += batch_size
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["fused_loss"] += float(loss_dict["fused_loss"].cpu()) * batch_size
        totals["expert_loss"] += float(loss_dict["expert_loss"].cpu()) * batch_size
        totals["balance"] += float(loss_dict["balance"].cpu()) * batch_size
        totals["uncertainty"] += float(loss_dict["uncertainty"].cpu()) * batch_size

    return {key: value / max(seen, 1) for key, value in totals.items()}


@torch.no_grad()
def collect_split_outputs(
    model: FreshFourChannelMoE,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    utt_ids: List[str] = []
    fake_types: List[str] = []
    for batch in loader:
        waveforms = batch["waveforms"].to(device)
        outputs = model(waveforms)
        batch_scores = model.score_from_outputs(outputs).detach().cpu().numpy()
        scores.append(batch_scores)
        labels.append(batch["labels"].numpy())
        utt_ids.extend(batch["utt_ids"])
        fake_types.extend(batch["fake_types"])
    return {
        "scores": np.concatenate(scores, axis=0),
        "labels": np.concatenate(labels, axis=0),
        "utt_ids": utt_ids,
        "fake_types": fake_types,
    }


def write_scores_2019(output_path: Path, split_outputs: Dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for utt_id, fake_type, label, score in zip(
            split_outputs["utt_ids"],
            split_outputs["fake_types"],
            split_outputs["labels"],
            split_outputs["scores"],
        ):
            label_name = "spoof" if int(label) == 1 else "bonafide"
            handle.write(f"{utt_id} {fake_type} {label_name} {float(score)}\n")


def write_scores_2021(output_path: Path, split_outputs: Dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for utt_id, score in zip(split_outputs["utt_ids"], split_outputs["scores"]):
            handle.write(f"{utt_id} {float(score)}\n")


def summarize_split(split_outputs: Dict[str, object], threshold: float | None = None) -> Dict[str, float]:
    scores = split_outputs["scores"]
    labels = split_outputs["labels"]
    bona_scores = scores[labels == 0]
    spoof_scores = scores[labels == 1]
    eer, eer_threshold = compute_eer_threshold(bona_scores, spoof_scores)
    metrics_threshold = eer_threshold if threshold is None else threshold
    cls_metrics = classification_metrics(scores, labels, metrics_threshold)
    return {
        "eer": eer,
        "threshold": eer_threshold,
        "precision": cls_metrics["precision"],
        "missing_rate": cls_metrics["missing_rate"],
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.score_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_dataloaders(args)
    model = build_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp)

    best_dev_eer = float("inf")
    best_ckpt = args.output_dir / "best.pt"
    history: List[Dict[str, float]] = []

    for epoch in range(args.num_epochs):
        train_stats = run_epoch(model, loaders["train"], optimizer, scaler, device, args)
        dev_outputs = collect_split_outputs(model, loaders["dev"], device)
        dev_summary = summarize_split(dev_outputs)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_fused_loss": train_stats["fused_loss"],
            "train_expert_loss": train_stats["expert_loss"],
            "train_balance": train_stats["balance"],
            "train_uncertainty": train_stats["uncertainty"],
            "dev_eer": dev_summary["eer"],
            "dev_precision": dev_summary["precision"],
            "dev_missing_rate": dev_summary["missing_rate"],
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
        if dev_summary["eer"] < best_dev_eer:
            best_dev_eer = dev_summary["eer"]
            save_checkpoint(model, args, best_ckpt, epoch=epoch, best_dev_eer=best_dev_eer)

    reloaded = load_checkpoint(best_ckpt, device)
    dev_outputs = collect_split_outputs(reloaded, loaders["dev"], device)
    dev_summary = summarize_split(dev_outputs)
    eval_outputs = collect_split_outputs(reloaded, loaders["eval"], device)
    eval_summary = summarize_split(eval_outputs, threshold=dev_summary["threshold"])
    la21_outputs = collect_split_outputs(reloaded, loaders["la21_eval"], device)
    la21_summary = summarize_split(la21_outputs, threshold=dev_summary["threshold"])

    write_scores_2019(args.score_dir / "la19_dev.txt", dev_outputs)
    write_scores_2019(args.score_dir / "la19_eval.txt", eval_outputs)
    write_scores_2021(args.score_dir / "la21_eval.txt", la21_outputs)

    final_summary: Dict[str, object] = {
        "run_name": args.run_name,
        "fusion_method": args.fusion_method,
        "loss_name": args.loss_name,
        "ocsoftmax_alpha": args.ocsoftmax_alpha,
        "ocsoftmax_r_real": args.ocsoftmax_r_real,
        "ocsoftmax_r_fake": args.ocsoftmax_r_fake,
        "best_dev_eer": best_dev_eer,
        "dev": dev_summary,
        "la19_eval": eval_summary,
        "la21_eval": la21_summary,
        "checkpoint": str(best_ckpt),
        "history": history,
    }

    if "df21_eval" in loaders:
        df_outputs = collect_split_outputs(reloaded, loaders["df21_eval"], device)
        df_summary = summarize_split(df_outputs, threshold=dev_summary["threshold"])
        write_scores_2021(args.score_dir / "df21_eval.txt", df_outputs)
        final_summary["df21_eval"] = df_summary

    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(final_summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(final_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
