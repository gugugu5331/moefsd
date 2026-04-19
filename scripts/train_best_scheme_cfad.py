#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv import (
    CFADDataset,
    FreshFourChannelMoE,
    MetadataAudioDataset,
    build_model_config,
    collate_audio_batch,
    load_cfad_metadata,
    load_metadata_manifest,
    load_replaydf_metadata,
)
from fresh_moe_asv.score_fusion import (
    classification_metrics as spoof_classification_metrics,
    compute_eer_threshold as generic_compute_eer_threshold,
    select_threshold_by_precision_missing,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Fresh four-scheme training on CFAD noisy Chinese dataset")
    parser.add_argument("--cfad_root", type=Path, default=Path("/root/shared-nvme/data/CFAD/FAD"))
    parser.add_argument("--variant", type=str, default="noise", choices=["noise", "clean"])
    parser.add_argument("--train_manifest", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent_workers", action="store_true", default=False)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine"])
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--max_length", type=int, default=64600)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--score_dir", type=Path, required=True)
    parser.add_argument("--init_checkpoint", type=Path, default=None)
    parser.add_argument("--run_name", type=str, default="best_scheme_cfad_noise")
    parser.add_argument(
        "--fusion_method",
        type=str,
        default="sparse_top2_moe",
        choices=["soft_moe", "hard_top1_moe", "sparse_top2_moe", "uncertainty_aware_moe"],
    )
    parser.add_argument("--freeze_xlsr", action="store_true", default=False)
    parser.add_argument("--xlsr_bundle", type=str, default="WAV2VEC2_XLSR_300M")
    parser.add_argument("--resnet_pretrained", action="store_true", default=False)
    parser.add_argument("--expert_dim", type=int, default=256)
    parser.add_argument("--router_hidden_dim", type=int, default=256)
    parser.add_argument("--active_experts", type=str, default="1,2,3,4")
    parser.add_argument("--loss_name", type=str, default="ocsoftmax", choices=["ocsoftmax", "nll"])
    parser.add_argument("--ocsoftmax_alpha", type=float, default=20.0)
    parser.add_argument("--ocsoftmax_r_real", type=float, default=0.9)
    parser.add_argument("--ocsoftmax_r_fake", type=float, default=0.2)
    parser.add_argument("--aux_weight", type=float, default=0.25)
    parser.add_argument("--balance_weight", type=float, default=0.01)
    parser.add_argument("--uncertainty_weight", type=float, default=0.0)
    parser.add_argument("--augment_train", action="store_true", default=False)
    parser.add_argument("--rir_root", type=Path, default=Path("/root/shared-nvme/data/RIRS_NOISES"))
    parser.add_argument("--noise_root", type=Path, default=Path("/root/shared-nvme/data/MUSAN"))
    parser.add_argument("--use_replaydf", action="store_true", default=False)
    parser.add_argument("--replaydf_root", type=Path, default=Path("/root/shared-nvme/data/ReplayDF"))
    parser.add_argument("--rir_prob", type=float, default=0.35)
    parser.add_argument("--noise_prob", type=float, default=0.35)
    parser.add_argument("--replay_prob", type=float, default=0.30)
    parser.add_argument("--snr_min_db", type=float, default=5.0)
    parser.add_argument("--snr_max_db", type=float, default=20.0)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--selection_mode", type=str, default="eer", choices=["eer", "precision_missing_spoof"])
    parser.add_argument("--target_precision", type=float, default=0.995)
    parser.add_argument("--target_missing_rate", type=float, default=0.01)
    parser.add_argument("--pm_loss_weight", type=float, default=0.0)
    parser.add_argument("--pm_threshold", type=float, default=0.0)
    parser.add_argument("--pm_temperature", type=float, default=0.25)
    parser.add_argument("--pm_precision_weight", type=float, default=1.0)
    parser.add_argument("--pm_missing_weight", type=float, default=1.0)
    parser.add_argument("--mid_eval_interval", type=int, default=0)
    parser.add_argument("--mid_eval_dev_batches", type=int, default=0)
    return parser.parse_args()


def parse_active_experts(spec: str) -> List[int]:
    tokens = [token.strip() for token in str(spec).split(",") if token.strip()]
    experts = sorted({int(token) for token in tokens})
    if not experts:
        raise ValueError("active_experts cannot be empty")
    if any(index not in {1, 2, 3, 4} for index in experts):
        raise ValueError(f"Unsupported active_experts: {spec}")
    return experts


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime() -> None:
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def dataloader_worker_init(_: int) -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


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
    tp = int(np.sum(pred_bona & true_bona))
    fp = int(np.sum(pred_bona & ~true_bona))
    fn = int(np.sum((~pred_bona) & true_bona))
    tn = int(np.sum((~pred_bona) & ~true_bona))
    precision = tp / max(tp + fp, 1.0)
    missing_rate = fn / max(float(np.sum(true_bona)), 1.0)
    bona_accuracy = tp / max(tp + fn, 1.0)
    spoof_accuracy = tn / max(tn + fp, 1.0)
    overall_accuracy = (tp + tn) / max(len(labels), 1)
    return {
        "precision": precision,
        "missing_rate": missing_rate,
        "bona_accuracy": bona_accuracy,
        "spoof_accuracy": spoof_accuracy,
        "overall_accuracy": overall_accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_precision_missing_surrogate(
    bona_scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.0,
    temperature: float = 0.25,
    precision_weight: float = 1.0,
    missing_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    spoof_scores = -bona_scores
    scale = max(float(temperature), 1e-4)
    probs = torch.sigmoid((spoof_scores - float(threshold)) / scale)
    targets = (labels == 1).float()

    soft_tp = torch.sum(probs * targets)
    soft_fp = torch.sum(probs * (1.0 - targets))
    soft_fn = torch.sum((1.0 - probs) * targets)

    soft_precision = soft_tp / (soft_tp + soft_fp + 1e-6)
    soft_missing = soft_fn / (soft_tp + soft_fn + 1e-6)
    loss = float(precision_weight) * (1.0 - soft_precision) + float(missing_weight) * soft_missing
    return {
        "loss": loss,
        "soft_precision": soft_precision,
        "soft_missing": soft_missing,
    }


def build_model(args: argparse.Namespace) -> FreshFourChannelMoE:
    config = build_model_config(
        active_experts=parse_active_experts(args.active_experts),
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


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if args.scheduler == "none":
        return None

    min_lr_ratio = min(max(args.min_lr / max(args.lr, 1e-12), 0.0), 1.0)
    warmup_epochs = max(int(args.warmup_epochs), 0)
    total_epochs = max(int(args.num_epochs), 1)

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)

        cosine_span = max(total_epochs - warmup_epochs, 1)
        progress = float(epoch - warmup_epochs + 1) / float(cosine_span)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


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


def initialize_model_from_checkpoint(model: FreshFourChannelMoE, checkpoint_path: Path) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys when initializing model: {unexpected}")
    if missing and not all(key.startswith("expert_1.backbone.") for key in missing):
        raise RuntimeError(f"Missing checkpoint keys when initializing model: {missing}")


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    args: argparse.Namespace,
) -> DataLoader:
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "collate_fn": collate_audio_batch,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(int(args.prefetch_factor), 2)
        loader_kwargs["persistent_workers"] = bool(args.persistent_workers)
        loader_kwargs["worker_init_fn"] = dataloader_worker_init
    return DataLoader(**loader_kwargs)


def build_dataloaders(args: argparse.Namespace) -> Tuple[Dict[str, DataLoader], Dict[str, int]]:
    if args.train_manifest is not None:
        train_samples = load_metadata_manifest(args.train_manifest)
        cfad_train_samples = [sample for sample in train_samples if str(sample.get("source_dataset", "")).startswith("cfad_")]
        replaydf_train_samples = [sample for sample in train_samples if str(sample.get("source_dataset", "")).startswith("replaydf_")]
        train_dataset = MetadataAudioDataset(
            samples=train_samples,
            max_length=args.max_length,
            random_crop=False,
            sample_rate=16000,
            enable_augment=False,
        )
    else:
        cfad_train_samples = load_cfad_metadata(
            cfad_root=args.cfad_root,
            variant=args.variant,
            split="train",
        )
        replaydf_train_samples = []
        if args.use_replaydf:
            replaydf_train_samples = load_replaydf_metadata(args.replaydf_root)

        train_dataset = MetadataAudioDataset(
            samples=[*cfad_train_samples, *replaydf_train_samples],
            max_length=args.max_length,
            random_crop=True,
            sample_rate=16000,
            enable_augment=args.augment_train,
            rir_root=args.rir_root,
            noise_root=args.noise_root,
            rir_prob=args.rir_prob,
            noise_prob=args.noise_prob,
            replay_prob=args.replay_prob,
            snr_min_db=args.snr_min_db,
            snr_max_db=args.snr_max_db,
        )
    dev_dataset = CFADDataset(
        cfad_root=args.cfad_root,
        variant=args.variant,
        split="dev",
        max_length=args.max_length,
        random_crop=False,
    )
    test_dataset = CFADDataset(
        cfad_root=args.cfad_root,
        variant=args.variant,
        split="test",
        max_length=args.max_length,
        random_crop=False,
    )
    loaders = {
        "train": make_loader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, args=args),
        "dev": make_loader(dev_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, args=args),
        "test": make_loader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, args=args),
    }
    dataset_info = {
        "active_experts": parse_active_experts(args.active_experts),
        "cfad_train_samples": len(cfad_train_samples),
        "replaydf_train_samples": len(replaydf_train_samples),
        "train_samples": len(train_dataset),
        "dev_samples": len(dev_dataset),
        "test_samples": len(test_dataset),
        "train_manifest": str(args.train_manifest) if args.train_manifest is not None else None,
    }
    return loaders, dataset_info


def run_epoch(
    model: FreshFourChannelMoE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    args: argparse.Namespace,
    epoch: int,
    dev_loader: DataLoader | None = None,
) -> Dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "fused_loss": 0.0,
        "expert_loss": 0.0,
        "balance": 0.0,
        "uncertainty": 0.0,
        "pm_loss": 0.0,
        "pm_soft_precision": 0.0,
        "pm_soft_missing": 0.0,
    }
    seen = 0
    accum_steps = max(int(args.grad_accum_steps), 1)
    log_interval = max(int(args.log_interval), 0)
    epoch_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        waveforms = batch["waveforms"].to(device)
        labels = batch["labels"].to(device)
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
            pm_stats = None
            if args.pm_loss_weight > 0.0:
                pm_stats = compute_precision_missing_surrogate(
                    bona_scores=model.score_from_outputs(outputs),
                    labels=labels,
                    threshold=args.pm_threshold,
                    temperature=args.pm_temperature,
                    precision_weight=args.pm_precision_weight,
                    missing_weight=args.pm_missing_weight,
                )
                loss = loss + args.pm_loss_weight * pm_stats["loss"]
        scaler.scale(loss / accum_steps).backward()

        should_step = (batch_index + 1) % accum_steps == 0 or (batch_index + 1) == len(loader)
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        seen += batch_size
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["fused_loss"] += float(loss_dict["fused_loss"].cpu()) * batch_size
        totals["expert_loss"] += float(loss_dict["expert_loss"].cpu()) * batch_size
        totals["balance"] += float(loss_dict["balance"].cpu()) * batch_size
        totals["uncertainty"] += float(loss_dict["uncertainty"].cpu()) * batch_size
        if pm_stats is not None:
            totals["pm_loss"] += float(pm_stats["loss"].detach().cpu()) * batch_size
            totals["pm_soft_precision"] += float(pm_stats["soft_precision"].detach().cpu()) * batch_size
            totals["pm_soft_missing"] += float(pm_stats["soft_missing"].detach().cpu()) * batch_size
        if log_interval > 0 and ((batch_index + 1) % log_interval == 0 or (batch_index + 1) == len(loader)):
            elapsed = time.time() - epoch_start
            avg_batch_sec = elapsed / max(batch_index + 1, 1)
            remaining_batches = max(len(loader) - (batch_index + 1), 0)
            progress_summary = {
                "event": "batch_progress",
                "epoch": epoch,
                "batch": batch_index + 1,
                "num_batches": len(loader),
                "seen_samples": seen,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "avg_loss": totals["loss"] / max(seen, 1),
                "avg_fused_loss": totals["fused_loss"] / max(seen, 1),
                "avg_expert_loss": totals["expert_loss"] / max(seen, 1),
                "avg_balance": totals["balance"] / max(seen, 1),
                "avg_uncertainty": totals["uncertainty"] / max(seen, 1),
                "avg_pm_loss": totals["pm_loss"] / max(seen, 1),
                "avg_pm_soft_precision": totals["pm_soft_precision"] / max(seen, 1),
                "avg_pm_soft_missing": totals["pm_soft_missing"] / max(seen, 1),
                "elapsed_sec": elapsed,
                "avg_batch_sec": avg_batch_sec,
                "eta_sec": remaining_batches * avg_batch_sec,
            }
            print(json.dumps(progress_summary, ensure_ascii=False))
        if (
            dev_loader is not None
            and args.mid_eval_interval > 0
            and (batch_index + 1) % int(args.mid_eval_interval) == 0
            and (batch_index + 1) != len(loader)
        ):
            mid_outputs = collect_split_outputs(
                model,
                dev_loader,
                device,
                max_batches=(None if args.mid_eval_dev_batches <= 0 else args.mid_eval_dev_batches),
            )
            mid_labels = np.asarray(mid_outputs["labels"])
            num_positive = int(np.sum(mid_labels == 1))
            num_negative = int(np.sum(mid_labels == 0))
            if num_positive == 0 or num_negative == 0:
                print(
                    json.dumps(
                        {
                            "event": "mid_eval_skipped",
                            "epoch": epoch,
                            "batch": batch_index + 1,
                            "reason": "single_class_subset",
                            "num_positive": num_positive,
                            "num_negative": num_negative,
                            "dev_eval_batches": (
                                len(dev_loader) if args.mid_eval_dev_batches <= 0 else args.mid_eval_dev_batches
                            ),
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                mid_spoof_summary = summarize_spoof_operating_point(
                    mid_outputs,
                    target_precision=args.target_precision,
                    target_missing_rate=args.target_missing_rate,
                )
                print(
                    json.dumps(
                        {
                            "event": "mid_eval",
                            "epoch": epoch,
                            "batch": batch_index + 1,
                            "dev_spoof_precision": mid_spoof_summary["precision"],
                            "dev_spoof_missing_rate": mid_spoof_summary["missing_rate"],
                            "dev_spoof_selected_threshold": mid_spoof_summary["selected_threshold"],
                            "dev_spoof_precision_target_met": mid_spoof_summary["precision_target_met"],
                            "dev_spoof_missing_target_met": mid_spoof_summary["missing_target_met"],
                            "dev_spoof_eer": mid_spoof_summary["eer"],
                            "dev_eval_batches": (
                                len(dev_loader) if args.mid_eval_dev_batches <= 0 else args.mid_eval_dev_batches
                            ),
                        },
                        ensure_ascii=False,
                    )
                )
            model.train()
    return {key: value / max(seen, 1) for key, value in totals.items()}


@torch.no_grad()
def collect_split_outputs(
    model: FreshFourChannelMoE,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> Dict[str, object]:
    model.eval()
    scores: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    utt_ids: List[str] = []
    fake_types: List[str] = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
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


def write_scores(output_path: Path, split_outputs: Dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("utt_id\tfake_type\tlabel\tscore\n")
        for utt_id, fake_type, label, score in zip(
            split_outputs["utt_ids"],
            split_outputs["fake_types"],
            split_outputs["labels"],
            split_outputs["scores"],
        ):
            label_name = "spoof" if int(label) == 1 else "bonafide"
            handle.write(f"{utt_id}\t{fake_type}\t{label_name}\t{float(score)}\n")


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
        **cls_metrics,
    }


def summarize_spoof_operating_point(
    split_outputs: Dict[str, object],
    target_precision: float,
    target_missing_rate: float,
    threshold: float | None = None,
) -> Dict[str, float]:
    raw_scores = split_outputs["scores"]
    labels = split_outputs["labels"]
    spoof_scores = -raw_scores
    negative_scores = spoof_scores[labels == 0]
    positive_scores = spoof_scores[labels == 1]
    has_both_classes = negative_scores.size > 0 and positive_scores.size > 0
    if has_both_classes:
        eer, eer_threshold = generic_compute_eer_threshold(
            negative_scores=negative_scores,
            positive_scores=positive_scores,
        )
    else:
        eer, eer_threshold = float("nan"), float("nan")

    if threshold is None:
        if not has_both_classes:
            raise ValueError("Need both bonafide and spoof samples to search spoof operating point.")
        operating_point = select_threshold_by_precision_missing(
            scores=spoof_scores,
            labels=labels,
            target_precision=target_precision,
            target_missing_rate=target_missing_rate,
        )
        threshold_source = "dev_search"
    else:
        metrics = spoof_classification_metrics(spoof_scores, labels, threshold)
        operating_point = {
            "threshold": float(threshold),
            "precision": float(metrics["precision"]),
            "missing_rate": float(metrics["missing_rate"]),
            "spoof_accuracy": float(metrics["spoof_accuracy"]),
            "bonafide_accuracy": float(metrics["bonafide_accuracy"]),
            "overall_accuracy": float(metrics["overall_accuracy"]),
            "tp": int(metrics["tp"]),
            "fp": int(metrics["fp"]),
            "fn": int(metrics["fn"]),
            "tn": int(metrics["tn"]),
            "target_precision": float(target_precision),
            "target_missing_rate": float(target_missing_rate),
            "precision_target_met": float(metrics["precision"] >= target_precision),
            "missing_target_met": float(metrics["missing_rate"] <= target_missing_rate),
        }
        threshold_source = "fixed_from_dev"

    return {
        "eer": float(eer),
        "eer_threshold": float(eer_threshold),
        "selected_threshold": float(operating_point["threshold"]),
        "precision": float(operating_point["precision"]),
        "missing_rate": float(operating_point["missing_rate"]),
        "spoof_accuracy": float(operating_point["spoof_accuracy"]),
        "bonafide_accuracy": float(operating_point["bonafide_accuracy"]),
        "overall_accuracy": float(operating_point["overall_accuracy"]),
        "tp": int(operating_point["tp"]),
        "fp": int(operating_point["fp"]),
        "fn": int(operating_point["fn"]),
        "tn": int(operating_point["tn"]),
        "target_precision": float(target_precision),
        "target_missing_rate": float(target_missing_rate),
        "precision_target_met": float(operating_point["precision_target_met"]),
        "missing_target_met": float(operating_point["missing_target_met"]),
        "threshold_source": threshold_source,
    }


def checkpoint_selection_key(
    selection_mode: str,
    dev_bona_summary: Dict[str, float],
    dev_spoof_summary: Dict[str, float],
) -> Tuple[float, ...]:
    if selection_mode == "eer":
        return (
            float(-dev_bona_summary["eer"]),
            float(dev_bona_summary["precision"]),
            float(-dev_bona_summary["missing_rate"]),
        )
    if selection_mode == "precision_missing_spoof":
        return (
            float(dev_spoof_summary["precision_target_met"]),
            float(dev_spoof_summary["precision"]),
            float(dev_spoof_summary["missing_target_met"]),
            float(-dev_spoof_summary["missing_rate"]),
            float(-dev_spoof_summary["eer"]),
            float(dev_spoof_summary["overall_accuracy"]),
        )
    raise ValueError(f"Unsupported selection_mode: {selection_mode}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    configure_runtime()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.score_dir.mkdir(parents=True, exist_ok=True)

    loaders, dataset_info = build_dataloaders(args)
    print(
        json.dumps(
            {
                "event": "dataset_info",
                "use_replaydf": args.use_replaydf,
                "num_workers": args.num_workers,
                "prefetch_factor": args.prefetch_factor,
                "persistent_workers": args.persistent_workers,
                "train_batches": len(loaders["train"]),
                "dev_batches": len(loaders["dev"]),
                "test_batches": len(loaders["test"]),
                "log_interval": args.log_interval,
                **dataset_info,
            },
            ensure_ascii=False,
        )
    )
    model = build_model(args).to(device)
    if args.init_checkpoint is not None:
        initialize_model_from_checkpoint(model, args.init_checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args)
    scaler = GradScaler(enabled=args.amp)

    best_dev_eer = float("inf")
    best_selection_key: Tuple[float, ...] | None = None
    best_ckpt = args.output_dir / "best.pt"
    history: List[Dict[str, float]] = []

    for epoch in range(args.num_epochs):
        train_stats = run_epoch(model, loaders["train"], optimizer, scaler, device, args, epoch=epoch, dev_loader=loaders["dev"])
        dev_outputs = collect_split_outputs(model, loaders["dev"], device)
        dev_summary = summarize_split(dev_outputs)
        dev_spoof_summary = summarize_spoof_operating_point(
            dev_outputs,
            target_precision=args.target_precision,
            target_missing_rate=args.target_missing_rate,
        )
        current_selection_key = checkpoint_selection_key(args.selection_mode, dev_summary, dev_spoof_summary)
        epoch_summary = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_stats["loss"],
            "train_fused_loss": train_stats["fused_loss"],
            "train_expert_loss": train_stats["expert_loss"],
            "train_balance": train_stats["balance"],
            "train_uncertainty": train_stats["uncertainty"],
            "train_pm_loss": train_stats["pm_loss"],
            "train_pm_soft_precision": train_stats["pm_soft_precision"],
            "train_pm_soft_missing": train_stats["pm_soft_missing"],
            "dev_eer": dev_summary["eer"],
            "dev_precision": dev_summary["precision"],
            "dev_missing_rate": dev_summary["missing_rate"],
            "dev_bona_accuracy": dev_summary["bona_accuracy"],
            "dev_spoof_accuracy": dev_summary["spoof_accuracy"],
            "dev_spoof_eer": dev_spoof_summary["eer"],
            "dev_spoof_selected_threshold": dev_spoof_summary["selected_threshold"],
            "dev_spoof_precision": dev_spoof_summary["precision"],
            "dev_spoof_missing_rate": dev_spoof_summary["missing_rate"],
            "dev_spoof_precision_target_met": dev_spoof_summary["precision_target_met"],
            "dev_spoof_missing_target_met": dev_spoof_summary["missing_target_met"],
            "selection_mode": args.selection_mode,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, ensure_ascii=False))
        if best_selection_key is None or current_selection_key > best_selection_key:
            best_selection_key = current_selection_key
            best_dev_eer = dev_summary["eer"]
            save_checkpoint(model, args, best_ckpt, epoch=epoch, best_dev_eer=best_dev_eer)
        if scheduler is not None:
            scheduler.step()

    reloaded = load_checkpoint(best_ckpt, device)
    dev_outputs = collect_split_outputs(reloaded, loaders["dev"], device)
    dev_summary = summarize_split(dev_outputs)
    dev_spoof_summary = summarize_spoof_operating_point(
        dev_outputs,
        target_precision=args.target_precision,
        target_missing_rate=args.target_missing_rate,
    )
    test_outputs = collect_split_outputs(reloaded, loaders["test"], device)
    test_summary = summarize_split(test_outputs, threshold=dev_summary["threshold"])
    test_spoof_summary = summarize_spoof_operating_point(
        test_outputs,
        target_precision=args.target_precision,
        target_missing_rate=args.target_missing_rate,
        threshold=dev_spoof_summary["selected_threshold"],
    )

    write_scores(args.score_dir / "cfad_noise_dev.tsv", dev_outputs)
    write_scores(args.score_dir / "cfad_noise_test.tsv", test_outputs)

    final_summary: Dict[str, object] = {
        "run_name": args.run_name,
        "dataset": "CFAD",
        "variant": args.variant,
        "fusion_method": args.fusion_method,
        "loss_name": args.loss_name,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "persistent_workers": args.persistent_workers,
        "init_checkpoint": None if args.init_checkpoint is None else str(args.init_checkpoint),
        "lr": args.lr,
        "min_lr": args.min_lr,
        "ocsoftmax_alpha": args.ocsoftmax_alpha,
        "ocsoftmax_r_real": args.ocsoftmax_r_real,
        "ocsoftmax_r_fake": args.ocsoftmax_r_fake,
        "augment_train": args.augment_train,
        "use_replaydf": args.use_replaydf,
        "replaydf_root": str(args.replaydf_root),
        "rir_root": str(args.rir_root),
        "noise_root": str(args.noise_root),
        "rir_prob": args.rir_prob,
        "noise_prob": args.noise_prob,
        "replay_prob": args.replay_prob,
        "snr_min_db": args.snr_min_db,
        "snr_max_db": args.snr_max_db,
        "selection_mode": args.selection_mode,
        "target_precision": args.target_precision,
        "target_missing_rate": args.target_missing_rate,
        "pm_loss_weight": args.pm_loss_weight,
        "pm_threshold": args.pm_threshold,
        "pm_temperature": args.pm_temperature,
        "pm_precision_weight": args.pm_precision_weight,
        "pm_missing_weight": args.pm_missing_weight,
        "mid_eval_interval": args.mid_eval_interval,
        "mid_eval_dev_batches": args.mid_eval_dev_batches,
        **dataset_info,
        "best_dev_eer": best_dev_eer,
        "dev": dev_summary,
        "test": test_summary,
        "dev_spoof_selection": dev_spoof_summary,
        "test_spoof_at_dev_threshold": test_spoof_summary,
        "best_selection_key": list(best_selection_key) if best_selection_key is not None else None,
        "checkpoint": str(best_ckpt),
        "history": history,
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(final_summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(final_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
