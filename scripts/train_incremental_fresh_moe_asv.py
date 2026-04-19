#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv import (
    FreshFourChannelMoE,
    MetadataAudioDataset,
    build_model_config,
    collate_audio_batch,
    deterministic_partition_samples,
    filter_samples_by_attack,
    load_asvspoof2019_metadata,
    load_asvspoof2021_metadata,
)


@dataclass
class StageSpec:
    name: str
    source: str
    attack_types: List[str]
    train_samples: List[Dict[str, object]]
    dev_samples: List[Dict[str, object]]
    test_samples: List[Dict[str, object]]


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 3407) -> None:
        self.capacity = max(int(capacity), 0)
        self.seed = int(seed)
        self._rng = random.Random(seed)
        self._buffers: Dict[int, List[Dict[str, object]]] = {0: [], 1: []}
        self._seen: Dict[int, int] = {0: 0, 1: 0}

    def add_samples(self, samples: Sequence[Dict[str, object]]) -> None:
        if self.capacity <= 0:
            return
        per_label_capacity = max(self.capacity // 2, 1)
        for sample in samples:
            label = int(sample["label"])
            self._seen[label] += 1
            bucket = self._buffers[label]
            if len(bucket) < per_label_capacity:
                bucket.append(dict(sample))
                continue
            replace_index = self._rng.randint(0, self._seen[label] - 1)
            if replace_index < per_label_capacity:
                bucket[replace_index] = dict(sample)

    def samples(self) -> List[Dict[str, object]]:
        merged: List[Dict[str, object]] = []
        for label in [0, 1]:
            merged.extend(dict(sample) for sample in self._buffers[label])
        self._rng.shuffle(merged)
        return merged

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._buffers.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Incremental four-channel MoE + uncertainty training for ASVspoof")
    parser.add_argument("--database_path", type=Path, default=Path("/root/shared-nvme/data/LA"))
    parser.add_argument("--protocols_path", type=Path, default=Path("/root/shared-nvme/data/LA"))
    parser.add_argument("--asvspoof2021_path", type=Path, default=Path("/root/shared-nvme/data/asvspoof2021"))
    parser.add_argument("--keys_path", type=Path, default=Path("/root/shared-nvme/SLS_with_evidence/keys"))
    parser.add_argument("--fusion_method", type=str, default="soft_moe", choices=["soft_moe", "hard_top1_moe", "sparse_top2_moe", "uncertainty_aware_moe"])
    parser.add_argument("--protocol_name", type=str, default="hybrid_2019_2021_holdout", choices=["hybrid_2019_2021_holdout", "asv2019_attack_order"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--stage_epochs", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=64600)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--score_dir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default="incremental_four_expert_moe")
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
    parser.add_argument("--distill_weight", type=float, default=0.5)
    parser.add_argument("--replay_budget", type=int, default=4096)
    parser.add_argument("--train_ratio_2021", type=float, default=0.6)
    parser.add_argument("--dev_ratio_2021", type=float, default=0.2)
    parser.add_argument("--freeze_experts_after_stage0", dest="freeze_experts_after_stage0", action="store_true", default=True)
    parser.add_argument("--no_freeze_experts_after_stage0", dest="freeze_experts_after_stage0", action="store_false")
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--max_stage_train_samples", type=int, default=0)
    parser.add_argument("--max_stage_dev_samples", type=int, default=0)
    parser.add_argument("--max_stage_test_samples", type=int, default=0)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    stage_index: int,
    epoch: int,
    best_dev_eer: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage_index": stage_index,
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


def maybe_limit_samples(
    samples: Sequence[Dict[str, object]],
    limit: int,
    seed: int,
    salt: str,
) -> List[Dict[str, object]]:
    if limit <= 0 or len(samples) <= limit:
        return [dict(sample) for sample in samples]
    rng = random.Random(f"{seed}:{salt}")
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    selected = sorted(indices[:limit])
    return [dict(samples[index]) for index in selected]


def build_incremental_protocol(args: argparse.Namespace) -> Tuple[List[StageSpec], Dict[str, List[Dict[str, object]]]]:
    la19_train = load_asvspoof2019_metadata(args.database_path, args.protocols_path, split="train")
    la19_dev = load_asvspoof2019_metadata(args.database_path, args.protocols_path, split="dev")
    la19_eval = load_asvspoof2019_metadata(args.database_path, args.protocols_path, split="eval")
    final_eval_sets: Dict[str, List[Dict[str, object]]] = {
        "la19_eval_full": maybe_limit_samples(la19_eval, args.max_stage_test_samples, args.seed, "la19_eval_full"),
    }

    stages: List[StageSpec] = []
    la19_groups = [
        ("stage1_la19_a01_a02", ["A01", "A02"]),
        ("stage2_la19_a03_a04", ["A03", "A04"]),
        ("stage3_la19_a05_a06", ["A05", "A06"]),
    ]
    for stage_name, attacks in la19_groups:
        stages.append(
            StageSpec(
                name=stage_name,
                source="asvspoof2019",
                attack_types=list(attacks),
                train_samples=maybe_limit_samples(filter_samples_by_attack(la19_train, attacks, keep_bonafide=True), args.max_stage_train_samples, args.seed, f"{stage_name}:train"),
                dev_samples=maybe_limit_samples(filter_samples_by_attack(la19_dev, attacks, keep_bonafide=True), args.max_stage_dev_samples, args.seed, f"{stage_name}:dev"),
                test_samples=maybe_limit_samples(filter_samples_by_attack(la19_eval, attacks, keep_bonafide=True), args.max_stage_test_samples, args.seed, f"{stage_name}:test"),
            )
        )

    if args.protocol_name == "asv2019_attack_order":
        la21_eval = load_asvspoof2021_metadata(args.asvspoof2021_path, args.keys_path, track="LA", phase="eval")
        final_eval_sets["la21_eval_full"] = maybe_limit_samples(la21_eval, args.max_stage_test_samples, args.seed, "la21_eval_full")
        return stages, final_eval_sets

    la21_eval = load_asvspoof2021_metadata(args.asvspoof2021_path, args.keys_path, track="LA", phase="eval")
    la21_partition = deterministic_partition_samples(
        la21_eval,
        train_ratio=args.train_ratio_2021,
        dev_ratio=args.dev_ratio_2021,
        salt=f"{args.protocol_name}:{args.seed}",
    )
    la21_groups = [
        ("stage4_la21_a07_a10", ["A07", "A08", "A09", "A10"]),
        ("stage5_la21_a11_a14", ["A11", "A12", "A13", "A14"]),
        ("stage6_la21_a15_a19", ["A15", "A16", "A17", "A18", "A19"]),
    ]
    for stage_name, attacks in la21_groups:
        stages.append(
            StageSpec(
                name=stage_name,
                source="asvspoof2021_holdout",
                attack_types=list(attacks),
                train_samples=maybe_limit_samples(filter_samples_by_attack(la21_partition["train"], attacks, keep_bonafide=True), args.max_stage_train_samples, args.seed, f"{stage_name}:train"),
                dev_samples=maybe_limit_samples(filter_samples_by_attack(la21_partition["dev"], attacks, keep_bonafide=True), args.max_stage_dev_samples, args.seed, f"{stage_name}:dev"),
                test_samples=maybe_limit_samples(filter_samples_by_attack(la21_partition["test"], attacks, keep_bonafide=True), args.max_stage_test_samples, args.seed, f"{stage_name}:test"),
            )
        )

    final_eval_sets["la21_eval_holdout"] = maybe_limit_samples(
        la21_partition["test"],
        args.max_stage_test_samples,
        args.seed,
        "la21_eval_holdout",
    )
    return stages, final_eval_sets


def build_loader(
    samples: Sequence[Dict[str, object]],
    batch_size: int,
    num_workers: int,
    max_length: int,
    shuffle: bool,
    random_crop: bool,
) -> DataLoader:
    dataset = MetadataAudioDataset(samples, max_length=max_length, random_crop=random_crop)
    drop_last = shuffle and len(dataset) >= batch_size
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_audio_batch,
    )


def set_stage_trainable(model: FreshFourChannelMoE, stage_index: int, freeze_experts_after_stage0: bool) -> List[str]:
    freeze_xlsr = bool(model.config.get("freeze_xlsr", False))
    for name, param in model.named_parameters():
        param.requires_grad = not (freeze_xlsr and name.startswith("expert_1.backbone."))
    if stage_index > 0 and freeze_experts_after_stage0:
        for module_name in ["expert_1", "expert_2", "expert_3", "expert_4"]:
            module = getattr(model, module_name)
            for param in module.parameters():
                param.requires_grad = False
        for param in model.router.parameters():
            param.requires_grad = True
        for head in model.expert_ocsoftmax:
            for param in head.parameters():
                param.requires_grad = True
        for param in model.fused_ocsoftmax.parameters():
            param.requires_grad = True
    return [name for name, param in model.named_parameters() if param.requires_grad]


def build_teacher(model: FreshFourChannelMoE) -> FreshFourChannelMoE:
    teacher = copy.deepcopy(model)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher


def compute_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 1e-3), all_scores[indices]))
    return frr, far, thresholds


def compute_eer_threshold(bona_scores: np.ndarray, spoof_scores: np.ndarray) -> Tuple[float, float]:
    frr, far, thresholds = compute_det_curve(bona_scores, spoof_scores)
    min_index = int(np.argmin(np.abs(frr - far)))
    eer = float(np.mean((frr[min_index], far[min_index])))
    return eer, float(thresholds[min_index])


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    pred_bona = scores > threshold
    true_bona = labels == 0
    tp = float(np.sum(pred_bona & true_bona))
    fp = float(np.sum(pred_bona & ~true_bona))
    fn = float(np.sum((~pred_bona) & true_bona))
    precision = tp / max(tp + fp, 1.0)
    missing_rate = fn / max(float(np.sum(true_bona)), 1.0)
    return {"precision": precision, "missing_rate": missing_rate}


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


def summarize_split(split_outputs: Dict[str, object], threshold: float | None = None) -> Dict[str, float]:
    scores = split_outputs["scores"]
    labels = split_outputs["labels"]
    bona_scores = scores[labels == 0]
    spoof_scores = scores[labels == 1]
    if bona_scores.size == 0 or spoof_scores.size == 0:
        return {"eer": float("nan"), "threshold": float("nan"), "precision": float("nan"), "missing_rate": float("nan")}
    eer, eer_threshold = compute_eer_threshold(bona_scores, spoof_scores)
    metrics_threshold = eer_threshold if threshold is None else threshold
    cls_metrics = classification_metrics(scores, labels, metrics_threshold)
    return {
        "eer": eer,
        "threshold": eer_threshold,
        "precision": cls_metrics["precision"],
        "missing_rate": cls_metrics["missing_rate"],
    }


def compute_distillation_loss(student_outputs: Dict[str, object], teacher_outputs: Dict[str, object]) -> torch.Tensor:
    fused_kl = F.kl_div(
        torch.log(student_outputs["fused_probs"].clamp_min(1e-8)),
        teacher_outputs["fused_probs"].detach().clamp_min(1e-8),
        reduction="batchmean",
    )
    expert_kl = F.kl_div(
        torch.log(student_outputs["expert_probs"].clamp_min(1e-8)),
        teacher_outputs["expert_probs"].detach().clamp_min(1e-8),
        reduction="batchmean",
    )
    gate_mse = F.mse_loss(student_outputs["gate_weights"], teacher_outputs["gate_weights"].detach())
    embed_mse = F.mse_loss(student_outputs["fused_embedding"], teacher_outputs["fused_embedding"].detach())
    return fused_kl + 0.5 * expert_kl + 0.1 * gate_mse + 0.1 * embed_mse


def run_stage_epoch(
    model: FreshFourChannelMoE,
    teacher: FreshFourChannelMoE | None,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.train()
    totals = {
        "loss": 0.0,
        "fused_loss": 0.0,
        "expert_loss": 0.0,
        "balance": 0.0,
        "uncertainty": 0.0,
        "distill": 0.0,
    }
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
            distill_loss = torch.zeros((), device=device)
            if teacher is not None and args.distill_weight > 0.0:
                with torch.no_grad():
                    teacher_outputs = teacher(waveforms)
                distill_loss = compute_distillation_loss(outputs, teacher_outputs)
            loss = loss_dict["total"] + args.distill_weight * distill_loss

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
        totals["distill"] += float(distill_loss.detach().cpu()) * batch_size

    return {key: value / max(seen, 1) for key, value in totals.items()}


def evaluate_named_splits(
    model: FreshFourChannelMoE,
    split_loaders: Dict[str, DataLoader],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    summaries: Dict[str, Dict[str, float]] = {}
    for name, loader in split_loaders.items():
        outputs = collect_split_outputs(model, loader, device)
        summaries[name] = summarize_split(outputs)
    return summaries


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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.score_dir.mkdir(parents=True, exist_ok=True)

    stages, final_eval_sets = build_incremental_protocol(args)
    model = build_model(args).to(device)
    replay_buffer = ReplayBuffer(capacity=args.replay_budget, seed=args.seed)

    global_best_dev: Dict[str, float] = {}
    stage_history: List[Dict[str, object]] = []

    for stage_index, stage in enumerate(stages):
        teacher = build_teacher(model) if stage_index > 0 and args.distill_weight > 0.0 else None
        trainable_names = set_stage_trainable(model, stage_index, args.freeze_experts_after_stage0)

        combined_train_samples = [dict(sample) for sample in stage.train_samples]
        replay_samples = replay_buffer.samples()
        combined_train_samples.extend(replay_samples)
        train_loader = build_loader(
            combined_train_samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            shuffle=True,
            random_crop=True,
        )
        current_dev_loader = build_loader(
            stage.dev_samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            shuffle=False,
            random_crop=False,
        )
        seen_dev_loaders = {
            prev_stage.name: build_loader(
                prev_stage.dev_samples,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                max_length=args.max_length,
                shuffle=False,
                random_crop=False,
            )
            for prev_stage in stages[: stage_index + 1]
        }

        optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
        scaler = GradScaler(enabled=args.amp)

        best_dev_eer = float("nan")
        stage_ckpt = args.output_dir / f"stage_{stage_index + 1:02d}_{stage.name}_best.pt"
        epoch_records: List[Dict[str, float]] = []

        for epoch in range(args.stage_epochs):
            train_stats = run_stage_epoch(model, teacher, train_loader, optimizer, scaler, device, args)
            dev_outputs = collect_split_outputs(model, current_dev_loader, device)
            dev_summary = summarize_split(dev_outputs)
            epoch_summary = {
                "stage_index": stage_index,
                "stage_name": stage.name,
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_fused_loss": train_stats["fused_loss"],
                "train_expert_loss": train_stats["expert_loss"],
                "train_balance": train_stats["balance"],
                "train_uncertainty": train_stats["uncertainty"],
                "train_distill": train_stats["distill"],
                "dev_eer": dev_summary["eer"],
                "dev_precision": dev_summary["precision"],
                "dev_missing_rate": dev_summary["missing_rate"],
            }
            epoch_records.append(epoch_summary)
            print(json.dumps(epoch_summary, ensure_ascii=False))
            current_dev_eer = float(dev_summary["eer"])
            should_save = not stage_ckpt.exists() or (
                np.isfinite(current_dev_eer) and (not np.isfinite(best_dev_eer) or current_dev_eer < best_dev_eer)
            )
            if should_save:
                if np.isfinite(current_dev_eer):
                    best_dev_eer = current_dev_eer
                save_checkpoint(model, args, stage_ckpt, stage_index=stage_index, epoch=epoch, best_dev_eer=best_dev_eer)

        model = load_checkpoint(stage_ckpt, device)
        seen_dev_summaries = evaluate_named_splits(model, seen_dev_loaders, device)
        previous_best_dev = dict(global_best_dev)
        forgetting_values = [
            max(0.0, seen_dev_summaries[split_name]["eer"] - previous_best_dev.get(split_name, seen_dev_summaries[split_name]["eer"]))
            for split_name in seen_dev_summaries
            if split_name != stage.name and np.isfinite(seen_dev_summaries[split_name]["eer"])
        ]
        forgetting = float(np.mean(forgetting_values)) if forgetting_values else 0.0
        for split_name, summary in seen_dev_summaries.items():
            if np.isfinite(summary["eer"]):
                global_best_dev[split_name] = min(global_best_dev.get(split_name, float("inf")), summary["eer"])

        stage_test_loader = build_loader(
            stage.test_samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            shuffle=False,
            random_crop=False,
        )
        stage_test_outputs = collect_split_outputs(model, stage_test_loader, device)
        stage_test_summary = summarize_split(stage_test_outputs, threshold=seen_dev_summaries[stage.name]["threshold"])

        replay_buffer.add_samples(stage.train_samples)
        stage_record: Dict[str, object] = {
            "stage_index": stage_index,
            "stage_name": stage.name,
            "source": stage.source,
            "attack_types": stage.attack_types,
            "train_samples": len(stage.train_samples),
            "replay_samples_used": len(replay_samples),
            "replay_samples_after_stage": len(replay_buffer),
            "trainable_param_count": len(trainable_names),
            "trainable_param_preview": trainable_names[:16],
            "best_dev_eer": best_dev_eer,
            "seen_dev": seen_dev_summaries,
            "stage_test": stage_test_summary,
            "forgetting": forgetting,
            "checkpoint": str(stage_ckpt),
            "history": epoch_records,
        }
        stage_history.append(stage_record)
        print(
            json.dumps(
                {
                    "stage_complete": {
                        "stage_index": stage_index,
                        "stage_name": stage.name,
                        "best_dev_eer": best_dev_eer,
                        "stage_test_eer": stage_test_summary["eer"],
                        "forgetting": forgetting,
                        "replay_samples_after_stage": len(replay_buffer),
                        "trainable_param_count": len(trainable_names),
                    }
                },
                ensure_ascii=False,
            )
        )

    final_eval_summary: Dict[str, Dict[str, float]] = {}
    for split_name, samples in final_eval_sets.items():
        loader = build_loader(
            samples,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_length=args.max_length,
            shuffle=False,
            random_crop=False,
        )
        outputs = collect_split_outputs(model, loader, device)
        summary = summarize_split(outputs)
        final_eval_summary[split_name] = summary
        if split_name.startswith("la19"):
            write_scores_2019(args.score_dir / f"{split_name}.txt", outputs)
        else:
            write_scores_2021(args.score_dir / f"{split_name}.txt", outputs)

    summary_payload: Dict[str, object] = {
        "run_name": args.run_name,
        "protocol_name": args.protocol_name,
        "fusion_method": args.fusion_method,
        "loss_name": args.loss_name,
        "freeze_experts_after_stage0": args.freeze_experts_after_stage0,
        "aux_weight": args.aux_weight,
        "balance_weight": args.balance_weight,
        "uncertainty_weight": args.uncertainty_weight,
        "distill_weight": args.distill_weight,
        "replay_budget": args.replay_budget,
        "stage_epochs": args.stage_epochs,
        "stages": stage_history,
        "final_eval": final_eval_summary,
    }

    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({"final_summary": summary_payload}, ensure_ascii=False))


if __name__ == "__main__":
    main()
