#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import fcntl
from typing import Dict, Tuple

import numpy as np


def compute_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))
    return frr, far, thresholds


def compute_eer(target_scores: np.ndarray, nontarget_scores: np.ndarray) -> Tuple[float, float]:
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    min_index = np.argmin(np.abs(frr - far))
    eer = float(np.mean((frr[min_index], far[min_index])))
    return eer, float(thresholds[min_index])


def load_scores(score_file: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    with score_file.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            utt_id = parts[0]
            score = float(parts[-1])
            scores[utt_id] = score
    return scores


def load_labels(dataset: str, key_file: Path, phase: str) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    with key_file.open("r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if dataset == "asv2019_la":
                if len(parts) < 5:
                    continue
                utt_id = parts[1]
                labels[utt_id] = parts[-1]
            elif dataset in {"asv2021_la", "asv2021_df"}:
                if len(parts) < 8:
                    continue
                if parts[7] != phase:
                    continue
                utt_id = parts[1]
                labels[utt_id] = parts[5]
            else:
                raise ValueError(f"Unsupported dataset: {dataset}")
    return labels


def evaluate(scores_dict: Dict[str, float], labels_dict: Dict[str, str], auto_negate: bool):
    paired = [(utt_id, score, labels_dict[utt_id]) for utt_id, score in scores_dict.items() if utt_id in labels_dict]
    if not paired:
        raise ValueError("No overlapping utterance ids between score file and labels.")

    scores = np.asarray([x[1] for x in paired], dtype=np.float64)
    labels = np.asarray([x[2] for x in paired])
    bona = scores[labels == "bonafide"]
    spoof = scores[labels == "spoof"]
    if bona.size == 0 or spoof.size == 0:
        raise ValueError("Need both bonafide and spoof samples to compute metrics.")

    eer, threshold = compute_eer(bona, spoof)
    negated = False
    if auto_negate:
        eer_neg, threshold_neg = compute_eer(-bona, -spoof)
        if eer_neg < eer:
            scores = -scores
            bona = scores[labels == "bonafide"]
            spoof = scores[labels == "spoof"]
            eer = eer_neg
            threshold = threshold_neg
            negated = True

    pred_bona = scores > threshold
    true_bona = labels == "bonafide"

    tp = int(np.sum(pred_bona & true_bona))
    fp = int(np.sum(pred_bona & (~true_bona)))
    fn = int(np.sum((~pred_bona) & true_bona))
    tn = int(np.sum((~pred_bona) & (~true_bona)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    missing_rate = fn / (tp + fn) if (tp + fn) else 0.0

    return {
        "num_trials": len(paired),
        "num_bonafide": int(bona.size),
        "num_spoof": int(spoof.size),
        "eer": eer * 100.0,
        "precision": precision * 100.0,
        "missing_rate": missing_rate * 100.0,
        "threshold": threshold,
        "negated_scores": negated,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def append_summary(summary_file: Path, scheme: str, split: str, score_file: Path, metrics: dict):
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scheme",
        "split",
        "score_file",
        "num_trials",
        "eer",
        "precision",
        "missing_rate",
        "threshold",
        "negated_scores",
        "tp",
        "fp",
        "fn",
        "tn",
    ]

    with summary_file.open("a+", newline="") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0, 2)
        write_header = f.tell() == 0
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        row = {"scheme": scheme, "split": split, "score_file": str(score_file)}
        row.update({k: metrics[k] for k in fieldnames if k in metrics})
        writer.writerow(row)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description="Compute ASVspoof EER / precision / missing rate.")
    parser.add_argument("--score-file", type=Path, required=True)
    parser.add_argument("--dataset", choices=["asv2019_la", "asv2021_la", "asv2021_df"], required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--phase", type=str, default="eval")
    parser.add_argument("--auto-negate", action="store_true", default=False)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument("--scheme", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    args = parser.parse_args()

    scores_dict = load_scores(args.score_file)
    labels_dict = load_labels(args.dataset, args.key_file, args.phase)
    metrics = evaluate(scores_dict, labels_dict, auto_negate=args.auto_negate)
    metrics["score_file"] = str(args.score_file)
    metrics["dataset"] = args.dataset
    metrics["phase"] = args.phase

    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")

    if args.summary_file is not None:
        if not args.scheme or not args.split:
            raise ValueError("--summary-file requires --scheme and --split.")
        append_summary(args.summary_file, args.scheme, args.split, args.score_file, metrics)


if __name__ == "__main__":
    main()
