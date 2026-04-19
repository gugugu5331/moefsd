from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


KNOWN_POSITIVE_LABELS = {"spoof", "fake", "ai", "synthetic", "positive", "1"}
KNOWN_NEGATIVE_LABELS = {"bonafide", "bona", "real", "human", "negative", "0"}


def normalize_binary_label(label: str) -> int:
    value = label.strip().lower()
    if value in KNOWN_POSITIVE_LABELS:
        return 1
    if value in KNOWN_NEGATIVE_LABELS:
        return 0
    raise ValueError(f"Unsupported binary label: {label}")


def detect_label(parts: Sequence[str]) -> Optional[str]:
    for token in parts:
        token_lower = token.strip().lower()
        if token_lower in KNOWN_POSITIVE_LABELS:
            return "spoof"
        if token_lower in KNOWN_NEGATIVE_LABELS:
            return "bonafide"
    return None


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def compute_det_curve(negative_scores: np.ndarray, positive_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if negative_scores.size == 0 or positive_scores.size == 0:
        raise ValueError("Need both negative and positive scores to compute DET curve.")

    n_scores = negative_scores.size + positive_scores.size
    all_scores = np.concatenate((positive_scores, negative_scores))
    labels = np.concatenate((np.ones(positive_scores.size), np.zeros(negative_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    positive_trial_sums = np.cumsum(labels)
    negative_trial_sums = negative_scores.size - (np.arange(1, n_scores + 1) - positive_trial_sums)

    fnr = np.concatenate((np.atleast_1d(0.0), positive_trial_sums / positive_scores.size))
    fpr = np.concatenate((np.atleast_1d(1.0), negative_trial_sums / negative_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 1e-3), all_scores[indices]))
    return fnr, fpr, thresholds


def compute_eer_threshold(negative_scores: np.ndarray, positive_scores: np.ndarray) -> Tuple[float, float]:
    fnr, fpr, thresholds = compute_det_curve(negative_scores, positive_scores)
    min_index = int(np.argmin(np.abs(fnr - fpr)))
    eer = 0.5 * float(fnr[min_index] + fpr[min_index])
    return eer, float(thresholds[min_index])


def classification_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    if scores.size != labels.size:
        raise ValueError("scores and labels must have the same size.")
    pred_positive = scores >= threshold
    true_positive = labels.astype(np.int64) == 1

    tp = int(np.sum(pred_positive & true_positive))
    fp = int(np.sum(pred_positive & (~true_positive)))
    fn = int(np.sum((~pred_positive) & true_positive))
    tn = int(np.sum((~pred_positive) & (~true_positive)))

    precision = tp / max(tp + fp, 1.0)
    missing_rate = fn / max(tp + fn, 1.0)
    spoof_accuracy = tp / max(tp + fn, 1.0)
    bonafide_accuracy = tn / max(tn + fp, 1.0)
    overall_accuracy = (tp + tn) / max(scores.size, 1)
    return {
        "precision": precision,
        "missing_rate": missing_rate,
        "spoof_accuracy": spoof_accuracy,
        "bonafide_accuracy": bonafide_accuracy,
        "overall_accuracy": overall_accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def select_threshold_by_precision_missing(
    scores: np.ndarray,
    labels: np.ndarray,
    target_precision: float = 0.995,
    target_missing_rate: float = 0.01,
) -> Dict[str, float]:
    if scores.size != labels.size:
        raise ValueError("scores and labels must have the same size.")
    if scores.size == 0:
        raise ValueError("Need at least one score to fit threshold.")

    valid_mask = np.isfinite(scores)
    valid_scores = scores[valid_mask]
    valid_labels = labels[valid_mask].astype(np.int64)
    if valid_scores.size == 0:
        raise ValueError("No finite scores available for threshold fitting.")
    if np.unique(valid_labels).size < 2:
        raise ValueError("Need both classes to fit threshold.")

    unique_thresholds = np.unique(valid_scores)
    threshold_candidates = np.concatenate(
        (
            np.atleast_1d(unique_thresholds[0] - 1e-6),
            unique_thresholds,
            np.atleast_1d(unique_thresholds[-1] + 1e-6),
        )
    )

    best_summary: Optional[Dict[str, float]] = None
    best_key: Optional[Tuple[float, ...]] = None
    for threshold in threshold_candidates:
        metrics = classification_metrics(valid_scores, valid_labels, float(threshold))
        selection_key = (
            float(metrics["precision"] >= target_precision),
            float(metrics["precision"]),
            float(metrics["missing_rate"] <= target_missing_rate),
            float(-metrics["missing_rate"]),
            float(metrics["overall_accuracy"]),
            float(metrics["spoof_accuracy"]),
        )
        if best_key is None or selection_key > best_key:
            best_key = selection_key
            best_summary = {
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

    if best_summary is None:
        raise RuntimeError("Failed to select threshold by precision / missing rate.")
    return best_summary


@dataclass
class DetectorCalibration:
    name: str
    mean: float
    std: float
    scale: float
    bias: float
    reliability: float
    separation: float
    brier: float
    eer: float
    num_samples: int
    positive_label: str = "spoof"

    def transform(self, scores: np.ndarray) -> np.ndarray:
        normalized = (scores - self.mean) / max(self.std, 1e-6)
        return normalized * self.scale + self.bias


@dataclass
class ScoreTable:
    utt_ids: List[str]
    labels: Optional[np.ndarray]
    score_map: Dict[str, np.ndarray]


def load_score_file(score_file: str | Path) -> Tuple[Dict[str, float], Dict[str, str]]:
    score_path = Path(score_file)
    scores: Dict[str, float] = {}
    labels: Dict[str, str] = {}
    with score_path.open("r", encoding="utf-8") as handle:
        first_line = handle.readline()
        if not first_line:
            return scores, labels
        handle.seek(0)

        header_tokens = {token.strip().lower() for token in first_line.strip().split("\t")}
        has_tsv_header = {"utt_id", "score"}.issubset(header_tokens)
        if has_tsv_header:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                utt_id = str(row.get("utt_id", "")).strip()
                score_text = str(row.get("score", "")).strip()
                if not utt_id or not score_text:
                    continue
                try:
                    score = float(score_text)
                except ValueError:
                    continue
                label_name = detect_label(
                    [
                        str(row.get("label", "")).strip(),
                        str(row.get("fake_type", "")).strip(),
                        str(row.get("attack_type", "")).strip(),
                    ]
                )
                scores[utt_id] = score
                if label_name is not None:
                    labels[utt_id] = label_name
            return scores, labels

        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            utt_id = parts[0]
            try:
                score = float(parts[-1])
            except ValueError:
                continue
            label_name = detect_label(parts[1:-1])
            scores[utt_id] = score
            if label_name is not None:
                labels[utt_id] = label_name
    return scores, labels


def build_score_table(detector_score_files: Mapping[str, str | Path]) -> ScoreTable:
    detector_scores: Dict[str, Dict[str, float]] = {}
    label_map: Dict[str, str] = {}
    utt_ids: set[str] = set()

    for name, score_file in detector_score_files.items():
        scores, labels = load_score_file(score_file)
        detector_scores[name] = scores
        utt_ids.update(scores.keys())
        for utt_id, label_name in labels.items():
            previous = label_map.get(utt_id)
            if previous is not None and previous != label_name:
                raise ValueError(f"Conflicting labels for utterance {utt_id}: {previous} vs {label_name}")
            label_map[utt_id] = label_name

    sorted_utt_ids = sorted(utt_ids)
    score_map: Dict[str, np.ndarray] = {}
    for name, scores in detector_scores.items():
        values = np.full(len(sorted_utt_ids), np.nan, dtype=np.float64)
        for index, utt_id in enumerate(sorted_utt_ids):
            if utt_id in scores:
                values[index] = scores[utt_id]
        score_map[name] = values

    labels_array: Optional[np.ndarray] = None
    if label_map:
        labels_array = np.full(len(sorted_utt_ids), -1, dtype=np.int64)
        for index, utt_id in enumerate(sorted_utt_ids):
            if utt_id in label_map:
                labels_array[index] = normalize_binary_label(label_map[utt_id])
        if np.any(labels_array < 0):
            labels_array = None

    return ScoreTable(utt_ids=sorted_utt_ids, labels=labels_array, score_map=score_map)


class IncrementalScoreFusion:
    def __init__(
        self,
        detectors: Optional[Dict[str, DetectorCalibration]] = None,
        threshold: float = 0.0,
        threshold_mode: str = "eer",
        positive_label: str = "spoof",
        threshold_target_precision: Optional[float] = None,
        threshold_target_missing_rate: Optional[float] = None,
    ) -> None:
        self.detectors: Dict[str, DetectorCalibration] = detectors or {}
        self.threshold = float(threshold)
        self.threshold_mode = threshold_mode
        self.positive_label = positive_label
        self.threshold_target_precision = threshold_target_precision
        self.threshold_target_missing_rate = threshold_target_missing_rate

    @staticmethod
    def _fit_logistic_calibrator(
        scores: np.ndarray,
        labels: np.ndarray,
        max_steps: int = 400,
        lr: float = 0.05,
        l2: float = 1e-3,
    ) -> Tuple[float, float, float, float]:
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        if std < 1e-6:
            std = 1.0

        normalized = (scores - mean) / std
        positive_mean = float(np.mean(normalized[labels == 1]))
        negative_mean = float(np.mean(normalized[labels == 0]))
        init_scale = -1.0 if positive_mean < negative_mean else 1.0
        prior = float(np.mean(labels))
        prior = min(max(prior, 1e-4), 1.0 - 1e-4)
        init_bias = math.log(prior / (1.0 - prior))

        x = torch.tensor(normalized, dtype=torch.float32)
        y = torch.tensor(labels.astype(np.float32), dtype=torch.float32)
        scale = torch.nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        bias = torch.nn.Parameter(torch.tensor(init_bias, dtype=torch.float32))
        optimizer = torch.optim.Adam([scale, bias], lr=lr)

        best_loss = float("inf")
        best_scale = init_scale
        best_bias = init_bias
        patience = 40
        stale_steps = 0

        for _ in range(max_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = x * scale + bias
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss = loss + l2 * (scale.square() + bias.square())
            loss.backward()
            optimizer.step()

            current = float(loss.detach().cpu())
            if current + 1e-7 < best_loss:
                best_loss = current
                best_scale = float(scale.detach().cpu())
                best_bias = float(bias.detach().cpu())
                stale_steps = 0
            else:
                stale_steps += 1
                if stale_steps >= patience:
                    break

        return mean, std, best_scale, best_bias

    @staticmethod
    def _compute_reliability(scores: np.ndarray, labels: np.ndarray, logits: np.ndarray) -> Tuple[float, float, float, float]:
        probs = sigmoid(logits)
        brier = float(np.mean((probs - labels) ** 2))
        positive_scores = logits[labels == 1]
        negative_scores = logits[labels == 0]
        eer, _ = compute_eer_threshold(negative_scores=negative_scores, positive_scores=positive_scores)

        positive_mean = float(np.mean(scores[labels == 1]))
        negative_mean = float(np.mean(scores[labels == 0]))
        pooled_std = float(np.std(scores))
        if pooled_std < 1e-6:
            pooled_std = 1.0
        separation = abs(positive_mean - negative_mean) / pooled_std

        brier_quality = max(0.0, 1.0 - (brier / 0.25))
        eer_quality = max(0.0, 1.0 - 2.0 * eer)
        reliability = max(0.05, min(8.0, 0.5 * separation + 2.0 * brier_quality + eer_quality))
        return reliability, separation, brier, eer

    def add_detector(
        self,
        name: str,
        scores: np.ndarray,
        labels: np.ndarray,
        max_steps: int = 400,
        lr: float = 0.05,
        l2: float = 1e-3,
        overwrite: bool = False,
    ) -> DetectorCalibration:
        if name in self.detectors and not overwrite:
            raise ValueError(f"Detector {name} already exists. Use overwrite=True to refit it.")

        valid_mask = np.isfinite(scores)
        if labels.shape[0] != scores.shape[0]:
            raise ValueError("scores and labels must have the same length.")
        valid_mask &= labels >= 0
        fit_scores = scores[valid_mask].astype(np.float64)
        fit_labels = labels[valid_mask].astype(np.int64)

        if fit_scores.size == 0:
            raise ValueError(f"Detector {name} has no valid labeled scores for calibration.")
        if np.unique(fit_labels).size < 2:
            raise ValueError(f"Detector {name} needs both classes to fit calibration.")

        mean, std, scale, bias = self._fit_logistic_calibrator(
            fit_scores,
            fit_labels,
            max_steps=max_steps,
            lr=lr,
            l2=l2,
        )
        logits = ((fit_scores - mean) / std) * scale + bias
        reliability, separation, brier, eer = self._compute_reliability(
            fit_scores,
            fit_labels,
            logits,
        )
        calibration = DetectorCalibration(
            name=name,
            mean=mean,
            std=std,
            scale=scale,
            bias=bias,
            reliability=reliability,
            separation=separation,
            brier=brier,
            eer=eer,
            num_samples=int(fit_scores.size),
            positive_label=self.positive_label,
        )
        self.detectors[name] = calibration
        return calibration

    def available_detectors(self) -> List[str]:
        return sorted(self.detectors.keys())

    def fuse_score_map(self, score_map: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        if not self.detectors:
            raise ValueError("No detector calibrations are available.")

        any_values = next(iter(score_map.values()), None)
        if any_values is None:
            raise ValueError("score_map is empty.")
        num_samples = len(any_values)

        numerator = np.zeros(num_samples, dtype=np.float64)
        denominator = np.zeros(num_samples, dtype=np.float64)
        detector_logits: Dict[str, np.ndarray] = {}

        for name, calibration in self.detectors.items():
            if name not in score_map:
                continue
            values = np.asarray(score_map[name], dtype=np.float64)
            if values.shape[0] != num_samples:
                raise ValueError(f"Detector {name} has inconsistent sample count.")
            mask = np.isfinite(values)
            logits = np.full(num_samples, np.nan, dtype=np.float64)
            if np.any(mask):
                transformed = calibration.transform(values[mask])
                logits[mask] = transformed
                numerator[mask] += calibration.reliability * transformed
                denominator[mask] += calibration.reliability
            detector_logits[name] = logits

        fused_logits = np.full(num_samples, np.nan, dtype=np.float64)
        valid_mask = denominator > 0.0
        fused_logits[valid_mask] = numerator[valid_mask] / denominator[valid_mask]
        return fused_logits, denominator, detector_logits

    def fit_threshold(
        self,
        fused_logits: np.ndarray,
        labels: np.ndarray,
        mode: str = "eer",
        target_precision: Optional[float] = None,
        target_missing_rate: Optional[float] = None,
    ) -> float:
        valid_mask = np.isfinite(fused_logits)
        valid_mask &= labels >= 0
        scores = fused_logits[valid_mask]
        valid_labels = labels[valid_mask]
        if scores.size == 0:
            raise ValueError("No valid fused scores for threshold fitting.")
        if np.unique(valid_labels).size < 2:
            raise ValueError("Need both classes to fit threshold.")

        if mode == "eer":
            positive_scores = scores[valid_labels == 1]
            negative_scores = scores[valid_labels == 0]
            _, threshold = compute_eer_threshold(negative_scores=negative_scores, positive_scores=positive_scores)
            self.threshold_target_precision = None
            self.threshold_target_missing_rate = None
        elif mode == "precision_missing":
            target_precision = 0.995 if target_precision is None else float(target_precision)
            target_missing_rate = 0.01 if target_missing_rate is None else float(target_missing_rate)
            threshold_summary = select_threshold_by_precision_missing(
                scores=scores,
                labels=valid_labels,
                target_precision=target_precision,
                target_missing_rate=target_missing_rate,
            )
            threshold = float(threshold_summary["threshold"])
            self.threshold_target_precision = target_precision
            self.threshold_target_missing_rate = target_missing_rate
        else:
            raise ValueError(f"Unsupported threshold mode: {mode}")

        self.threshold = threshold
        self.threshold_mode = mode
        return threshold

    def evaluate(self, score_table: ScoreTable, threshold: Optional[float] = None) -> Dict[str, object]:
        fused_logits, support, detector_logits = self.fuse_score_map(score_table.score_map)
        fused_probs = sigmoid(fused_logits)

        result: Dict[str, object] = {
            "num_trials": len(score_table.utt_ids),
            "num_scored": int(np.sum(np.isfinite(fused_logits))),
            "num_missing": int(np.sum(~np.isfinite(fused_logits))),
            "threshold": float(self.threshold if threshold is None else threshold),
            "threshold_mode": self.threshold_mode,
            "detectors": self.available_detectors(),
            "detector_reliability": {name: self.detectors[name].reliability for name in self.available_detectors()},
            "detector_support_weight": {
                name: self.detectors[name].reliability for name in self.available_detectors()
            },
        }

        if score_table.labels is not None:
            valid_mask = np.isfinite(fused_logits)
            valid_mask &= score_table.labels >= 0
            labels = score_table.labels[valid_mask]
            scores = fused_logits[valid_mask]
            positive_scores = scores[labels == 1]
            negative_scores = scores[labels == 0]
            eer, eer_threshold = compute_eer_threshold(negative_scores=negative_scores, positive_scores=positive_scores)
            active_threshold = float(self.threshold if threshold is None else threshold)
            cls_metrics = classification_metrics(scores, labels, active_threshold)
            result.update(
                {
                    "eer": eer * 100.0,
                    "eer_threshold": eer_threshold,
                    "precision": cls_metrics["precision"] * 100.0,
                    "missing_rate": cls_metrics["missing_rate"] * 100.0,
                    "spoof_accuracy": cls_metrics["spoof_accuracy"] * 100.0,
                    "bonafide_accuracy": cls_metrics["bonafide_accuracy"] * 100.0,
                    "overall_accuracy": cls_metrics["overall_accuracy"] * 100.0,
                    "tp": cls_metrics["tp"],
                    "fp": cls_metrics["fp"],
                    "fn": cls_metrics["fn"],
                    "tn": cls_metrics["tn"],
                    "num_positive": int(np.sum(labels == 1)),
                    "num_negative": int(np.sum(labels == 0)),
                }
            )

        result["fused_logits"] = fused_logits
        result["fused_probs"] = fused_probs
        result["support"] = support
        result["detector_logits"] = detector_logits
        return result

    def fit_from_score_table(
        self,
        score_table: ScoreTable,
        detector_names: Optional[Iterable[str]] = None,
        max_steps: int = 400,
        lr: float = 0.05,
        l2: float = 1e-3,
        overwrite: bool = False,
        threshold_mode: str = "eer",
        threshold_target_precision: Optional[float] = None,
        threshold_target_missing_rate: Optional[float] = None,
    ) -> Dict[str, DetectorCalibration]:
        if score_table.labels is None:
            raise ValueError("Score table does not contain labels.")
        detectors = list(detector_names) if detector_names is not None else sorted(score_table.score_map.keys())
        added: Dict[str, DetectorCalibration] = {}
        for name in detectors:
            if name not in score_table.score_map:
                raise ValueError(f"Detector {name} not found in score table.")
            calibration = self.add_detector(
                name=name,
                scores=score_table.score_map[name],
                labels=score_table.labels,
                max_steps=max_steps,
                lr=lr,
                l2=l2,
                overwrite=overwrite,
            )
            added[name] = calibration

        fused_logits, _, _ = self.fuse_score_map(score_table.score_map)
        self.fit_threshold(
            fused_logits,
            score_table.labels,
            mode=threshold_mode,
            target_precision=threshold_target_precision,
            target_missing_rate=threshold_target_missing_rate,
        )
        return added

    def to_dict(self) -> Dict[str, object]:
        return {
            "threshold": self.threshold,
            "threshold_mode": self.threshold_mode,
            "positive_label": self.positive_label,
            "threshold_target_precision": self.threshold_target_precision,
            "threshold_target_missing_rate": self.threshold_target_missing_rate,
            "detectors": {name: asdict(calibration) for name, calibration in sorted(self.detectors.items())},
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "IncrementalScoreFusion":
        detectors = {
            name: DetectorCalibration(**detector_payload)
            for name, detector_payload in dict(payload.get("detectors", {})).items()
        }
        return cls(
            detectors=detectors,
            threshold=float(payload.get("threshold", 0.0)),
            threshold_mode=str(payload.get("threshold_mode", "eer")),
            positive_label=str(payload.get("positive_label", "spoof")),
            threshold_target_precision=(
                None
                if payload.get("threshold_target_precision", None) is None
                else float(payload.get("threshold_target_precision"))
            ),
            threshold_target_missing_rate=(
                None
                if payload.get("threshold_target_missing_rate", None) is None
                else float(payload.get("threshold_target_missing_rate"))
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "IncrementalScoreFusion":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
