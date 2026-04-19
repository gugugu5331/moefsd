#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCORE_FUSION_PATH = ROOT / "fresh_moe_asv" / "score_fusion.py"
SCORE_FUSION_SPEC = importlib.util.spec_from_file_location("fresh_moe_asv_score_fusion", SCORE_FUSION_PATH)
if SCORE_FUSION_SPEC is None or SCORE_FUSION_SPEC.loader is None:
    raise RuntimeError(f"Failed to load score fusion module from {SCORE_FUSION_PATH}")
score_fusion_module = importlib.util.module_from_spec(SCORE_FUSION_SPEC)
sys.modules[SCORE_FUSION_SPEC.name] = score_fusion_module
SCORE_FUSION_SPEC.loader.exec_module(score_fusion_module)

IncrementalScoreFusion = score_fusion_module.IncrementalScoreFusion
build_score_table = score_fusion_module.build_score_table


def parse_detector_specs(specs: List[str]) -> Dict[str, Path]:
    parsed: Dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Detector spec must be NAME=PATH, got: {spec}")
        name, path = spec.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty detector name in spec: {spec}")
        parsed[name] = Path(path).expanduser().resolve()
    return parsed


def write_fused_scores(path: Path, utt_ids: List[str], labels: np.ndarray | None, fused_logits: np.ndarray, fused_probs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, utt_id in enumerate(utt_ids):
            label_name = "-"
            if labels is not None and labels[index] >= 0:
                label_name = "spoof" if int(labels[index]) == 1 else "bonafide"
            logit_value = fused_logits[index]
            prob_value = fused_probs[index]
            if np.isfinite(logit_value):
                handle.write(f"{utt_id}\t{label_name}\t{logit_value:.10f}\t{prob_value:.10f}\n")
            else:
                handle.write(f"{utt_id}\t{label_name}\tNaN\tNaN\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incremental score fusion with per-detector calibration. Add new detectors without refitting old ones."
    )
    parser.add_argument("--model-in", type=Path, default=None)
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--fit-detector", action="append", default=[], help="NAME=PATH score file used to fit or append a detector.")
    parser.add_argument("--eval-detector", action="append", default=[], help="NAME=PATH score file used for evaluation.")
    parser.add_argument(
        "--threshold-detector",
        action="append",
        default=[],
        help="NAME=PATH score file used to refit the global threshold after detectors are added. "
        "When omitted during incremental append, the old threshold is kept.",
    )
    parser.add_argument("--overwrite-existing", action="store_true", default=False)
    parser.add_argument("--threshold-mode", type=str, default="eer", choices=["eer", "precision_missing"])
    parser.add_argument("--target-precision", type=float, default=0.995)
    parser.add_argument("--target-missing-rate", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-score-file", type=Path, default=None)
    args = parser.parse_args()

    if args.model_in is not None:
        fusion = IncrementalScoreFusion.load(args.model_in)
    else:
        fusion = IncrementalScoreFusion()

    fit_specs = parse_detector_specs(args.fit_detector)
    eval_specs = parse_detector_specs(args.eval_detector)
    threshold_specs = parse_detector_specs(args.threshold_detector)

    fit_summary: Dict[str, object] = {}
    if fit_specs:
        fit_table = build_score_table(fit_specs)
        existing_before = {name: fusion.to_dict()["detectors"][name] for name in fusion.available_detectors()}
        added = {}
        for name in fit_specs.keys():
            added[name] = fusion.add_detector(
                name=name,
                scores=fit_table.score_map[name],
                labels=fit_table.labels if fit_table.labels is not None else np.full(len(fit_table.utt_ids), -1, dtype=np.int64),
                max_steps=args.max_steps,
                lr=args.lr,
                l2=args.l2,
                overwrite=args.overwrite_existing,
            )

        threshold_refit = False
        threshold_source = "kept_existing"
        if threshold_specs:
            threshold_table = build_score_table(threshold_specs)
            if threshold_table.labels is None:
                raise ValueError("Threshold calibration score files must contain labels.")
            fused_logits, _, _ = fusion.fuse_score_map(threshold_table.score_map)
            fusion.fit_threshold(
                fused_logits,
                threshold_table.labels,
                mode=args.threshold_mode,
                target_precision=args.target_precision,
                target_missing_rate=args.target_missing_rate,
            )
            threshold_refit = True
            threshold_source = "threshold_detector"
        elif not existing_before:
            if fit_table.labels is None:
                raise ValueError("Initial detector fit requires labels to estimate the global threshold.")
            fused_logits, _, _ = fusion.fuse_score_map(fit_table.score_map)
            fusion.fit_threshold(
                fused_logits,
                fit_table.labels,
                mode=args.threshold_mode,
                target_precision=args.target_precision,
                target_missing_rate=args.target_missing_rate,
            )
            threshold_refit = True
            threshold_source = "fit_detector"

        existing_after = {name: fusion.to_dict()["detectors"][name] for name in existing_before}
        frozen_unchanged = all(existing_before[name] == existing_after[name] for name in existing_before)
        fit_summary = {
            "added_or_updated_detectors": {name: added[name].__dict__ for name in added},
            "num_total_detectors": len(fusion.detectors),
            "threshold": fusion.threshold,
            "threshold_mode": fusion.threshold_mode,
            "threshold_target_precision": fusion.threshold_target_precision,
            "threshold_target_missing_rate": fusion.threshold_target_missing_rate,
            "threshold_refit": threshold_refit,
            "threshold_source": threshold_source,
            "existing_detectors_unchanged": frozen_unchanged,
            "existing_detector_names": sorted(existing_before.keys()),
        }

    evaluation_summary: Dict[str, object] = {}
    if eval_specs:
        eval_table = build_score_table(eval_specs)
        evaluation = fusion.evaluate(eval_table)
        evaluation_summary = {
            key: value
            for key, value in evaluation.items()
            if key not in {"fused_logits", "fused_probs", "support", "detector_logits"}
        }
        if args.output_score_file is not None:
            write_fused_scores(
                args.output_score_file,
                eval_table.utt_ids,
                eval_table.labels,
                evaluation["fused_logits"],
                evaluation["fused_probs"],
            )

    if args.model_out is not None:
        fusion.save(args.model_out)

    payload = {
        "model": fusion.to_dict(),
        "fit_summary": fit_summary,
        "evaluation": evaluation_summary,
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
