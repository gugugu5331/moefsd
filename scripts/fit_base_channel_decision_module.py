#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fresh_moe_asv.score_fusion import IncrementalScoreFusion, build_score_table


DETECTOR_RUNS = {
    "c1": "base_c1_xlsr_aasist_gam_hardreplay",
    "c2": "base_c2_logspec_resnet18_hardreplay",
    "c3": "base_c3_dct_bigru_hardreplay",
    "c4": "base_c4_rawnet_sinc_hardreplay",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the frozen-detector decision module from base-channel score files."
    )
    parser.add_argument(
        "--base-runs-root",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/runs_cfad/20260417_stage1_base_channels_ocsoftmax_eer"),
    )
    parser.add_argument("--detectors", type=str, default="c1,c2,c3,c4")
    parser.add_argument("--fit-split", type=str, default="cfad_noise_dev.tsv")
    parser.add_argument("--eval-split", type=str, default="cfad_noise_test.tsv")
    parser.add_argument("--model-in", type=Path, default=None)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/logs/base_channel_decision_module/fusion_model.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/logs/base_channel_decision_module/eval.json"),
    )
    parser.add_argument(
        "--output-score-file",
        type=Path,
        default=Path("/root/shared-nvme/Uncertainty/logs/base_channel_decision_module/fused_scores.tsv"),
    )
    parser.add_argument("--overwrite-existing", action="store_true", default=False)
    parser.add_argument("--threshold-mode", type=str, default="precision_missing", choices=["eer", "precision_missing"])
    parser.add_argument("--target-precision", type=float, default=0.995)
    parser.add_argument("--target-missing-rate", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-3)
    return parser.parse_args()


def parse_detector_names(spec: str) -> List[str]:
    names = [token.strip().lower() for token in spec.split(",") if token.strip()]
    if not names:
        raise ValueError("detectors cannot be empty")
    invalid = [name for name in names if name not in DETECTOR_RUNS]
    if invalid:
        raise ValueError(f"Unsupported detectors: {invalid}")
    return names


def build_detector_specs(base_runs_root: Path, detector_names: List[str], split_name: str) -> Dict[str, str]:
    specs: Dict[str, str] = {}
    for name in detector_names:
        score_path = base_runs_root / DETECTOR_RUNS[name] / "scores" / split_name
        if not score_path.exists():
            raise FileNotFoundError(f"Missing score file for {name}: {score_path}")
        specs[name] = str(score_path.resolve())
    return specs


def write_fused_scores(path: Path, score_table, fused_logits, fused_probs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("utt_id\tlabel\tfused_logit\tfused_prob\n")
        for index, utt_id in enumerate(score_table.utt_ids):
            label_name = "-"
            if score_table.labels is not None and score_table.labels[index] >= 0:
                label_name = "spoof" if int(score_table.labels[index]) == 1 else "bonafide"
            logit_value = fused_logits[index]
            prob_value = fused_probs[index]
            if logit_value == logit_value:
                handle.write(f"{utt_id}\t{label_name}\t{float(logit_value):.10f}\t{float(prob_value):.10f}\n")
            else:
                handle.write(f"{utt_id}\t{label_name}\tNaN\tNaN\n")


def main() -> None:
    args = parse_args()
    detector_names = parse_detector_names(args.detectors)

    if args.model_in is not None:
        fusion = IncrementalScoreFusion.load(args.model_in)
    else:
        fusion = IncrementalScoreFusion()

    fit_specs = build_detector_specs(args.base_runs_root, detector_names, args.fit_split)
    eval_specs = build_detector_specs(args.base_runs_root, detector_names, args.eval_split)

    fit_table = build_score_table(fit_specs)
    eval_table = build_score_table(eval_specs)

    existing_before = fusion.to_dict()["detectors"]
    added = fusion.fit_from_score_table(
        score_table=fit_table,
        detector_names=detector_names,
        max_steps=args.max_steps,
        lr=args.lr,
        l2=args.l2,
        overwrite=args.overwrite_existing,
        threshold_mode=args.threshold_mode,
        threshold_target_precision=args.target_precision,
        threshold_target_missing_rate=args.target_missing_rate,
    )
    existing_after = fusion.to_dict()["detectors"]
    frozen_unchanged = all(existing_before[name] == existing_after[name] for name in existing_before)

    evaluation = fusion.evaluate(eval_table)
    fusion.save(args.model_out)
    write_fused_scores(
        args.output_score_file,
        eval_table,
        evaluation["fused_logits"],
        evaluation["fused_probs"],
    )

    payload = {
        "stage_strategy": {
            "stage1_base_experts": {
                "recommended_loss": "OCSoftmax",
                "recommended_selection_mode": "eer",
                "note": "Train C1~C4 independently, then freeze them."
            },
            "stage2_detector_calibration": {
                "implemented_loss": "BCEWithLogitsLoss",
                "implementation": "per-detector logistic calibration",
                "max_steps": args.max_steps,
                "lr": args.lr,
                "l2": args.l2,
            },
            "stage3_decision_module": {
                "implementation": "reliability-weighted fusion + threshold fitting",
                "threshold_mode": args.threshold_mode,
                "target_precision": args.target_precision,
                "target_missing_rate": args.target_missing_rate,
                "incremental_capability": "New detectors can be added without refitting old detector calibrations."
            },
        },
        "base_runs_root": str(args.base_runs_root.resolve()),
        "fit_split": args.fit_split,
        "eval_split": args.eval_split,
        "detectors": detector_names,
        "fit_score_files": fit_specs,
        "eval_score_files": eval_specs,
        "model_out": str(args.model_out.resolve()),
        "output_score_file": str(args.output_score_file.resolve()),
        "fit_summary": {
            "num_total_detectors": len(fusion.detectors),
            "existing_detectors_unchanged": frozen_unchanged,
            "added_or_updated_detectors": {name: added[name].__dict__ for name in added},
            "threshold": fusion.threshold,
            "threshold_mode": fusion.threshold_mode,
            "threshold_target_precision": fusion.threshold_target_precision,
            "threshold_target_missing_rate": fusion.threshold_target_missing_rate,
        },
        "evaluation": {
            key: value
            for key, value in evaluation.items()
            if key not in {"fused_logits", "fused_probs", "support", "detector_logits"}
        },
        "model": fusion.to_dict(),
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
