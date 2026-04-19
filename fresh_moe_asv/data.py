from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

from .audio import crop_or_pad_waveform, normalize_waveform

_DISCOVER_AUDIO_CACHE: Dict[str, List[Path]] = {}
_AUDIO_STEM_CACHE: Dict[str, Dict[str, Path]] = {}

_ECHAFAKE_TABULAR_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv", ".parquet"}
_ECHAFAKE_SPLIT_ALIASES: Dict[str, Sequence[str]] = {
    "train": ("train", "training"),
    "dev": ("dev", "valid", "validation"),
    "validation": ("validation", "valid", "dev"),
    "test": ("test", "eval", "evaluation"),
    "eval": ("eval", "evaluation", "test"),
    "closed_set_eval": ("closed_set_eval", "closed_eval", "closed-set-eval"),
    "open_set_eval": ("open_set_eval", "open_eval", "open-set-eval"),
}
_POSITIVE_LABEL_HINTS = (
    "spoof",
    "fake",
    "synthetic",
    "tts",
    "vc",
    "deepfake",
    "converted",
    "synth",
    "ai",
)
_NEGATIVE_LABEL_HINTS = (
    "bonafide",
    "bona_fide",
    "bona fide",
    "real",
    "human",
    "genuine",
)


def _load_waveform(
    path: Path,
    sample_rate: int = 16000,
    allow_failure: bool = False,
) -> Optional[torch.Tensor]:
    waveform: Optional[torch.Tensor] = None
    sr: Optional[int] = None
    last_error: Optional[Exception] = None
    try:
        waveform, sr = torchaudio.load(str(path))
        waveform = waveform.float()
    except Exception as exc:
        last_error = exc
        try:
            waveform_np, sr = sf.read(str(path), always_2d=True)
            waveform = torch.from_numpy(waveform_np.T).float()
        except Exception as fallback_exc:
            if allow_failure:
                return None
            raise RuntimeError(f"Failed to load audio from {path}") from fallback_exc

    if waveform is None or sr is None:
        if allow_failure:
            return None
        raise RuntimeError(f"Failed to load audio from {path}") from last_error

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.numel() == 0 or waveform.size(-1) == 0:
        if allow_failure:
            return None
        raise RuntimeError(f"Loaded empty audio from {path}")
    waveform = waveform.mean(dim=0)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform.float()


def _discover_audio_files(root: str | Path | None) -> List[Path]:
    if root is None:
        return []
    root_path = Path(root)
    if not root_path.exists():
        return []
    cache_key = str(root_path.resolve())
    cached = _DISCOVER_AUDIO_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    audio_files: List[Path] = []
    for pattern in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
        audio_files.extend(root_path.rglob(pattern))
    discovered = sorted(path for path in audio_files if path.is_file())
    _DISCOVER_AUDIO_CACHE[cache_key] = discovered
    return list(discovered)


def _build_audio_stem_index(root: str | Path | None) -> Dict[str, Path]:
    if root is None:
        return {}
    root_path = Path(root)
    if not root_path.exists():
        return {}
    cache_key = str(root_path.resolve())
    cached = _AUDIO_STEM_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    stem_index: Dict[str, Path] = {}
    for audio_path in _discover_audio_files(root_path):
        stem_index.setdefault(audio_path.stem, audio_path)
    _AUDIO_STEM_CACHE[cache_key] = stem_index
    return dict(stem_index)


def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_token(value: object) -> str:
    text = _normalize_text(value).lower()
    return text.replace("-", "_").replace(" ", "_")


def _echofake_split_aliases(split: str) -> set[str]:
    aliases = {_normalize_token(split)}
    aliases.update(_normalize_token(alias) for alias in _ECHAFAKE_SPLIT_ALIASES.get(split, ()))
    return aliases


def _echofake_metadata_path_matches_split(path: Path, split: str) -> bool:
    requested_aliases = _echofake_split_aliases(split)
    known_aliases = {
        _normalize_token(alias)
        for alias_group in _ECHAFAKE_SPLIT_ALIASES.values()
        for alias in alias_group
    }
    name_tokens = {_normalize_token(path.stem), _normalize_token(path.parent.name)}
    matched_requested = any(
        alias in token
        for alias in requested_aliases
        for token in name_tokens
        if token
    )
    matched_other = any(
        alias in token
        for alias in (known_aliases - requested_aliases)
        for token in name_tokens
        if token
    )
    if matched_requested:
        return True
    if matched_other:
        return False
    return True


def _parse_optional_structured_field(value: object) -> object:
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"null", "none", "nan"}:
            return {}
        if text[0] in "{[":
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
        return text
    return value if value is not None else {}


def _load_tabular_records(table_path: Path) -> List[Dict[str, object]]:
    suffix = table_path.suffix.lower()
    if suffix == ".jsonl":
        records: List[Dict[str, object]] = []
        with table_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                payload = line.strip()
                if not payload:
                    continue
                try:
                    record = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON in {table_path} at line {line_number}") from exc
                if not isinstance(record, dict):
                    raise RuntimeError(f"Expected object record in {table_path} at line {line_number}")
                records.append(dict(record))
        return records

    if suffix == ".json":
        payload = json.loads(table_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [dict(record) for record in payload if isinstance(record, dict)]
        if isinstance(payload, dict):
            for key in ("records", "data", "items"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [dict(record) for record in value if isinstance(record, dict)]
        raise RuntimeError(f"Unsupported JSON structure in {table_path}")

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with table_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            return [dict(row) for row in reader]

    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore

            frame = pd.read_parquet(table_path)
            return [
                {str(key): value for key, value in record.items()}
                for record in frame.to_dict(orient="records")
            ]
        except Exception as pandas_exc:
            try:
                import pyarrow.parquet as pq  # type: ignore

                table = pq.read_table(table_path)
                return [
                    {str(key): value for key, value in record.items()}
                    for record in table.to_pylist()
                ]
            except Exception as pyarrow_exc:
                raise RuntimeError(f"Failed to read parquet metadata file {table_path}") from pyarrow_exc

    raise ValueError(f"Unsupported tabular metadata format: {table_path}")


def _list_echofake_metadata_candidates(echofake_root: Path, split: str) -> List[Path]:
    aliases = _echofake_split_aliases(split)

    search_dirs = [
        echofake_root,
        echofake_root / "metadata",
        echofake_root / "manifests",
        echofake_root / "splits",
    ]
    search_dirs.extend(echofake_root / alias for alias in aliases)

    candidates: List[Path] = []
    seen: set[Path] = set()
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if path.suffix.lower() not in _ECHAFAKE_TABULAR_SUFFIXES:
                continue
            if path not in seen:
                seen.add(path)
                candidates.append(path)

    def sort_key(path: Path) -> tuple[int, int, str]:
        name_token = _normalize_token(path.stem)
        score = 0
        if any(alias in name_token for alias in aliases):
            score += 20
        if "metadata" in name_token or "manifest" in name_token:
            score += 10
        if any(alias == _normalize_token(path.parent.name) for alias in aliases):
            score += 8
        return (-score, len(path.as_posix()), path.as_posix())

    return sorted(candidates, key=sort_key)


def _record_matches_split(record: Dict[str, object], split: str) -> bool:
    aliases = _echofake_split_aliases(split)
    for key in ("split", "subset", "partition", "phase"):
        value = _normalize_token(record.get(key))
        if not value:
            continue
        return value in aliases
    return True


def _extract_record_audio_reference(record: Dict[str, object]) -> str:
    for key in ("audio_path", "path", "file", "filepath", "wav", "filename"):
        value = record.get(key)
        if value is not None:
            text = _normalize_text(value)
            if text:
                return text
    audio_value = record.get("audio")
    if isinstance(audio_value, dict):
        for key in ("path", "audio_path", "file", "filepath"):
            text = _normalize_text(audio_value.get(key))
            if text:
                return text
    return ""


def _resolve_record_audio_path(record: Dict[str, object], echofake_root: Path, split: str) -> Optional[Path]:
    audio_ref = _extract_record_audio_reference(record)
    search_roots = [
        echofake_root,
        echofake_root / split,
        echofake_root / "audio",
        echofake_root / "wav",
        echofake_root / "clips",
        echofake_root / "files",
        echofake_root / "data",
        echofake_root / "audio" / split,
        echofake_root / "wav" / split,
    ]

    if audio_ref:
        audio_path = Path(audio_ref)
        if audio_path.is_file():
            return audio_path
        for root in search_roots:
            candidate = root / audio_ref
            if candidate.is_file():
                return candidate
            candidate_by_name = root / Path(audio_ref).name
            if candidate_by_name.is_file():
                return candidate_by_name

    utt_id = _normalize_text(record.get("utt_id"))
    if utt_id:
        stem_index = _build_audio_stem_index(echofake_root)
        matched = stem_index.get(utt_id)
        if matched is not None:
            return matched

    return None


def _extract_synthesis_name(details: object) -> str:
    if not isinstance(details, dict):
        return ""
    for key in (
        "model",
        "model_name",
        "tts_model",
        "vc_model",
        "system",
        "generator",
        "method",
        "type",
        "name",
        "reference",
    ):
        value = _normalize_token(details.get(key))
        if value and value not in {"null", "none", "nan"}:
            return value
    return ""


def _infer_echofake_sample_fields(record: Dict[str, object], audio_path: Path) -> Dict[str, object]:
    label_text = _normalize_token(record.get("label") or record.get("label_name"))
    replay_details = _parse_optional_structured_field(record.get("replay_details"))
    synthesis_details = _parse_optional_structured_field(record.get("synthesis_details"))
    replay_present = bool(replay_details)
    synthesis_present = bool(synthesis_details)

    if any(token in label_text for token in _POSITIVE_LABEL_HINTS):
        label = 1
    elif any(token in label_text for token in _NEGATIVE_LABEL_HINTS):
        label = 0
    elif synthesis_present:
        label = 1
    else:
        label = 0

    synthesis_name = _extract_synthesis_name(synthesis_details)
    if label == 0:
        label_name = "bonafide"
        fake_type = "bonafide"
        attack_type = "replay_bonafide" if replay_present else "bonafide"
    else:
        label_name = "spoof"
        fake_type = synthesis_name or "synthetic"
        attack_type = f"replay_{fake_type}" if replay_present else fake_type

    return {
        "speaker": _normalize_text(record.get("source_speaker_id") or record.get("speaker") or audio_path.parent.name),
        "utt_id": _normalize_text(record.get("utt_id") or audio_path.stem),
        "fake_type": fake_type,
        "attack_type": attack_type,
        "label_name": label_name,
        "label": label,
        "replay_details": replay_details,
        "synthesis_details": synthesis_details,
    }


def _build_echofake_samples_from_records(
    records: Sequence[Dict[str, object]],
    echofake_root: Path,
    split: str,
) -> List[Dict[str, object]]:
    samples: List[Dict[str, object]] = []
    skipped_missing_audio = 0
    for record in records:
        if not _record_matches_split(record, split):
            continue
        audio_path = _resolve_record_audio_path(record, echofake_root=echofake_root, split=split)
        if audio_path is None:
            skipped_missing_audio += 1
            continue
        sample = _infer_echofake_sample_fields(record, audio_path=audio_path)
        sample["audio_path"] = audio_path
        sample["source_dataset"] = f"echofake_{split}"
        sample["source"] = _normalize_text(record.get("source"))
        samples.append(sample)

    if not samples:
        raise FileNotFoundError(
            f"No EchoFake samples with resolvable audio were found under {echofake_root} for split={split} "
            f"(skipped_missing_audio={skipped_missing_audio})"
        )
    return samples


def _build_echofake_samples_from_directory_scan(
    echofake_root: Path,
    split: str,
) -> List[Dict[str, object]]:
    aliases = list(_echofake_split_aliases(split))

    search_roots = [echofake_root / alias for alias in aliases]
    search_roots = [root for root in search_roots if root.exists() and root.is_dir()] or [echofake_root]

    samples: List[Dict[str, object]] = []
    seen_audio: set[Path] = set()
    for root in search_roots:
        for audio_path in _discover_audio_files(root):
            if audio_path in seen_audio:
                continue
            seen_audio.add(audio_path)
            token_parts = [_normalize_token(part) for part in audio_path.parts]
            has_positive_hint = any(any(tag in part for tag in _POSITIVE_LABEL_HINTS) for part in token_parts)
            has_negative_hint = any(any(tag in part for tag in _NEGATIVE_LABEL_HINTS) for part in token_parts)
            replay_present = any("replay" in part for part in token_parts)
            parent_token = _normalize_token(audio_path.parent.name)
            label = 1 if has_positive_hint and not has_negative_hint else 0
            if label == 0:
                label_name = "bonafide"
                fake_type = "bonafide"
                attack_type = "replay_bonafide" if replay_present else "bonafide"
            else:
                label_name = "spoof"
                fake_type = parent_token
                if not fake_type or fake_type in set(aliases) | {"audio", "wav", "clips", "files", "data"}:
                    fake_type = "synthetic"
                attack_type = f"replay_{fake_type}" if replay_present else fake_type
            samples.append(
                {
                    "speaker": audio_path.parent.name,
                    "utt_id": audio_path.stem,
                    "fake_type": fake_type,
                    "attack_type": attack_type,
                    "label_name": label_name,
                    "label": label,
                    "audio_path": audio_path,
                    "source_dataset": f"echofake_{split}",
                }
            )

    if not samples:
        raise FileNotFoundError(f"No EchoFake audio files found under {echofake_root} for split={split}")
    return samples


class WaveformAugmentor:
    def __init__(
        self,
        sample_rate: int = 16000,
        rir_root: str | Path | None = None,
        noise_root: str | Path | None = None,
        rir_files: Optional[Sequence[str | Path]] = None,
        noise_files: Optional[Sequence[str | Path]] = None,
        rir_prob: float = 0.0,
        noise_prob: float = 0.0,
        replay_prob: float = 0.0,
        snr_min_db: float = 5.0,
        snr_max_db: float = 20.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.rir_files = [Path(path) for path in rir_files] if rir_files is not None else _discover_audio_files(rir_root)
        self.noise_files = [Path(path) for path in noise_files] if noise_files is not None else _discover_audio_files(noise_root)
        self.rir_prob = max(float(rir_prob), 0.0)
        self.noise_prob = max(float(noise_prob), 0.0)
        self.replay_prob = max(float(replay_prob), 0.0)
        self.snr_min_db = float(snr_min_db)
        self.snr_max_db = float(snr_max_db)
        self.bad_rir_files: set[str] = set()
        self.bad_noise_files: set[str] = set()

    @property
    def enabled(self) -> bool:
        return (
            (self.rir_prob > 0.0 and len(self.rir_files) > 0)
            or (self.noise_prob > 0.0 and len(self.noise_files) > 0)
            or self.replay_prob > 0.0
        )

    def _rand(self) -> float:
        return torch.rand(1).item()

    def _choice(self, paths: Sequence[Path]) -> Path:
        index = torch.randint(low=0, high=len(paths), size=(1,)).item()
        return paths[index]

    def _load_random_asset(self, paths: Sequence[Path], bad_paths: set[str]) -> Optional[torch.Tensor]:
        if not paths:
            return None
        max_attempts = min(max(len(paths), 1), 16)
        attempts = 0
        while attempts < max_attempts:
            path = self._choice(paths)
            path_key = str(path)
            if path_key in bad_paths:
                attempts += 1
                continue
            waveform = _load_waveform(path, sample_rate=self.sample_rate, allow_failure=True)
            if waveform is not None:
                return waveform
            bad_paths.add(path_key)
            attempts += 1
        return None

    def _apply_rir(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.rir_files:
            return waveform
        rir = self._load_random_asset(self.rir_files, self.bad_rir_files)
        if rir is None or rir.numel() == 0:
            return waveform
        peak_index = int(rir.abs().argmax().item())
        rir = rir[peak_index:]
        rir = rir / rir.abs().sum().clamp_min(1e-6)
        convolved = F.conv1d(
            waveform.view(1, 1, -1),
            rir.flip(0).view(1, 1, -1),
            padding=rir.numel() - 1,
        ).view(-1)
        return convolved[: waveform.numel()]

    def _apply_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.noise_files:
            return waveform
        noise = self._load_random_asset(self.noise_files, self.bad_noise_files)
        if noise is None or noise.numel() == 0:
            return waveform
        noise = crop_or_pad_waveform(noise, waveform.numel(), random_crop=True)
        signal_power = waveform.pow(2).mean().clamp_min(1e-8)
        noise_power = noise.pow(2).mean().clamp_min(1e-8)
        snr_db = self.snr_min_db + (self.snr_max_db - self.snr_min_db) * self._rand()
        scale = torch.sqrt(signal_power / (noise_power * (10.0 ** (snr_db / 10.0))))
        return waveform + scale * noise

    def _apply_replay(self, waveform: torch.Tensor) -> torch.Tensor:
        degraded = waveform
        cutoff_low = 40.0 + 160.0 * self._rand()
        cutoff_high = 2500.0 + 3500.0 * self._rand()
        degraded = torchaudio.functional.highpass_biquad(degraded.unsqueeze(0), self.sample_rate, cutoff_freq=cutoff_low).squeeze(0)
        degraded = torchaudio.functional.lowpass_biquad(degraded.unsqueeze(0), self.sample_rate, cutoff_freq=cutoff_high).squeeze(0)

        mid_sample_rates = [8000, 12000]
        mid_sr = mid_sample_rates[torch.randint(low=0, high=len(mid_sample_rates), size=(1,)).item()]
        degraded = torchaudio.functional.resample(degraded, self.sample_rate, mid_sr)
        degraded = torchaudio.functional.resample(degraded, mid_sr, self.sample_rate)
        degraded = crop_or_pad_waveform(degraded, waveform.numel(), random_crop=False)

        drive = 1.1 + 1.4 * self._rand()
        degraded = torch.tanh(degraded * drive)
        quant_bits = 8 + torch.randint(low=0, high=5, size=(1,)).item()
        levels = float((2**quant_bits) - 1)
        degraded = torch.round(((degraded.clamp(-1.0, 1.0) + 1.0) * 0.5) * levels) / levels
        degraded = degraded * 2.0 - 1.0
        return degraded

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        augmented = waveform
        if self.replay_prob > 0.0 and self._rand() < self.replay_prob:
            augmented = self._apply_replay(augmented)
        if self.rir_prob > 0.0 and self.rir_files and self._rand() < self.rir_prob:
            augmented = self._apply_rir(augmented)
        if self.noise_prob > 0.0 and self.noise_files and self._rand() < self.noise_prob:
            augmented = self._apply_noise(augmented)
        return augmented


def load_asvspoof2019_metadata(
    database_root: str | Path,
    protocols_root: str | Path,
    split: str,
) -> List[Dict[str, object]]:
    if split not in ASVspoof2019Dataset.SPLIT_TO_PROTOCOL:
        raise ValueError(f"Unsupported split: {split}")
    database_root = Path(database_root)
    protocols_root = Path(protocols_root) / "ASVspoof2019_LA_cm_protocols"
    audio_dir = database_root / ASVspoof2019Dataset.SPLIT_TO_DIR[split] / "flac"
    protocol_file = protocols_root / ASVspoof2019Dataset.SPLIT_TO_PROTOCOL[split]

    samples: List[Dict[str, object]] = []
    with open(protocol_file, "r", encoding="utf-8") as handle:
        for line in handle:
            speaker, utt_id, _, fake_type, label = line.strip().split()
            samples.append(
                {
                    "speaker": speaker,
                    "utt_id": utt_id,
                    "fake_type": fake_type,
                    "attack_type": fake_type,
                    "label_name": label,
                    "label": 1 if label == "spoof" else 0,
                    "audio_path": audio_dir / f"{utt_id}.flac",
                    "source_dataset": f"asvspoof2019_{split}",
                }
            )
    return samples


def load_asvspoof2021_metadata(
    asvspoof2021_root: str | Path,
    keys_root: str | Path,
    track: str = "LA",
    phase: str = "eval",
) -> List[Dict[str, object]]:
    if track not in ASVspoof2021EvalDataset.TRACK_TO_DIR:
        raise ValueError(f"Unsupported track: {track}")
    asvspoof2021_root = Path(asvspoof2021_root)
    keys_root = Path(keys_root)
    audio_dir = asvspoof2021_root / ASVspoof2021EvalDataset.TRACK_TO_DIR[track] / "flac"
    key_file = keys_root.joinpath(*ASVspoof2021EvalDataset.TRACK_TO_KEY[track])

    samples: List[Dict[str, object]] = []
    with open(key_file, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 8 or parts[7] != phase:
                continue
            utt_id = parts[1]
            attack_type = parts[4]
            label_name = parts[5]
            samples.append(
                {
                    "speaker": parts[0],
                    "utt_id": utt_id,
                    "fake_type": attack_type if label_name == "spoof" else "bonafide",
                    "attack_type": attack_type if label_name == "spoof" else "bonafide",
                    "label_name": label_name,
                    "label": 1 if label_name == "spoof" else 0,
                    "audio_path": audio_dir / f"{utt_id}.flac",
                    "codec": parts[2],
                    "transmission": parts[3],
                    "trim": parts[6],
                    "phase": parts[7],
                    "source_dataset": f"asvspoof2021_{track.lower()}_{phase}",
                }
            )
    return samples


def load_cfad_metadata(
    cfad_root: str | Path,
    variant: str = "noise",
    split: str = "train",
) -> List[Dict[str, object]]:
    variant_to_dirs = {
        "noise": {
            "train": "train_noise",
            "dev": "dev_noise",
            "test": "test_noise",
        },
        "clean": {
            "train": "train",
            "dev": "dev",
            "test": "test",
        },
    }
    variant_to_labels = {
        "noise": {
            "real_noise": ("bonafide", 0),
            "fake_noise": ("spoof", 1),
        },
        "clean": {
            "real": ("bonafide", 0),
            "fake": ("spoof", 1),
        },
    }
    if variant not in variant_to_dirs:
        raise ValueError(f"Unsupported CFAD variant: {variant}")
    if split not in variant_to_dirs[variant]:
        raise ValueError(f"Unsupported CFAD split: {split}")

    cfad_root = Path(cfad_root)
    base_dir = cfad_root / variant / variant_to_dirs[variant][split]
    label_dirs = variant_to_labels[variant]

    samples: List[Dict[str, object]] = []
    for label_dir_name, (label_name, label) in label_dirs.items():
        label_root = base_dir / label_dir_name
        if not label_root.exists():
            continue
        for method_dir in sorted(path for path in label_root.iterdir() if path.is_dir()):
            attack_type = method_dir.name if label == 1 else "bonafide"
            fake_type = method_dir.name if label == 1 else "bonafide"
            for audio_path in sorted(method_dir.rglob("*.wav")):
                samples.append(
                    {
                        "speaker": method_dir.name,
                        "utt_id": audio_path.stem,
                        "fake_type": fake_type,
                        "attack_type": attack_type,
                        "label_name": label_name,
                        "label": label,
                        "audio_path": audio_path,
                        "source_dataset": f"cfad_{variant}_{split}",
                    }
                )
    if not samples:
        raise FileNotFoundError(f"No CFAD audio files found under {base_dir}")
    return samples


def load_replaydf_metadata(replaydf_root: str | Path) -> List[Dict[str, object]]:
    replaydf_root = Path(replaydf_root)
    wav_root = replaydf_root / "wav"
    if not wav_root.exists():
        raise FileNotFoundError(f"ReplayDF wav directory not found under {replaydf_root}")

    samples: List[Dict[str, object]] = []
    for setup_dir in sorted(path for path in wav_root.iterdir() if path.is_dir()):
        benign_root = setup_dir / "benign"
        spoof_root = setup_dir / "spoof"

        if benign_root.exists():
            for audio_path in sorted(benign_root.rglob("*.wav")):
                rel_parts = audio_path.relative_to(benign_root).parts
                language = rel_parts[0] if len(rel_parts) > 1 else "unknown"
                samples.append(
                    {
                        "speaker": setup_dir.name,
                        "utt_id": f"replaydf_{setup_dir.name}_bonafide_{language}_{audio_path.stem}",
                        "fake_type": "bonafide",
                        "attack_type": "bonafide",
                        "label_name": "bonafide",
                        "label": 0,
                        "audio_path": audio_path,
                        "language": language,
                        "source_dataset": "replaydf_train",
                    }
                )

        if spoof_root.exists():
            for audio_path in sorted(spoof_root.rglob("*.wav")):
                rel_parts = audio_path.relative_to(spoof_root).parts
                model_name = rel_parts[0] if len(rel_parts) > 2 else "unknown_model"
                language = rel_parts[1] if len(rel_parts) > 2 else (rel_parts[0] if rel_parts else "unknown")
                samples.append(
                    {
                        "speaker": setup_dir.name,
                        "utt_id": f"replaydf_{setup_dir.name}_{model_name}_{language}_{audio_path.stem}",
                        "fake_type": model_name,
                        "attack_type": f"replay_{model_name}",
                        "label_name": "spoof",
                        "label": 1,
                        "audio_path": audio_path,
                        "language": language,
                        "source_dataset": "replaydf_train",
                    }
                )

    if not samples:
        raise FileNotFoundError(f"No ReplayDF audio files found under {wav_root}")
    return samples


def load_echofake_metadata(
    echofake_root: str | Path,
    split: str = "train",
) -> List[Dict[str, object]]:
    echofake_root = Path(echofake_root)
    if not echofake_root.exists():
        raise FileNotFoundError(f"EchoFake root not found: {echofake_root}")

    metadata_candidates = _list_echofake_metadata_candidates(echofake_root, split=split)
    last_error: Optional[Exception] = None
    for candidate in metadata_candidates:
        if not _echofake_metadata_path_matches_split(candidate, split=split):
            continue
        try:
            records = _load_tabular_records(candidate)
            if records:
                return _build_echofake_samples_from_records(records, echofake_root=echofake_root, split=split)
        except Exception as exc:
            last_error = exc

    try:
        return _build_echofake_samples_from_directory_scan(echofake_root=echofake_root, split=split)
    except Exception as directory_exc:
        if last_error is not None:
            raise RuntimeError(
                f"Failed to load EchoFake metadata from {echofake_root} for split={split}"
            ) from last_error
        raise directory_exc


def load_metadata_manifest(manifest_path: str | Path) -> List[Dict[str, object]]:
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Metadata manifest not found: {manifest_path}")

    samples: List[Dict[str, object]] = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                sample = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON in {manifest_path} at line {line_number}") from exc
            sample = dict(sample)
            if "audio_path" not in sample:
                raise RuntimeError(f"Missing audio_path in {manifest_path} at line {line_number}")
            sample["audio_path"] = Path(sample["audio_path"])
            if "source_audio_path" in sample and sample["source_audio_path"]:
                sample["source_audio_path"] = Path(sample["source_audio_path"])
            samples.append(sample)

    if not samples:
        raise FileNotFoundError(f"No samples found in metadata manifest {manifest_path}")
    return samples


def filter_samples_by_attack(
    samples: Sequence[Dict[str, object]],
    allowed_attacks: Sequence[str] | None = None,
    keep_bonafide: bool = True,
) -> List[Dict[str, object]]:
    allowed = set(allowed_attacks or [])
    filtered: List[Dict[str, object]] = []
    for sample in samples:
        label_name = str(sample["label_name"])
        attack_type = str(sample.get("attack_type", sample.get("fake_type", "")))
        if label_name == "bonafide":
            if keep_bonafide:
                filtered.append(dict(sample))
            continue
        if not allowed or attack_type in allowed:
            filtered.append(dict(sample))
    return filtered


def deterministic_partition_samples(
    samples: Sequence[Dict[str, object]],
    train_ratio: float = 0.6,
    dev_ratio: float = 0.2,
    salt: str = "incremental_protocol_v1",
) -> Dict[str, List[Dict[str, object]]]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")
    if not 0.0 <= dev_ratio < 1.0:
        raise ValueError("dev_ratio must be in [0, 1)")
    if train_ratio + dev_ratio >= 1.0:
        raise ValueError("train_ratio + dev_ratio must be < 1")

    buckets = {"train": [], "dev": [], "test": []}
    train_cutoff = train_ratio
    dev_cutoff = train_ratio + dev_ratio
    for sample in samples:
        key = f"{salt}:{sample['utt_id']}".encode("utf-8")
        hashed = hashlib.sha1(key).hexdigest()
        score = int(hashed[:8], 16) / 0xFFFFFFFF
        target = "train" if score < train_cutoff else "dev" if score < dev_cutoff else "test"
        buckets[target].append(dict(sample))
    return buckets


class MetadataAudioDataset(Dataset):
    def __init__(
        self,
        samples: Iterable[Dict[str, object]],
        max_length: int = 64600,
        random_crop: bool = False,
        sample_rate: int = 16000,
        enable_augment: bool = False,
        rir_root: str | Path | None = None,
        noise_root: str | Path | None = None,
        rir_prob: float = 0.0,
        noise_prob: float = 0.0,
        replay_prob: float = 0.0,
        snr_min_db: float = 5.0,
        snr_max_db: float = 20.0,
    ) -> None:
        self.samples = [dict(sample) for sample in samples]
        self.max_length = max_length
        self.random_crop = random_crop
        self.sample_rate = sample_rate
        self.augmentor = WaveformAugmentor(
            sample_rate=sample_rate,
            rir_root=rir_root,
            noise_root=noise_root,
            rir_prob=rir_prob,
            noise_prob=noise_prob,
            replay_prob=replay_prob,
            snr_min_db=snr_min_db,
            snr_max_db=snr_max_db,
        )
        self.enable_augment = bool(enable_augment and self.augmentor.enabled)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        meta = self.samples[index]
        waveform = _load_waveform(Path(meta["audio_path"]), sample_rate=self.sample_rate)
        waveform = crop_or_pad_waveform(waveform, self.max_length, random_crop=self.random_crop)
        if self.enable_augment:
            waveform = self.augmentor(waveform)
        waveform = normalize_waveform(waveform).squeeze(0)
        return {
            "waveform": waveform,
            "label": int(meta["label"]),
            "label_name": str(meta["label_name"]),
            "utt_id": str(meta["utt_id"]),
            "fake_type": str(meta["fake_type"]),
        }


class ASVspoof2019Dataset(Dataset):
    SPLIT_TO_PROTOCOL = {
        "train": "ASVspoof2019.LA.cm.train.trn.txt",
        "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
        "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
    }

    SPLIT_TO_DIR = {
        "train": "ASVspoof2019_LA_train",
        "dev": "ASVspoof2019_LA_dev",
        "eval": "ASVspoof2019_LA_eval",
    }

    def __init__(
        self,
        database_root: str | Path,
        protocols_root: str | Path,
        split: str,
        max_length: int = 64600,
        random_crop: bool = False,
    ) -> None:
        if split not in self.SPLIT_TO_PROTOCOL:
            raise ValueError(f"Unsupported split: {split}")
        self.database_root = Path(database_root)
        self.protocols_root = Path(protocols_root) / "ASVspoof2019_LA_cm_protocols"
        self.audio_dir = self.database_root / self.SPLIT_TO_DIR[split] / "flac"
        self.protocol_file = self.protocols_root / self.SPLIT_TO_PROTOCOL[split]
        self.max_length = max_length
        self.random_crop = random_crop
        self.samples: List[Dict[str, object]] = []

        with open(self.protocol_file, "r", encoding="utf-8") as handle:
            for line in handle:
                speaker, utt_id, _, fake_type, label = line.strip().split()
                self.samples.append(
                    {
                        "speaker": speaker,
                        "utt_id": utt_id,
                        "fake_type": fake_type,
                        "label_name": label,
                        "label": 1 if label == "spoof" else 0,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        meta = self.samples[index]
        utt_id = str(meta["utt_id"])
        waveform = _load_waveform(self.audio_dir / f"{utt_id}.flac")
        waveform = crop_or_pad_waveform(waveform, self.max_length, random_crop=self.random_crop)
        waveform = normalize_waveform(waveform).squeeze(0)
        return {
            "waveform": waveform,
            "label": int(meta["label"]),
            "label_name": str(meta["label_name"]),
            "utt_id": utt_id,
            "fake_type": str(meta["fake_type"]),
        }


class ASVspoof2021EvalDataset(Dataset):
    TRACK_TO_DIR = {
        "LA": "ASVspoof2021_LA_eval",
        "DF": "ASVspoof2021_DF_eval",
    }

    TRACK_TO_KEY = {
        "LA": ("LA", "CM", "trial_metadata.txt"),
        "DF": ("CM", "trial_metadata.txt"),
    }

    def __init__(
        self,
        asvspoof2021_root: str | Path,
        keys_root: str | Path,
        track: str = "LA",
        phase: str = "eval",
        max_length: int = 64600,
    ) -> None:
        if track not in self.TRACK_TO_DIR:
            raise ValueError(f"Unsupported track: {track}")
        self.asvspoof2021_root = Path(asvspoof2021_root)
        self.keys_root = Path(keys_root)
        self.audio_dir = self.asvspoof2021_root / self.TRACK_TO_DIR[track] / "flac"
        self.max_length = max_length
        self.samples: List[Dict[str, object]] = []

        key_parts = self.TRACK_TO_KEY[track]
        key_file = self.keys_root.joinpath(*key_parts)
        with open(key_file, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) < 8 or parts[7] != phase:
                    continue
                utt_id = parts[1]
                label_name = parts[5]
                self.samples.append(
                    {
                        "utt_id": utt_id,
                        "label_name": label_name,
                        "label": 1 if label_name == "spoof" else 0,
                        "fake_type": "spoof" if label_name == "spoof" else "bonafide",
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        meta = self.samples[index]
        utt_id = str(meta["utt_id"])
        waveform = _load_waveform(self.audio_dir / f"{utt_id}.flac")
        waveform = crop_or_pad_waveform(waveform, self.max_length, random_crop=False)
        waveform = normalize_waveform(waveform).squeeze(0)
        return {
            "waveform": waveform,
            "label": int(meta["label"]),
            "label_name": str(meta["label_name"]),
            "utt_id": utt_id,
            "fake_type": str(meta["fake_type"]),
        }


class CFADDataset(Dataset):
    def __init__(
        self,
        cfad_root: str | Path,
        variant: str = "noise",
        split: str = "train",
        max_length: int = 64600,
        random_crop: bool = False,
        sample_rate: int = 16000,
        enable_augment: bool = False,
        rir_root: str | Path | None = None,
        noise_root: str | Path | None = None,
        rir_prob: float = 0.0,
        noise_prob: float = 0.0,
        replay_prob: float = 0.0,
        snr_min_db: float = 5.0,
        snr_max_db: float = 20.0,
    ) -> None:
        self.samples = load_cfad_metadata(cfad_root=cfad_root, variant=variant, split=split)
        self.max_length = max_length
        self.random_crop = random_crop
        self.sample_rate = sample_rate
        self.augmentor = WaveformAugmentor(
            sample_rate=sample_rate,
            rir_root=rir_root,
            noise_root=noise_root,
            rir_prob=rir_prob,
            noise_prob=noise_prob,
            replay_prob=replay_prob,
            snr_min_db=snr_min_db,
            snr_max_db=snr_max_db,
        )
        self.enable_augment = bool(enable_augment and split == "train" and self.augmentor.enabled)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        meta = self.samples[index]
        waveform = _load_waveform(Path(meta["audio_path"]), sample_rate=self.sample_rate)
        waveform = crop_or_pad_waveform(waveform, self.max_length, random_crop=self.random_crop)
        if self.enable_augment:
            waveform = self.augmentor(waveform)
        waveform = normalize_waveform(waveform).squeeze(0)
        return {
            "waveform": waveform,
            "label": int(meta["label"]),
            "label_name": str(meta["label_name"]),
            "utt_id": str(meta["utt_id"]),
            "fake_type": str(meta["fake_type"]),
        }


class EchoFakeDataset(Dataset):
    def __init__(
        self,
        echofake_root: str | Path,
        split: str = "train",
        max_length: int = 64600,
        random_crop: bool = False,
        sample_rate: int = 16000,
        enable_augment: bool = False,
        rir_root: str | Path | None = None,
        noise_root: str | Path | None = None,
        rir_prob: float = 0.0,
        noise_prob: float = 0.0,
        replay_prob: float = 0.0,
        snr_min_db: float = 5.0,
        snr_max_db: float = 20.0,
    ) -> None:
        self.samples = load_echofake_metadata(echofake_root=echofake_root, split=split)
        self.max_length = max_length
        self.random_crop = random_crop
        self.sample_rate = sample_rate
        self.augmentor = WaveformAugmentor(
            sample_rate=sample_rate,
            rir_root=rir_root,
            noise_root=noise_root,
            rir_prob=rir_prob,
            noise_prob=noise_prob,
            replay_prob=replay_prob,
            snr_min_db=snr_min_db,
            snr_max_db=snr_max_db,
        )
        self.enable_augment = bool(enable_augment and split == "train" and self.augmentor.enabled)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        meta = self.samples[index]
        waveform = _load_waveform(Path(meta["audio_path"]), sample_rate=self.sample_rate)
        waveform = crop_or_pad_waveform(waveform, self.max_length, random_crop=self.random_crop)
        if self.enable_augment:
            waveform = self.augmentor(waveform)
        waveform = normalize_waveform(waveform).squeeze(0)
        return {
            "waveform": waveform,
            "label": int(meta["label"]),
            "label_name": str(meta["label_name"]),
            "utt_id": str(meta["utt_id"]),
            "fake_type": str(meta["fake_type"]),
        }


def collate_audio_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    waveforms = torch.stack([item["waveform"] for item in batch], dim=0)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {
        "waveforms": waveforms,
        "labels": labels,
        "utt_ids": [str(item["utt_id"]) for item in batch],
        "fake_types": [str(item["fake_type"]) for item in batch],
        "label_names": [str(item["label_name"]) for item in batch],
    }
