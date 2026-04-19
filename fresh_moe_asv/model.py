from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from .audio import LogSpectrogramExtractor, two_dimensional_dct


def build_model_config(**overrides: object) -> Dict[str, object]:
    config: Dict[str, object] = {
        "num_classes": 2,
        "expert_dim": 256,
        "router_hidden_dim": 256,
        "active_experts": [1, 2, 3, 4],
        "fusion_method": "soft_moe",
        "loss_name": "ocsoftmax",
        "freeze_xlsr": True,
        "xlsr_bundle": "WAV2VEC2_XLSR_300M",
        "xlsr_nodes": 64,
        "resnet_pretrained": False,
        "spec_bins": 224,
        "spec_frames": 224,
        "dct_freq": 64,
        "dct_time": 128,
        "uncertainty_beta": 1.0,
        "ocsoftmax_alpha": 20.0,
        "ocsoftmax_r_real": 0.9,
        "ocsoftmax_r_fake": 0.2,
    }
    config.update(overrides)
    return config


class AttentiveStatsPool(nn.Module):
    def __init__(self, input_dim: int, bottleneck_dim: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attention(x), dim=1)
        mean = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x - mean.unsqueeze(1)).pow(2), dim=1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)


class EvidentialHead(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(input_dim, num_classes),
        )

    def forward(self, embedding: torch.Tensor) -> Dict[str, torch.Tensor]:
        evidence = F.softplus(self.net(embedding))
        alpha = evidence + 1.0
        probs = alpha / alpha.sum(dim=-1, keepdim=True)
        uncertainty = float(self.num_classes) / alpha.sum(dim=-1)
        return {
            "embedding": embedding,
            "alpha": alpha,
            "probs": probs,
            "uncertainty": uncertainty,
        }


class TemporalGAMBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x, need_weights=False)
        x = residual + x
        x = x + self.ffn(self.norm2(x))
        return x


class XlsrAasistGamExpert(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        bundle_name: str = "WAV2VEC2_XLSR_300M",
        freeze_backbone: bool = True,
        num_nodes: int = 64,
    ) -> None:
        super().__init__()
        bundle = getattr(torchaudio.pipelines, bundle_name)
        self.backbone = bundle.get_model()
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            self.backbone.eval()
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.num_nodes = num_nodes
        backbone_model = self.backbone.model if hasattr(self.backbone, "model") else self.backbone
        backbone_dim = backbone_model.encoder.transformer.pos_conv_embed.embed_dim
        self.input_proj = nn.Linear(backbone_dim, embed_dim)
        self.blocks = nn.ModuleList([TemporalGAMBlock(embed_dim) for _ in range(2)])
        self.pool = AttentiveStatsPool(embed_dim)
        self.out_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.head = EvidentialHead(embed_dim, num_classes=num_classes)

    def forward(self, waveforms: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.freeze_backbone:
            with torch.no_grad():
                hidden_states, _ = self.backbone.extract_features(waveforms)
        else:
            hidden_states, _ = self.backbone.extract_features(waveforms)

        features = hidden_states[-1]
        features = self.input_proj(features)
        features = F.adaptive_avg_pool1d(features.transpose(1, 2), self.num_nodes).transpose(1, 2)
        for block in self.blocks:
            features = block(features)
        embedding = self.out_proj(self.pool(features))
        return self.head(embedding)


class LogSpectrogramResNetExpert(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        image_size: int = 224,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("torchvision is required for the ResNet18 expert") from exc

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder = resnet18(weights=weights)
        old_conv = self.encoder.conv1
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained and old_conv.weight.shape[1] == 3:
            new_conv.weight.data.copy_(old_conv.weight.data.mean(dim=1, keepdim=True))
        self.encoder.conv1 = new_conv
        self.encoder.fc = nn.Linear(self.encoder.fc.in_features, embed_dim)
        self.image_size = image_size
        self.head = EvidentialHead(embed_dim, num_classes=num_classes)

    def forward(self, log_spectrogram: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = F.adaptive_avg_pool2d(log_spectrogram.unsqueeze(1), (self.image_size, self.image_size))
        embedding = self.encoder(x)
        return self.head(embedding)


class DctBiGRUExpert(nn.Module):
    def __init__(self, input_freq: int, embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.LayerNorm(input_freq),
            nn.Linear(input_freq, embed_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=embed_dim // 2,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True,
        )
        self.pool = AttentiveStatsPool(embed_dim)
        self.out_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.head = EvidentialHead(embed_dim, num_classes=num_classes)

    def forward(self, dct_feature: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = dct_feature.transpose(1, 2)
        x = self.pre(x)
        x, _ = self.gru(x)
        embedding = self.out_proj(self.pool(x))
        return self.head(embedding)


class SincConv1d(nn.Module):
    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        sample_rate: int = 16000,
        stride: int = 1,
        min_low_hz: float = 30.0,
        min_band_hz: float = 50.0,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("SincConv1d kernel_size must be odd")
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = float(sample_rate)
        self.stride = stride
        self.min_low_hz = float(min_low_hz)
        self.min_band_hz = float(min_band_hz)

        low_hz = torch.linspace(self.min_low_hz, self.sample_rate / 2 - self.min_band_hz, out_channels + 1)
        self.low_hz_ = nn.Parameter(low_hz[:-1].view(-1, 1))
        self.band_hz_ = nn.Parameter((low_hz[1:] - low_hz[:-1]).view(-1, 1))
        self.register_buffer("window_", torch.hamming_window(kernel_size, periodic=False), persistent=False)
        n = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        self.register_buffer("n_", n, persistent=False)

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_), self.min_low_hz, self.sample_rate / 2)
        n = self.n_.to(device=waveforms.device, dtype=waveforms.dtype)
        window = self.window_.to(device=waveforms.device, dtype=waveforms.dtype)

        low = low.to(device=waveforms.device, dtype=waveforms.dtype)
        high = high.to(device=waveforms.device, dtype=waveforms.dtype)
        low_pass = 2 * low / self.sample_rate * torch.sinc(2 * low * n / self.sample_rate)
        high_pass = 2 * high / self.sample_rate * torch.sinc(2 * high * n / self.sample_rate)
        band_pass = (high_pass - low_pass) * window
        band_pass = band_pass / band_pass.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)
        filters = band_pass.view(self.out_channels, 1, self.kernel_size)
        return F.conv1d(
            waveforms,
            filters,
            stride=self.stride,
            padding=self.kernel_size // 2,
        )


class RawResidualBlock1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.leaky_relu(self.bn1(self.conv1(x)), negative_slope=0.2)
        x = self.bn2(self.conv2(x))
        x = F.leaky_relu(x + residual, negative_slope=0.2)
        return self.pool(x)


class RawNetSincExpert(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, sample_rate: int = 16000) -> None:
        super().__init__()
        self.sinc = SincConv1d(out_channels=80, kernel_size=251, sample_rate=sample_rate)
        self.bn = nn.BatchNorm1d(80)
        self.blocks = nn.Sequential(
            RawResidualBlock1d(80, 128, pool=3),
            RawResidualBlock1d(128, 256, pool=3),
            RawResidualBlock1d(256, 256, pool=3),
        )
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True,
        )
        self.pool = AttentiveStatsPool(256)
        self.out_proj = nn.Linear(512, embed_dim)
        self.head = EvidentialHead(embed_dim, num_classes=num_classes)

    def forward(self, waveforms: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.sinc(waveforms.unsqueeze(1))
        x = torch.log1p(torch.abs(x))
        x = F.leaky_relu(self.bn(x), negative_slope=0.2)
        x = self.blocks(x)
        x = x.transpose(1, 2)
        x, _ = self.gru(x)
        embedding = self.out_proj(self.pool(x))
        return self.head(embedding)


class OCSoftmaxHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        alpha: float = 20.0,
        r_real: float = 0.9,
        r_fake: float = 0.2,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.r_real = float(r_real)
        self.r_fake = float(r_fake)
        self.center = nn.Parameter(torch.empty(1, input_dim))
        nn.init.normal_(self.center, mean=0.0, std=0.02)

    def score(self, embedding: torch.Tensor) -> torch.Tensor:
        embedding = F.normalize(embedding, dim=-1)
        center = F.normalize(self.center, dim=-1)
        return torch.matmul(embedding, center.transpose(0, 1)).squeeze(-1)

    def forward(self, embedding: torch.Tensor, labels: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        cosine_score = self.score(embedding)
        output = {"score": cosine_score}
        if labels is None:
            return output

        bona_mask = labels == 0
        margin_score = cosine_score.clone()
        margin_score[bona_mask] = self.r_real - margin_score[bona_mask]
        margin_score[~bona_mask] = margin_score[~bona_mask] - self.r_fake
        loss = F.softplus(self.alpha * margin_score).mean()
        output["loss"] = loss
        return output


class FreshFourChannelMoE(nn.Module):
    def __init__(self, **config: object) -> None:
        super().__init__()
        cfg = build_model_config(**config)
        self.config = cfg
        self.num_classes = int(cfg["num_classes"])
        self.expert_dim = int(cfg["expert_dim"])
        self.fusion_method = str(cfg["fusion_method"])
        self.loss_name = str(cfg["loss_name"])
        self.uncertainty_beta = float(cfg["uncertainty_beta"])
        active_experts = cfg.get("active_experts", [1, 2, 3, 4])
        self.active_experts = tuple(sorted({int(index) for index in active_experts}))
        if not self.active_experts:
            raise ValueError("active_experts must contain at least one expert index")
        if any(index not in {1, 2, 3, 4} for index in self.active_experts):
            raise ValueError(f"Unsupported active_experts: {self.active_experts}")
        self.log_spectrogram = LogSpectrogramExtractor()
        all_expert_names = {
            1: "E1_XLSR_AASIST_GAM",
            2: "E2_LOGSPEC_RESNET18",
            3: "E3_DCT_BIGRU",
            4: "E4_RAWNET_SINC",
        }
        self.expert_names = [all_expert_names[index] for index in self.active_experts]

        if 1 in self.active_experts:
            self.expert_1 = XlsrAasistGamExpert(
                embed_dim=self.expert_dim,
                num_classes=self.num_classes,
                bundle_name=str(cfg["xlsr_bundle"]),
                freeze_backbone=bool(cfg["freeze_xlsr"]),
                num_nodes=int(cfg["xlsr_nodes"]),
            )
        if 2 in self.active_experts:
            self.expert_2 = LogSpectrogramResNetExpert(
                embed_dim=self.expert_dim,
                num_classes=self.num_classes,
                image_size=int(cfg["spec_bins"]),
                pretrained=bool(cfg["resnet_pretrained"]),
            )
        if 3 in self.active_experts:
            self.expert_3 = DctBiGRUExpert(
                input_freq=int(cfg["dct_freq"]),
                embed_dim=self.expert_dim,
                num_classes=self.num_classes,
            )
        if 4 in self.active_experts:
            self.expert_4 = RawNetSincExpert(
                embed_dim=self.expert_dim,
                num_classes=self.num_classes,
            )

        if len(self.active_experts) > 1:
            router_in_dim = self.expert_dim * len(self.active_experts) + len(self.active_experts)
            router_hidden_dim = int(cfg["router_hidden_dim"])
            self.router = nn.Sequential(
                nn.LayerNorm(router_in_dim),
                nn.Linear(router_in_dim, router_hidden_dim),
                nn.GELU(),
                nn.Dropout(p=0.1),
                nn.Linear(router_hidden_dim, len(self.active_experts)),
            )
        else:
            self.router = None
        self.expert_ocsoftmax = nn.ModuleList(
            [
                OCSoftmaxHead(
                    input_dim=self.expert_dim,
                    alpha=float(cfg["ocsoftmax_alpha"]),
                    r_real=float(cfg["ocsoftmax_r_real"]),
                    r_fake=float(cfg["ocsoftmax_r_fake"]),
                )
                for _ in self.active_experts
            ]
        )
        self.fused_ocsoftmax = OCSoftmaxHead(
            input_dim=self.expert_dim,
            alpha=float(cfg["ocsoftmax_alpha"]),
            r_real=float(cfg["ocsoftmax_r_real"]),
            r_fake=float(cfg["ocsoftmax_r_fake"]),
        )

    def _route_scores(self, gate_logits: torch.Tensor, uncertainties: torch.Tensor) -> torch.Tensor:
        return gate_logits - self.uncertainty_beta * uncertainties

    def _certainty_weights(self, uncertainties: torch.Tensor) -> torch.Tensor:
        return (1.0 - uncertainties).clamp_min(1e-4)

    @staticmethod
    def _normalize_weights(weights: torch.Tensor) -> torch.Tensor:
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _route(self, gate_logits: torch.Tensor, uncertainties: torch.Tensor) -> torch.Tensor:
        if gate_logits.size(-1) == 1:
            return torch.ones_like(gate_logits)
        route_logits = self._route_scores(gate_logits, uncertainties)

        if self.fusion_method == "soft_moe":
            return torch.softmax(route_logits, dim=-1)

        if self.fusion_method == "hard_top1_moe":
            soft = torch.softmax(route_logits, dim=-1)
            index = soft.argmax(dim=-1)
            hard = F.one_hot(index, num_classes=soft.size(-1)).float()
            return hard - soft.detach() + soft

        if self.fusion_method == "sparse_top2_moe":
            top_values, top_indices = torch.topk(route_logits, k=2, dim=-1)
            masked = torch.full_like(route_logits, fill_value=torch.finfo(route_logits.dtype).min)
            masked.scatter_(dim=-1, index=top_indices, src=top_values)
            return torch.softmax(masked, dim=-1)

        if self.fusion_method == "uncertainty_aware_moe":
            routed = torch.softmax(route_logits, dim=-1)
            return self._normalize_weights(routed * self._certainty_weights(uncertainties))

        raise ValueError(f"Unknown fusion method: {self.fusion_method}")

    def forward(self, waveforms: torch.Tensor) -> Dict[str, object]:
        log_spec = self.log_spectrogram(waveforms) if any(index in self.active_experts for index in (2, 3)) else None
        dct_feat = (
            two_dimensional_dct(
                log_spec,
                out_freq=int(self.config["dct_freq"]),
                out_time=int(self.config["dct_time"]),
            )
            if 3 in self.active_experts
            else None
        )

        expert_outputs = []
        for index in self.active_experts:
            if index == 1:
                expert_outputs.append(self.expert_1(waveforms))
            elif index == 2:
                expert_outputs.append(self.expert_2(log_spec))
            elif index == 3:
                expert_outputs.append(self.expert_3(dct_feat))
            elif index == 4:
                expert_outputs.append(self.expert_4(waveforms))

        embeddings = torch.stack([output["embedding"] for output in expert_outputs], dim=1)
        alphas = torch.stack([output["alpha"] for output in expert_outputs], dim=1)
        probs = torch.stack([output["probs"] for output in expert_outputs], dim=1)
        uncertainties = torch.stack([output["uncertainty"] for output in expert_outputs], dim=1)

        if self.router is None:
            gate_logits = embeddings.new_zeros(embeddings.size(0), 1)
            route_logits = gate_logits
            certainty_weights = self._certainty_weights(uncertainties)
            gate_weights = embeddings.new_ones(embeddings.size(0), 1)
        else:
            router_input = torch.cat([embeddings.reshape(embeddings.size(0), -1), uncertainties], dim=-1)
            gate_logits = self.router(router_input)
            route_logits = self._route_scores(gate_logits, uncertainties)
            certainty_weights = self._certainty_weights(uncertainties)
            gate_weights = self._route(gate_logits, uncertainties)
        fused_embedding = torch.sum(gate_weights.unsqueeze(-1) * embeddings, dim=1)

        fused_alpha = 1.0 + torch.sum(gate_weights.unsqueeze(-1) * (alphas - 1.0), dim=1)
        fused_probs = fused_alpha / fused_alpha.sum(dim=-1, keepdim=True)
        fused_uncertainty = float(self.num_classes) / fused_alpha.sum(dim=-1)
        if gate_weights.size(-1) == 1:
            balance_loss = fused_embedding.new_zeros(())
        else:
            balance_loss = (gate_weights.mean(dim=0) - (1.0 / gate_weights.size(-1))).pow(2).mean()

        return {
            "expert_names": self.expert_names,
            "expert_outputs": expert_outputs,
            "expert_probs": probs,
            "expert_uncertainties": uncertainties,
            "fused_embedding": fused_embedding,
            "gate_logits": gate_logits,
            "route_logits": route_logits,
            "certainty_weights": certainty_weights,
            "gate_weights": gate_weights,
            "fused_alpha": fused_alpha,
            "fused_probs": fused_probs,
            "fused_uncertainty": fused_uncertainty,
            "balance_loss": balance_loss,
        }

    def compute_loss(
        self,
        outputs: Dict[str, object],
        labels: torch.Tensor,
        aux_weight: float = 0.25,
        balance_weight: float = 0.01,
        uncertainty_weight: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        expert_outputs = outputs["expert_outputs"]
        balance_loss = outputs["balance_loss"]
        if self.loss_name == "ocsoftmax":
            fused_ocsoftmax = self.fused_ocsoftmax(outputs["fused_embedding"], labels)["loss"]
            expert_ocsoftmax = torch.stack(
                [
                    loss_head(expert_output["embedding"], labels)["loss"]
                    for loss_head, expert_output in zip(self.expert_ocsoftmax, expert_outputs)
                ]
            ).mean()
            fused_loss = fused_ocsoftmax
            expert_loss = expert_ocsoftmax
        elif self.loss_name == "nll":
            fused_probs = outputs["fused_probs"]
            fused_loss = F.nll_loss(torch.log(fused_probs.clamp_min(1e-8)), labels)
            expert_loss = torch.stack(
                [
                    F.nll_loss(torch.log(expert_output["probs"].clamp_min(1e-8)), labels)
                    for expert_output in expert_outputs
                ]
            ).mean()
        else:
            raise ValueError(f"Unknown loss name: {self.loss_name}")
        fused_uncertainty = outputs["fused_uncertainty"].mean()
        total = (
            fused_loss
            + aux_weight * expert_loss
            + balance_weight * balance_loss
            + uncertainty_weight * fused_uncertainty
        )
        return {
            "total": total,
            "fused_loss": fused_loss.detach(),
            "expert_loss": expert_loss.detach(),
            "balance": balance_loss.detach(),
            "uncertainty": fused_uncertainty.detach(),
        }

    def score_from_outputs(self, outputs: Dict[str, object]) -> torch.Tensor:
        if self.loss_name == "ocsoftmax":
            return self.fused_ocsoftmax(outputs["fused_embedding"])["score"]
        return outputs["fused_probs"][:, 0]
