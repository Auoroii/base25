from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import WavLMConfig, WavLMModel

from src.models.condition import RawConditionEstimator

DEFAULT_WAVLM_BACKBONE = "microsoft/wavlm-base-plus"


def _compute_feature_mask(
    backbone: WavLMModel, attention_mask: Optional[torch.Tensor], feature_len: int
) -> torch.Tensor:
    if attention_mask is None:
        return torch.ones(
            (feature_len,), dtype=torch.long, device=next(backbone.parameters()).device
        ).unsqueeze(0)
    input_lengths = attention_mask.long().sum(dim=-1)
    feat_lengths = backbone._get_feat_extract_output_lengths(input_lengths)
    max_len = feature_len
    mask = torch.arange(max_len, device=attention_mask.device)[None, :] < feat_lengths[:, None]
    return mask


def _masked_mean(
    hidden_states: torch.Tensor, feature_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if feature_mask is None:
        return hidden_states.mean(dim=1)
    mask = feature_mask.float().unsqueeze(-1)
    summed = (hidden_states * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


def _wavlm_local_candidates() -> list[Path]:
    project_root = Path(__file__).resolve().parents[2]
    return [
        project_root / "pretrained" / "wavlm-base-plus",
        Path.cwd() / "pretrained" / "wavlm-base-plus",
        project_root / "wavlm-base-plus",
        Path.cwd() / "wavlm-base-plus",
    ]


def _resolve_wavlm_path(backbone_name: Optional[str] = None) -> str:
    requested = str(backbone_name or "").strip()
    if requested and requested != DEFAULT_WAVLM_BACKBONE:
        return requested

    env_path = os.environ.get("WAVLM_BASE_PATH")
    if env_path:
        env_candidate = Path(env_path).expanduser()
        looks_like_local_path = (
            env_candidate.is_absolute()
            or env_path.startswith(".")
            or "/" in env_path
            or "\\" in env_path
        )
        if not looks_like_local_path or env_candidate.is_dir():
            return str(env_candidate) if env_candidate.is_dir() else env_path

    for candidate in _wavlm_local_candidates():
        if candidate.is_dir():
            return str(candidate)

    return requested or DEFAULT_WAVLM_BACKBONE


def _wavlm_missing_help(model_path: str) -> str:
    candidates = "\n".join(f"  - {candidate}" for candidate in _wavlm_local_candidates())
    return (
        f"Unable to load WavLM backbone from '{model_path}'.\n"
        "If this machine cannot reach HuggingFace, download the model first:\n"
        "  export HF_ENDPOINT=https://hf-mirror.com\n"
        "  huggingface-cli download microsoft/wavlm-base-plus "
        "--local-dir pretrained/wavlm-base-plus --local-dir-use-symlinks False\n"
        "Or set WAVLM_BASE_PATH to a local directory containing config.json and model weights.\n"
        f"Local paths checked:\n{candidates}"
    )


def _disable_feature_input_requires_grad(backbone: WavLMModel) -> None:
    feature_extractor = getattr(backbone, "feature_extractor", None)
    if feature_extractor is not None and hasattr(feature_extractor, "_requires_grad"):
        feature_extractor._requires_grad = False


ConditionLayer = Union[str, int]


def _parse_condition_layer(value: Any) -> ConditionLayer:
    if value is None:
        return "last"
    if isinstance(value, str):
        value_str = value.strip().lower()
        if value_str == "last":
            return "last"
        return int(value_str)
    return int(value)


def _parse_condition_layers(value: Any, fallback: Any = "last") -> List[ConditionLayer]:
    if value is None:
        value = fallback
    if isinstance(value, (list, tuple)):
        return [_parse_condition_layer(item) for item in value]
    if isinstance(value, str) and "," in value:
        return [_parse_condition_layer(item) for item in value.split(",") if item.strip()]
    return [_parse_condition_layer(value)]


def _parse_int_layers(value: Any, fallback: str = "4,8,12") -> List[int]:
    if value is None:
        value = fallback
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    layers = [int(item) for item in items]
    if not layers:
        raise ValueError("nc_adapter_layers must contain at least one layer index.")
    return layers


class NoiseConditionedResidualAdapter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        cond_dim: int,
        bottleneck: int = 128,
        residual_scale: float = 1.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cond_dim = int(cond_dim)
        self.residual_scale = float(residual_scale)
        bottleneck = max(1, int(bottleneck))

        self.norm = nn.LayerNorm(self.hidden_size)
        self.down = nn.Linear(self.hidden_size, bottleneck)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(float(dropout))
        self.up = nn.Linear(bottleneck, self.hidden_size)
        self.gate = nn.Sequential(
            nn.LayerNorm(self.cond_dim),
            nn.Linear(self.cond_dim, self.hidden_size),
            nn.Sigmoid(),
        )
        self.last_gate_mean: Optional[torch.Tensor] = None

        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(
        self, hidden: torch.Tensor, cond_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        adapter_delta = self.up(self.dropout(self.act(self.down(self.norm(hidden)))))
        gate = self.gate(cond_feat).unsqueeze(1)
        self.last_gate_mean = gate.detach().mean()
        calibrated_hidden = hidden + self.residual_scale * gate * adapter_delta
        return calibrated_hidden, adapter_delta


class WavLMSERTeacher(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        backbone_name: Optional[str] = None,
        config: Optional[WavLMConfig] = None,
    ) -> None:
        super().__init__()
        if config is not None:
            self.backbone = WavLMModel(config)
        else:
            model_path = _resolve_wavlm_path(backbone_name)
            local_only = os.path.isdir(model_path)
            try:
                self.backbone = WavLMModel.from_pretrained(
                    model_path, local_files_only=local_only
                )
            except Exception as exc:
                raise RuntimeError(_wavlm_missing_help(model_path)) from exc
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)

    def forward(
        self, wav: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor | Tuple[torch.Tensor, ...]]:
        outputs = self.backbone(
            wav,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        feature_mask = _compute_feature_mask(
            self.backbone, attention_mask, outputs.last_hidden_state.shape[1]
        )
        pooled = _masked_mean(outputs.last_hidden_state, feature_mask)
        logits = self.classifier(pooled)
        return {
            "logits": logits,
            "hidden_states": outputs.hidden_states,
            "pooled": pooled,
            "emotion_repr": pooled,
            "feature_mask": feature_mask,
        }


class WavLMSERStudent(nn.Module):
    def __init__(
        self,
        config: WavLMConfig,
        num_classes: int = 4,
        model_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.model_args = dict(model_args or {})
        self.num_snr_classes = int(self.model_args.get("num_snr_classes", 0) or 0)
        self.num_noise_classes = int(self.model_args.get("num_noise_classes", 0) or 0)
        self.use_aux_snr = bool(self.model_args.get("use_aux_snr", False))
        self.use_aux_noise = bool(self.model_args.get("use_aux_noise", False))
        self.use_raw_condition_estimator = bool(
            self.model_args.get("use_raw_condition_estimator", False)
        )
        self.raw_condition_dim = int(self.model_args.get("raw_condition_dim", 64) or 64)
        self.dynamic_kd_num_layers = int(
            self.model_args.get("dynamic_kd_num_layers", 12) or 12
        )
        self.dynamic_kd_condition_layer = str(
            self.model_args.get("dynamic_kd_condition_layer", "last") or "last"
        ).strip().lower()
        self.raw_condition_layers = _parse_condition_layers(
            self.model_args.get("raw_condition_layers"),
            fallback=self.dynamic_kd_condition_layer,
        )
        self.raw_condition_detach = bool(self.model_args.get("raw_condition_detach", True))
        self.use_condition_film = bool(self.model_args.get("use_condition_film", False))
        self.dynamic_kd_temperature = float(
            self.model_args.get("dynamic_kd_temperature", 3.0) or 3.0
        )
        self.use_layer_aware_nc_adapter = bool(
            self.model_args.get("use_layer_aware_nc_adapter", False)
        )
        self.nc_adapter_layers = _parse_int_layers(
            self.model_args.get("nc_adapter_layers"), fallback="4,8,12"
        )
        self.nc_adapter_bottleneck = int(
            self.model_args.get("nc_adapter_bottleneck", 128) or 128
        )
        self.nc_adapter_residual_scale = float(
            self.model_args.get("nc_adapter_residual_scale", 1.0) or 1.0
        )
        self.nc_adapter_dropout = float(
            self.model_args.get("nc_adapter_dropout", 0.1) or 0.1
        )
        self.nc_adapter_use_dynamic_fusion = bool(
            self.model_args.get("nc_adapter_use_dynamic_fusion", True)
        )
        self.nc_adapter_use_calibrated_kd = bool(
            self.model_args.get("nc_adapter_use_calibrated_kd", True)
        )
        self.nc_adapter_fusion_temperature = max(
            1e-6, float(self.model_args.get("nc_adapter_fusion_temperature", 1.0) or 1.0)
        )
        if self.use_layer_aware_nc_adapter and not self.use_raw_condition_estimator:
            raise ValueError(
                "use_layer_aware_nc_adapter=True requires "
                "use_raw_condition_estimator=True so cond_feat is available."
            )

        self.backbone = WavLMModel(config)
        _disable_feature_input_requires_grad(self.backbone)
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_classes)
        max_hidden_state_index = int(self.backbone.config.num_hidden_layers)
        if self.use_layer_aware_nc_adapter:
            invalid_layers = [
                idx
                for idx in self.nc_adapter_layers
                if idx < 0 or idx > max_hidden_state_index
            ]
            if invalid_layers:
                raise ValueError(
                    "nc_adapter_layers contains invalid hidden state indices "
                    f"{invalid_layers}; valid range is 0..{max_hidden_state_index}."
                )
        self.raw_condition_adapter = (
            nn.Sequential(
                nn.LayerNorm(self.backbone.config.hidden_size * len(self.raw_condition_layers)),
                nn.Linear(
                    self.backbone.config.hidden_size * len(self.raw_condition_layers),
                    self.backbone.config.hidden_size,
                ),
                nn.GELU(),
                nn.LayerNorm(self.backbone.config.hidden_size),
            )
            if self.use_raw_condition_estimator and len(self.raw_condition_layers) > 1
            else None
        )
        self.raw_condition_estimator = (
            RawConditionEstimator(
                hidden_size=self.backbone.config.hidden_size,
                raw_condition_dim=self.raw_condition_dim,
                num_distill_layers=self.dynamic_kd_num_layers,
                num_snr_classes=self.num_snr_classes,
                num_noise_classes=self.num_noise_classes,
                use_aux_snr=self.use_aux_snr,
                use_aux_noise=self.use_aux_noise,
                layer_weight_temperature=self.dynamic_kd_temperature,
            )
            if self.use_raw_condition_estimator
            else None
        )
        self.condition_film = None
        if self.use_raw_condition_estimator and self.use_condition_film:
            film_linear = nn.Linear(
                self.raw_condition_dim,
                self.backbone.config.hidden_size * 2,
            )
            nn.init.zeros_(film_linear.weight)
            nn.init.zeros_(film_linear.bias)
            self.condition_film = nn.Sequential(
                nn.LayerNorm(self.raw_condition_dim),
                film_linear,
            )
        self.nc_adapters = nn.ModuleList()
        self.layer_fusion_head: Optional[nn.Sequential] = None
        if self.use_layer_aware_nc_adapter:
            self.nc_adapters = nn.ModuleList(
                [
                    NoiseConditionedResidualAdapter(
                        hidden_size=self.backbone.config.hidden_size,
                        cond_dim=self.raw_condition_dim,
                        bottleneck=self.nc_adapter_bottleneck,
                        residual_scale=self.nc_adapter_residual_scale,
                        dropout=self.nc_adapter_dropout,
                    )
                    for _ in self.nc_adapter_layers
                ]
            )
            fusion_linear = nn.Linear(self.raw_condition_dim, len(self.nc_adapter_layers))
            nn.init.zeros_(fusion_linear.bias)
            self.layer_fusion_head = nn.Sequential(
                nn.LayerNorm(self.raw_condition_dim),
                fusion_linear,
            )
        self.snr_head = (
            nn.Linear(self.backbone.config.hidden_size, self.num_snr_classes)
            if (
                not self.use_raw_condition_estimator
                and self.use_aux_snr
                and self.num_snr_classes > 0
            )
            else None
        )
        self.noise_head = (
            nn.Linear(self.backbone.config.hidden_size, self.num_noise_classes)
            if (
                not self.use_raw_condition_estimator
                and self.use_aux_noise
                and self.num_noise_classes > 0
            )
            else None
        )

    @classmethod
    def from_teacher(
        cls,
        teacher: WavLMSERTeacher,
        num_classes: int = 4,
        student_cfg_overrides: Optional[Dict[str, Any]] = None,
        model_args: Optional[Dict[str, Any]] = None,
    ) -> "WavLMSERStudent":
        overrides = dict(student_cfg_overrides or {})
        teacher_cfg = teacher.backbone.config.to_dict()
        if "num_hidden_layers" in overrides and overrides["num_hidden_layers"] is not None:
            teacher_cfg["num_hidden_layers"] = int(overrides.pop("num_hidden_layers"))
        student_cfg = WavLMConfig(**{**teacher_cfg, **overrides})
        student = cls(config=student_cfg, num_classes=num_classes, model_args=model_args)
        student.init_from_teacher(teacher)
        return student

    @staticmethod
    def _build_layer_mapping(student_layers: int, teacher_layers: int) -> list[tuple[int, int]]:
        if student_layers <= 0 or teacher_layers <= 0:
            return []
        if student_layers == 6 and teacher_layers >= 12:
            return list(zip(range(6), [1, 3, 5, 7, 9, 11]))
        if student_layers == teacher_layers:
            return list(zip(range(student_layers), range(teacher_layers)))
        t_idx = torch.linspace(0, teacher_layers - 1, steps=student_layers).round().long().tolist()
        return list(zip(range(student_layers), t_idx))

    @staticmethod
    def _copy_backbone_weights(dst_backbone: WavLMModel, src_backbone: WavLMModel) -> list:
        try:
            dst_backbone.feature_extractor.load_state_dict(src_backbone.feature_extractor.state_dict())
        except RuntimeError:
            pass
        try:
            dst_backbone.feature_projection.load_state_dict(src_backbone.feature_projection.state_dict())
        except RuntimeError:
            pass
        try:
            dst_backbone.encoder.pos_conv_embed.load_state_dict(src_backbone.encoder.pos_conv_embed.state_dict())
        except RuntimeError:
            pass
        if hasattr(dst_backbone.encoder, "layer_norm") and hasattr(src_backbone.encoder, "layer_norm"):
            try:
                dst_backbone.encoder.layer_norm.load_state_dict(src_backbone.encoder.layer_norm.state_dict())
            except RuntimeError:
                pass

        mapping = WavLMSERStudent._build_layer_mapping(
            len(dst_backbone.encoder.layers), len(src_backbone.encoder.layers)
        )
        for s_idx, t_idx in mapping:
            try:
                dst_backbone.encoder.layers[s_idx].load_state_dict(
                    src_backbone.encoder.layers[t_idx].state_dict()
                )
            except RuntimeError:
                continue
        return mapping

    def init_from_teacher(self, teacher: WavLMSERTeacher) -> None:
        mapping = self._copy_backbone_weights(self.backbone, teacher.backbone)
        if self.classifier.weight.shape == teacher.classifier.weight.shape:
            self.classifier.load_state_dict(teacher.classifier.state_dict())
        print("Initialized student from teacher layers:", mapping)

    def get_model_meta(self) -> Dict[str, Any]:
        return dict(self.model_args)

    def freeze_feature_extractor(self, freeze: bool = True) -> None:
        for p in self.backbone.feature_extractor.parameters():
            p.requires_grad = not freeze

    def _select_condition_hidden(
        self, outputs: Any
    ) -> torch.Tensor:
        selected = []
        for layer in self.raw_condition_layers:
            if layer == "last":
                hidden = outputs.last_hidden_state
            else:
                idx = int(layer)
                if idx < 0 or idx >= len(outputs.hidden_states):
                    raise ValueError(
                        f"raw_condition_layers contains {idx}, but WavLM returned "
                        f"{len(outputs.hidden_states)} hidden states."
                    )
                hidden = outputs.hidden_states[idx]
            if self.raw_condition_detach:
                hidden = hidden.detach()
            selected.append(hidden)
        if len(selected) == 1:
            return selected[0]
        if self.raw_condition_adapter is None:
            raise RuntimeError("raw_condition_adapter is required for multi-layer condition input.")
        return self.raw_condition_adapter(torch.cat(selected, dim=-1))

    def _apply_condition_film(
        self, pooled: torch.Tensor, cond_feat: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.condition_film is None or cond_feat is None:
            return pooled
        gamma_beta = self.condition_film(cond_feat)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return pooled * (1.0 + gamma) + beta

    def _apply_layer_aware_nc_adapter(
        self,
        hidden_states: Tuple[torch.Tensor, ...],
        cond_feat: torch.Tensor,
        feature_mask: Optional[torch.Tensor],
    ) -> Dict[str, Any]:
        if self.layer_fusion_head is None:
            raise RuntimeError("layer_fusion_head is required for LA-NCERA.")

        calibrated_by_layer: Dict[int, torch.Tensor] = {}
        pooled_layers: List[torch.Tensor] = []
        delta_losses: List[torch.Tensor] = []
        gate_means: List[torch.Tensor] = []

        for layer_idx, adapter in zip(self.nc_adapter_layers, self.nc_adapters):
            if layer_idx < 0 or layer_idx >= len(hidden_states):
                raise ValueError(
                    f"nc_adapter_layers contains {layer_idx}, but WavLM returned "
                    f"{len(hidden_states)} hidden states."
                )
            calibrated_hidden, adapter_delta = adapter(hidden_states[layer_idx], cond_feat)
            calibrated_by_layer[int(layer_idx)] = calibrated_hidden
            pooled_layers.append(_masked_mean(calibrated_hidden, feature_mask))
            delta_losses.append(adapter_delta.pow(2).mean())
            if adapter.last_gate_mean is not None:
                gate_means.append(adapter.last_gate_mean.to(device=cond_feat.device))

        stacked_pooled = torch.stack(pooled_layers, dim=1)
        if self.nc_adapter_use_dynamic_fusion:
            fusion_logits = self.layer_fusion_head(cond_feat)
            fusion_logits = fusion_logits / self.nc_adapter_fusion_temperature
            fusion_weights = torch.softmax(fusion_logits, dim=-1)
        else:
            fusion_weights = torch.full(
                (cond_feat.shape[0], len(self.nc_adapter_layers)),
                1.0 / float(len(self.nc_adapter_layers)),
                device=cond_feat.device,
                dtype=stacked_pooled.dtype,
            )
        pooled = (stacked_pooled * fusion_weights.unsqueeze(-1)).sum(dim=1)

        hidden_states_for_kd = list(hidden_states)
        if self.nc_adapter_use_calibrated_kd:
            for layer_idx, calibrated_hidden in calibrated_by_layer.items():
                hidden_states_for_kd[layer_idx] = calibrated_hidden

        nc_adapter_reg_loss = (
            torch.stack(delta_losses).mean()
            if delta_losses
            else torch.tensor(0.0, device=cond_feat.device)
        )
        nc_adapter_gate_mean = (
            torch.stack(gate_means).mean()
            if gate_means
            else torch.tensor(0.0, device=cond_feat.device)
        )
        nc_adapter_delta_norm = torch.sqrt(nc_adapter_reg_loss.detach().clamp_min(0.0))
        return {
            "pooled": pooled,
            "hidden_states_for_kd": tuple(hidden_states_for_kd),
            "nc_adapter_layer_weights": fusion_weights,
            "nc_adapter_gate_mean": nc_adapter_gate_mean,
            "nc_adapter_delta_norm": nc_adapter_delta_norm,
            "nc_adapter_reg_loss": nc_adapter_reg_loss,
        }

    def forward(
        self,
        wav: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        snr_values: Optional[torch.Tensor] = None,
        snr_ids: Optional[torch.Tensor] = None,
        noise_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        del snr_values, snr_ids, noise_ids
        outputs = self.backbone(
            wav,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        feature_mask = _compute_feature_mask(
            self.backbone, attention_mask, outputs.last_hidden_state.shape[1]
        )
        pooled_raw = _masked_mean(outputs.last_hidden_state, feature_mask)
        out: Dict[str, Any] = {
            "logits": None,
            "hidden_states": outputs.hidden_states,
            "pooled": pooled_raw,
            "pooled_raw": pooled_raw,
            "feature_mask": feature_mask,
            "cond_feat": None,
            "snr_logits": None,
            "noise_logits": None,
            "layer_logits": None,
            "layer_weights_dynamic": None,
        }
        if self.raw_condition_estimator is not None:
            condition_hidden = self._select_condition_hidden(outputs)
            condition_out = self.raw_condition_estimator(condition_hidden, feature_mask)
            out.update(condition_out)
        else:
            if self.snr_head is not None:
                out["snr_logits"] = self.snr_head(pooled_raw)
            if self.noise_head is not None:
                out["noise_logits"] = self.noise_head(pooled_raw)
        if self.use_layer_aware_nc_adapter:
            cond_feat = out.get("cond_feat")
            if cond_feat is None:
                raise RuntimeError("LA-NCERA requires RawConditionEstimator to produce cond_feat.")
            adapter_out = self._apply_layer_aware_nc_adapter(
                outputs.hidden_states,
                cond_feat,
                feature_mask,
            )
            out.update(adapter_out)
            out["emotion_repr"] = adapter_out["pooled"]
            out["logits"] = self.classifier(adapter_out["pooled"])
            return out
        pooled = self._apply_condition_film(pooled_raw, out.get("cond_feat"))
        out["pooled"] = pooled
        out["emotion_repr"] = pooled
        out["logits"] = self.classifier(pooled)
        return out
