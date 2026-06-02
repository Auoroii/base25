from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def supervised_clean_noisy_contrastive_loss(
    student_repr: torch.Tensor,
    teacher_repr: torch.Tensor,
    labels: torch.Tensor,
    projection_head: torch.nn.Module,
    temperature: float = 0.1,
    teacher_detach: bool = True,
    include_student_student: bool = True,
    include_teacher_teacher: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Apply supervised contrastive learning with noisy student anchors."""
    if student_repr.dim() != 2 or teacher_repr.dim() != 2:
        raise ValueError("student_repr and teacher_repr must have shape [B, D].")
    if student_repr.shape != teacher_repr.shape:
        raise ValueError("student_repr and teacher_repr must have the same shape.")
    if student_repr.shape[0] == 0:
        raise ValueError("CN-SupCon requires a non-empty batch.")

    labels = labels.to(device=student_repr.device, dtype=torch.long).reshape(-1)
    batch_size = student_repr.shape[0]
    if labels.shape[0] != batch_size:
        raise ValueError("labels must contain one value per representation.")

    teacher_input = teacher_repr.detach() if bool(teacher_detach) else teacher_repr
    student_projected = F.normalize(
        projection_head(student_repr).float(), p=2, dim=-1, eps=float(eps)
    )
    teacher_projected = F.normalize(
        projection_head(teacher_input).float(), p=2, dim=-1, eps=float(eps)
    )

    candidates = torch.cat([teacher_projected, student_projected], dim=0)
    logits = torch.matmul(student_projected, candidates.transpose(0, 1))
    logits = logits / max(float(temperature), float(eps))

    identity = torch.eye(batch_size, device=student_repr.device, dtype=torch.bool)
    same_label = labels[:, None].eq(labels[None, :])
    paired_teacher_mask = identity
    teacher_positive_mask = (
        same_label if bool(include_teacher_teacher) else paired_teacher_mask
    )
    student_positive_mask = (
        same_label & ~identity
        if bool(include_student_student)
        else torch.zeros_like(same_label)
    )
    positive_mask = torch.cat([teacher_positive_mask, student_positive_mask], dim=1)

    # Every teacher candidate is valid. The matching student candidate is the
    # anchor itself and must be removed from the denominator.
    denominator_mask = torch.ones(
        (batch_size, batch_size * 2),
        device=student_repr.device,
        dtype=torch.bool,
    )
    denominator_mask[:, batch_size:] &= ~identity
    masked_logits = logits.masked_fill(~denominator_mask, float("-inf"))
    log_denominator = torch.logsumexp(masked_logits, dim=1, keepdim=True)
    log_prob = logits - log_denominator
    positive_count = positive_mask.sum(dim=1).clamp_min(1)
    loss = -(log_prob.masked_fill(~positive_mask, 0.0).sum(dim=1) / positive_count)
    return loss.mean()


def kd_kl_loss(
    logits_s: torch.Tensor, logits_t: torch.Tensor, temperature: float
) -> torch.Tensor:
    t = float(max(1e-6, temperature))
    log_ps = F.log_softmax(logits_s / t, dim=-1)
    pt = F.softmax(logits_t / t, dim=-1)
    return F.kl_div(log_ps, pt, reduction="batchmean")


def emotion_preserve_gate(
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    labels: torch.Tensor,
    min_gate: float = 0.3,
    gamma: float = 1.0,
    use_student_hardness: bool = True,
) -> torch.Tensor:
    with torch.no_grad():
        labels = labels.to(device=logits_t.device, dtype=torch.long)
        batch_indices = torch.arange(logits_t.shape[0], device=logits_t.device)
        pt = F.softmax(logits_t, dim=-1)
        ps = F.softmax(logits_s, dim=-1)
        teacher_label_conf = pt[batch_indices, labels]
        teacher_pred = torch.argmax(pt, dim=-1)
        teacher_correct = (teacher_pred == labels).float()
        student_label_conf = ps[batch_indices, labels]
        student_hardness = 1.0 - student_label_conf
        reliability = teacher_label_conf.pow(float(gamma))
        reliability = reliability * (0.5 + 0.5 * teacher_correct)
        if bool(use_student_hardness):
            reliability = reliability * (0.5 + 0.5 * student_hardness)
        min_gate_value = float(min_gate)
        gate = min_gate_value + (1.0 - min_gate_value) * reliability
        return gate.clamp(min_gate_value, 1.0).unsqueeze(1)


def _ensure_mask(
    mask: Optional[torch.Tensor], ref: torch.Tensor
) -> torch.Tensor:
    if mask is not None:
        return mask
    return torch.ones(ref.shape[0], ref.shape[1], device=ref.device, dtype=torch.long)


def _align_mask(mask: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    mask = mask.to(device=ref.device)
    if mask.shape[1] == ref.shape[1]:
        return mask
    if mask.shape[1] > ref.shape[1]:
        return mask[:, : ref.shape[1]]
    pad = ref.shape[1] - mask.shape[1]
    return F.pad(mask, (0, pad), value=0)


def masked_mse(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if student.shape[1] != teacher.shape[1]:
        min_len = min(student.shape[1], teacher.shape[1])
        student = student[:, :min_len]
        teacher = teacher[:, :min_len]
        if mask is not None:
            mask = mask[:, :min_len]
    mask = _align_mask(_ensure_mask(mask, student), student).float()
    mse = (student - teacher).pow(2).mean(dim=-1)
    denom = mask.sum().clamp_min(1.0)
    return (mse * mask).sum() / denom


def masked_norm_mse(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    student = F.layer_norm(student, student.shape[-1:])
    teacher = F.layer_norm(teacher, teacher.shape[-1:])
    return masked_mse(student, teacher, mask)


def masked_cosine_distance(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if student.shape[1] != teacher.shape[1]:
        min_len = min(student.shape[1], teacher.shape[1])
        student = student[:, :min_len]
        teacher = teacher[:, :min_len]
        if mask is not None:
            mask = mask[:, :min_len]
    mask = _align_mask(_ensure_mask(mask, student), student).float()
    distance = 1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1, eps=1e-8)
    denom = mask.sum().clamp_min(1.0)
    return (distance * mask).sum() / denom


def _align_time_and_mask(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if student.shape[1] != teacher.shape[1]:
        min_len = min(student.shape[1], teacher.shape[1])
        student = student[:, :min_len]
        teacher = teacher[:, :min_len]
        if mask is not None:
            mask = mask[:, :min_len]
    mask = _align_mask(_ensure_mask(mask, student), student).float()
    return student, teacher, mask


def masked_norm_mse_per_sample(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    student, teacher, mask = _align_time_and_mask(student, teacher, mask)
    student = F.layer_norm(student, student.shape[-1:])
    teacher = F.layer_norm(teacher, teacher.shape[-1:])
    mse = (student - teacher).pow(2).mean(dim=-1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (mse * mask).sum(dim=1) / denom


def masked_cosine_distance_per_sample(
    student: torch.Tensor, teacher: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    student, teacher, mask = _align_time_and_mask(student, teacher, mask)
    distance = 1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=-1, eps=1e-8)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (distance * mask).sum(dim=1) / denom


def _layer_mapping(
    student_states: Tuple[torch.Tensor, ...],
    teacher_states: Tuple[torch.Tensor, ...],
    distill_layers: str = "layerwise_12",
) -> List[Tuple[int, int]]:
    s_last = len(student_states) - 1
    t_last = len(teacher_states) - 1
    if s_last <= 0 or t_last <= 0:
        return []

    mode = str(distill_layers or "layerwise_12").strip().lower()
    if mode in {"layerwise_12", "layerwise"}:
        n = min(12, s_last, t_last)
        return list(zip(range(1, n + 1), range(1, n + 1)))

    n = min(s_last, t_last)
    return list(zip(range(1, n + 1), range(1, n + 1)))


def _layer_weights(mapping: List[Tuple[int, int]], weighting: str, device: torch.device) -> torch.Tensor:
    if not mapping:
        return torch.empty(0, device=device)
    mode = str(weighting or "uniform").strip().lower()
    weights: List[float] = []
    for s_idx, _ in mapping:
        layer_num = int(s_idx)
        if mode == "high_layer_focus":
            weight = 0.5 if layer_num <= 4 else 1.0 if layer_num <= 8 else 1.5
        elif mode == "mid_high_focus":
            weight = 0.3 if layer_num <= 4 else 1.0 if layer_num <= 8 else 2.0
        else:
            weight = 1.0
        weights.append(float(weight))
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return weight_tensor / weight_tensor.sum().clamp_min(1e-6)


def _feature_kd_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    feature_kd_type: str,
    feature_kd_alpha_cos: float,
) -> torch.Tensor:
    kd_type = str(feature_kd_type or "mse").strip().lower()
    if kd_type == "mse":
        return masked_mse(student, teacher, mask)
    if kd_type == "norm_mse":
        return masked_norm_mse(student, teacher, mask)
    if kd_type == "cosine":
        return masked_cosine_distance(student, teacher, mask)
    if kd_type == "norm_mse_cosine":
        return masked_norm_mse(student, teacher, mask) + float(feature_kd_alpha_cos) * masked_cosine_distance(
            student, teacher, mask
        )
    raise ValueError(
        "Unsupported feature_kd_type: "
        f"{feature_kd_type}. Supported: mse, norm_mse, cosine, norm_mse_cosine"
    )


def feature_kd_per_sample(
    student: torch.Tensor,
    teacher: torch.Tensor,
    mask: Optional[torch.Tensor],
    *,
    feature_kd_type: str,
    feature_kd_alpha_cos: float,
) -> torch.Tensor:
    kd_type = str(feature_kd_type or "mse").strip().lower()
    if kd_type == "mse":
        student, teacher, aligned_mask = _align_time_and_mask(student, teacher, mask)
        mse = (student - teacher).pow(2).mean(dim=-1)
        denom = aligned_mask.sum(dim=1).clamp_min(1.0)
        return (mse * aligned_mask).sum(dim=1) / denom
    if kd_type == "norm_mse":
        return masked_norm_mse_per_sample(student, teacher, mask)
    if kd_type == "cosine":
        return masked_cosine_distance_per_sample(student, teacher, mask)
    if kd_type == "norm_mse_cosine":
        return masked_norm_mse_per_sample(
            student, teacher, mask
        ) + float(feature_kd_alpha_cos) * masked_cosine_distance_per_sample(
            student, teacher, mask
        )
    raise ValueError(
        "Unsupported feature_kd_type: "
        f"{feature_kd_type}. Supported: mse, norm_mse, cosine, norm_mse_cosine"
    )


def multi_level_mse(
    student_states: Tuple[torch.Tensor, ...],
    teacher_states: Tuple[torch.Tensor, ...],
    mask: Optional[torch.Tensor],
    distill_layers: str = "layerwise_12",
    feature_kd_type: str = "norm_mse_cosine",
    feature_kd_alpha_cos: float = 0.5,
    distill_layer_weighting: str = "high_layer_focus",
) -> torch.Tensor:
    mapping = _layer_mapping(student_states, teacher_states, distill_layers=distill_layers)
    if not mapping:
        return torch.tensor(0.0, device=student_states[0].device)

    losses: List[torch.Tensor] = []
    for s_idx, t_idx in mapping:
        if s_idx >= len(student_states) or t_idx >= len(teacher_states):
            raise ValueError("Hidden states are missing required layers.")
        losses.append(
            _feature_kd_loss(
                student_states[s_idx],
                teacher_states[t_idx],
                mask,
                feature_kd_type=feature_kd_type,
                feature_kd_alpha_cos=feature_kd_alpha_cos,
            )
        )

    if not losses:
        return torch.tensor(0.0, device=student_states[0].device)
    weights = _layer_weights(mapping, distill_layer_weighting, losses[0].device)
    return (torch.stack(losses) * weights).sum()


def _align_dynamic_layer_weights(
    layer_weights_dynamic: torch.Tensor, num_layers: int
) -> torch.Tensor:
    weights = layer_weights_dynamic.float()
    if weights.dim() != 2:
        raise ValueError("layer_weights_dynamic must have shape [B, L].")
    if weights.shape[1] > num_layers:
        weights = weights[:, :num_layers]
    elif weights.shape[1] < num_layers:
        weights = F.pad(weights, (0, num_layers - weights.shape[1]), value=0.0)
    weights = weights.clamp_min(0.0)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return weights / denom


def dynamic_multi_level_kd(
    student_states: Tuple[torch.Tensor, ...],
    teacher_states: Tuple[torch.Tensor, ...],
    mask: Optional[torch.Tensor],
    layer_weights_dynamic: Optional[torch.Tensor] = None,
    logits_s: Optional[torch.Tensor] = None,
    logits_t: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    distill_layers: str = "layerwise_12",
    feature_kd_type: str = "norm_mse_cosine",
    feature_kd_alpha_cos: float = 0.5,
    distill_layer_weighting: str = "high_layer_focus",
    dynamic_kd_prior: str = "high_layer_focus",
    dynamic_kd_mix: float = 1.0,
    use_emotion_preserve_kd: bool = False,
    emotion_gate_min: float = 0.3,
    emotion_gate_gamma: float = 1.0,
    emotion_gate_use_student_hardness: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    mapping = _layer_mapping(student_states, teacher_states, distill_layers=distill_layers)
    if not mapping:
        zero = torch.tensor(0.0, device=student_states[0].device)
        one = torch.tensor(1.0, device=zero.device)
        return zero, {
            "loss_dyn_kd": zero,
            "layer_weights_mean": torch.empty(0, device=zero.device),
            "dynamic_kd_mix": torch.tensor(float(dynamic_kd_mix), device=zero.device),
            "emotion_gate_mean": one,
            "emotion_gate_min": one,
            "emotion_gate_max": one,
        }

    losses: List[torch.Tensor] = []
    for s_idx, t_idx in mapping:
        if s_idx >= len(student_states) or t_idx >= len(teacher_states):
            raise ValueError("Hidden states are missing required layers.")
        losses.append(
            feature_kd_per_sample(
                student_states[s_idx],
                teacher_states[t_idx],
                mask,
                feature_kd_type=feature_kd_type,
                feature_kd_alpha_cos=feature_kd_alpha_cos,
            )
        )
    loss_matrix = torch.stack(losses, dim=1)
    fixed_weights = _layer_weights(
        mapping, dynamic_kd_prior or distill_layer_weighting, loss_matrix.device
    )
    if layer_weights_dynamic is None:
        final_weights = fixed_weights.unsqueeze(0).expand_as(loss_matrix)
    else:
        dynamic_weights = _align_dynamic_layer_weights(
            layer_weights_dynamic.to(loss_matrix.device), loss_matrix.shape[1]
        ).to(dtype=loss_matrix.dtype)
        fixed_weights = fixed_weights.to(dtype=loss_matrix.dtype)
        mix = max(0.0, min(1.0, float(dynamic_kd_mix)))
        final_weights = (1.0 - mix) * fixed_weights.unsqueeze(0) + mix * dynamic_weights
        final_weights = final_weights / final_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    emotion_gate = torch.ones(
        loss_matrix.shape[0],
        1,
        device=loss_matrix.device,
        dtype=loss_matrix.dtype,
    )
    if (
        bool(use_emotion_preserve_kd)
        and logits_s is not None
        and logits_t is not None
        and labels is not None
    ):
        emotion_gate = emotion_preserve_gate(
            logits_s,
            logits_t,
            labels,
            min_gate=emotion_gate_min,
            gamma=emotion_gate_gamma,
            use_student_hardness=emotion_gate_use_student_hardness,
        ).to(device=loss_matrix.device, dtype=loss_matrix.dtype)
    loss_dyn_kd = (loss_matrix * final_weights * emotion_gate).sum(dim=1).mean()
    return loss_dyn_kd, {
        "loss_dyn_kd": loss_dyn_kd,
        "layer_weights_mean": final_weights.detach().mean(dim=0),
        "dynamic_kd_mix": torch.tensor(float(dynamic_kd_mix), device=loss_matrix.device),
        "emotion_gate_mean": emotion_gate.detach().mean(),
        "emotion_gate_min": emotion_gate.detach().min(),
        "emotion_gate_max": emotion_gate.detach().max(),
    }


def compute_adaptive_mlkd_loss(
    *,
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    student_states: Tuple[torch.Tensor, ...],
    teacher_states: Tuple[torch.Tensor, ...],
    labels: torch.Tensor,
    mask: Optional[torch.Tensor],
    temperature: float,
    lambda_ce: float,
    lambda_kl: float,
    lambda_mse: float,
    lambda_snr: float = 0.0,
    lambda_noise: float = 0.0,
    lambda_dyn_kd: float = 0.0,
    lambda_cond: float = 0.0,
    distill_layers: str = "layerwise_12",
    feature_kd_type: str = "norm_mse_cosine",
    feature_kd_alpha_cos: float = 0.5,
    distill_layer_weighting: str = "high_layer_focus",
    layer_weights_dynamic: Optional[torch.Tensor] = None,
    dynamic_kd_mix: float = 1.0,
    use_dynamic_kd: bool = False,
    dynamic_kd_prior: str = "high_layer_focus",
    use_emotion_preserve_kd: bool = False,
    emotion_gate_min: float = 0.3,
    emotion_gate_gamma: float = 1.0,
    emotion_gate_use_student_hardness: bool = True,
    snr_logits: Optional[torch.Tensor] = None,
    snr_labels: Optional[torch.Tensor] = None,
    noise_logits: Optional[torch.Tensor] = None,
    noise_labels: Optional[torch.Tensor] = None,
    adapter_reg_loss: Optional[torch.Tensor] = None,
    lambda_adapter_reg: float = 0.0,
) -> Dict[str, torch.Tensor]:
    loss_ce = F.cross_entropy(logits_s, labels)
    loss_kl = kd_kl_loss(logits_s, logits_t, temperature=temperature)
    loss_mse = multi_level_mse(
        student_states,
        teacher_states,
        mask,
        distill_layers=distill_layers,
        feature_kd_type=feature_kd_type,
        feature_kd_alpha_cos=feature_kd_alpha_cos,
        distill_layer_weighting=distill_layer_weighting,
    )

    loss_dyn_kd = torch.tensor(0.0, device=logits_s.device)
    layer_weights_mean: Optional[torch.Tensor] = None
    emotion_gate_mean = torch.tensor(1.0, device=logits_s.device)
    emotion_gate_min_value = torch.tensor(1.0, device=logits_s.device)
    emotion_gate_max_value = torch.tensor(1.0, device=logits_s.device)
    if bool(use_dynamic_kd) and float(lambda_dyn_kd) > 0.0:
        loss_dyn_kd, dyn_info = dynamic_multi_level_kd(
            student_states,
            teacher_states,
            mask,
            layer_weights_dynamic=layer_weights_dynamic,
            logits_s=logits_s,
            logits_t=logits_t,
            labels=labels,
            distill_layers=distill_layers,
            feature_kd_type=feature_kd_type,
            feature_kd_alpha_cos=feature_kd_alpha_cos,
            distill_layer_weighting=distill_layer_weighting,
            dynamic_kd_prior=dynamic_kd_prior,
            dynamic_kd_mix=dynamic_kd_mix,
            use_emotion_preserve_kd=use_emotion_preserve_kd,
            emotion_gate_min=emotion_gate_min,
            emotion_gate_gamma=emotion_gate_gamma,
            emotion_gate_use_student_hardness=emotion_gate_use_student_hardness,
        )
        layer_weights_mean = dyn_info.get("layer_weights_mean")
        emotion_gate_mean = dyn_info.get("emotion_gate_mean", emotion_gate_mean)
        emotion_gate_min_value = dyn_info.get("emotion_gate_min", emotion_gate_min_value)
        emotion_gate_max_value = dyn_info.get("emotion_gate_max", emotion_gate_max_value)

    loss_snr = torch.tensor(0.0, device=logits_s.device)
    if snr_logits is not None and snr_labels is not None:
        loss_snr = F.cross_entropy(snr_logits, snr_labels)

    loss_noise = torch.tensor(0.0, device=logits_s.device)
    if noise_logits is not None and noise_labels is not None:
        loss_noise = F.cross_entropy(noise_logits, noise_labels)
    loss_cond = loss_snr + loss_noise
    loss_adapter_reg = (
        adapter_reg_loss.to(device=logits_s.device, dtype=logits_s.dtype)
        if adapter_reg_loss is not None
        else torch.tensor(0.0, device=logits_s.device, dtype=logits_s.dtype)
    )

    total = (
        float(lambda_ce) * loss_ce
        + float(lambda_kl) * loss_kl
        + float(lambda_mse) * loss_mse
        + float(lambda_dyn_kd) * loss_dyn_kd
        + float(lambda_cond) * loss_cond
        + float(lambda_snr) * loss_snr
        + float(lambda_noise) * loss_noise
        + float(lambda_adapter_reg) * loss_adapter_reg
    )

    result = {
        "loss_ce": loss_ce,
        "loss_kl": loss_kl,
        "loss_mse": loss_mse,
        "loss_fixed_kd": loss_mse,
        "loss_dyn_kd": loss_dyn_kd,
        "loss_cond": loss_cond,
        "loss_snr": loss_snr,
        "loss_noise": loss_noise,
        "loss_adapter_reg": loss_adapter_reg,
        "dynamic_kd_mix": torch.tensor(float(dynamic_kd_mix), device=logits_s.device),
        "emotion_gate_mean": emotion_gate_mean,
        "emotion_gate_min": emotion_gate_min_value,
        "emotion_gate_max": emotion_gate_max_value,
        "total": total,
        # Backward-compatible names for existing training logs/callers.
        "LC": loss_ce,
        "LKL": loss_kl,
        "LMSE": loss_mse,
    }
    if layer_weights_mean is not None:
        result["layer_weights_mean"] = layer_weights_mean
    return result


def compute_mlkd_loss(
    logits_s: torch.Tensor,
    logits_t: torch.Tensor,
    student_states: Tuple[torch.Tensor, ...],
    teacher_states: Tuple[torch.Tensor, ...],
    labels: torch.Tensor,
    mask: Optional[torch.Tensor],
    alpha: float,
    temperature: float,
) -> Dict[str, torch.Tensor]:
    # Compatibility wrapper used by baseline paths.
    return compute_adaptive_mlkd_loss(
        logits_s=logits_s,
        logits_t=logits_t,
        student_states=student_states,
        teacher_states=teacher_states,
        labels=labels,
        mask=mask,
        temperature=temperature,
        lambda_ce=(1.0 - float(alpha)),
        lambda_kl=float(alpha),
        lambda_mse=1.0,
        lambda_snr=0.0,
        lambda_noise=0.0,
        distill_layers="layerwise_12",
        feature_kd_type="norm_mse_cosine",
        feature_kd_alpha_cos=0.5,
        distill_layer_weighting="high_layer_focus",
    )
