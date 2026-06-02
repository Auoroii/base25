from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import WavLMConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.ser_models import WavLMSERStudent


def main() -> None:
    torch.manual_seed(7)
    config = WavLMConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        feat_proj_dropout=0.0,
        layerdrop=0.0,
        classifier_proj_size=32,
    )
    model = WavLMSERStudent(
        config=config,
        num_classes=4,
        model_args={
            "use_raw_condition_estimator": True,
            "raw_condition_dim": 16,
            "raw_condition_layers": "last",
            "use_aux_snr": True,
            "use_aux_noise": True,
            "num_snr_classes": 3,
            "num_noise_classes": 2,
            "dynamic_kd_num_layers": 4,
            "use_layer_aware_nc_adapter": True,
            "nc_adapter_layers": "1,2,4",
            "nc_adapter_bottleneck": 8,
            "nc_adapter_residual_scale": 1.0,
            "nc_adapter_dropout": 0.0,
            "nc_adapter_fusion_temperature": 1.0,
        },
    )
    model.train()

    wav = torch.randn(2, 4000)
    attention_mask = torch.ones_like(wav, dtype=torch.long)
    out = model(wav, attention_mask=attention_mask)

    required_keys = {
        "logits",
        "hidden_states_for_kd",
        "nc_adapter_layer_weights",
        "nc_adapter_reg_loss",
    }
    missing = required_keys.difference(out)
    if missing:
        raise AssertionError(f"Missing LA-NCERA output keys: {sorted(missing)}")
    if out["logits"].shape != (2, 4):
        raise AssertionError(f"Unexpected logits shape: {tuple(out['logits'].shape)}")
    if out["nc_adapter_layer_weights"].shape != (2, 3):
        raise AssertionError(
            "Unexpected nc_adapter_layer_weights shape: "
            f"{tuple(out['nc_adapter_layer_weights'].shape)}"
        )
    if len(out["hidden_states_for_kd"]) != len(out["hidden_states"]):
        raise AssertionError("hidden_states_for_kd length must match hidden_states.")

    loss = out["logits"].mean() + out["nc_adapter_reg_loss"]
    loss.backward()
    grad_ok = any(
        param.grad is not None and torch.isfinite(param.grad).all()
        for param in model.parameters()
        if param.requires_grad
    )
    if not grad_ok:
        raise AssertionError("Backward did not produce finite gradients.")
    print("LA-NCERA smoke test passed.")


if __name__ == "__main__":
    main()
