from __future__ import annotations

import argparse
import os

from src.runtime_env import configure_runtime_env

configure_runtime_env()

from src.training.trainers import train_student_mlkd, rerank_student_topk_checkpoints
from src.training.utils import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metadata_csv", type=str, default=None)
    parser.add_argument("--teacher_ckpt", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--fold_speaker",
        type=str,
        default=None,
        help="Required for split_mode=loso; ignored for split_mode=random.",
    )
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["fixed", "cosine", "plateau"],
        default=None,
    )
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--warmup-start-lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument(
        "--monitor",
        type=str,
        choices=["full_mean_UA", "proxy_mean_UA"],
        default=None,
    )
    parser.add_argument("--full-val-every", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument(
        "--use-raw-condition-estimator",
        dest="use_raw_condition_estimator",
        action="store_true",
    )
    parser.add_argument(
        "--no-use-raw-condition-estimator",
        dest="use_raw_condition_estimator",
        action="store_false",
    )
    parser.set_defaults(use_raw_condition_estimator=None)
    parser.add_argument("--raw-condition-dim", type=int, default=None)
    parser.add_argument(
        "--raw-condition-layers",
        type=str,
        default=None,
        help="Comma-separated WavLM hidden layers for RawConditionEstimator, e.g. 0,1,2 or last.",
    )
    parser.add_argument(
        "--use-condition-film",
        dest="use_condition_film",
        action="store_true",
        help="Use cond_feat to FiLM-modulate pooled SER features before classification.",
    )
    parser.add_argument(
        "--no-use-condition-film",
        dest="use_condition_film",
        action="store_false",
    )
    parser.set_defaults(use_condition_film=None)
    parser.add_argument("--lambda-dyn-kd", type=float, default=None)
    parser.add_argument("--lambda-cond", type=float, default=None)
    parser.add_argument("--use-aux-snr", dest="use_aux_snr", action="store_true")
    parser.add_argument("--no-use-aux-snr", dest="use_aux_snr", action="store_false")
    parser.add_argument("--use-aux-noise", dest="use_aux_noise", action="store_true")
    parser.add_argument("--no-use-aux-noise", dest="use_aux_noise", action="store_false")
    parser.set_defaults(use_aux_snr=None, use_aux_noise=None)
    parser.add_argument(
        "--use-layer-aware-nc-adapter",
        dest="use_layer_aware_nc_adapter",
        action="store_true",
    )
    parser.add_argument(
        "--no-use-layer-aware-nc-adapter",
        dest="use_layer_aware_nc_adapter",
        action="store_false",
    )
    parser.set_defaults(use_layer_aware_nc_adapter=None)
    parser.add_argument("--nc-adapter-layers", type=str, default=None)
    parser.add_argument("--nc-adapter-bottleneck", type=int, default=None)
    parser.add_argument("--nc-adapter-residual-scale", type=float, default=None)
    parser.add_argument("--nc-adapter-dropout", type=float, default=None)
    parser.add_argument("--nc-adapter-fusion-temperature", type=float, default=None)
    parser.add_argument("--lambda-adapter-reg", type=float, default=None)
    parser.add_argument(
        "--use-clean-noisy-supcon",
        dest="use_clean_noisy_supcon",
        action="store_true",
    )
    parser.add_argument(
        "--no-use-clean-noisy-supcon",
        dest="use_clean_noisy_supcon",
        action="store_false",
    )
    parser.set_defaults(use_clean_noisy_supcon=None)
    parser.add_argument("--lambda-supcon", type=float, default=None)
    parser.add_argument("--supcon-temperature", type=float, default=None)
    parser.add_argument("--supcon-dim", type=int, default=None)
    parser.add_argument("--supcon-warmup-epochs", type=int, default=None)
    parser.add_argument("--supcon-ramp-epochs", type=int, default=None)
    parser.add_argument(
        "--include-student-student-supcon",
        dest="include_student_student_supcon",
        action="store_true",
    )
    parser.add_argument(
        "--no-include-student-student-supcon",
        dest="include_student_student_supcon",
        action="store_false",
    )
    parser.add_argument(
        "--include-teacher-teacher-supcon",
        dest="include_teacher_teacher_supcon",
        action="store_true",
    )
    parser.add_argument(
        "--no-include-teacher-teacher-supcon",
        dest="include_teacher_teacher_supcon",
        action="store_false",
    )
    parser.set_defaults(
        include_student_student_supcon=None,
        include_teacher_teacher_supcon=None,
    )
    parser.add_argument(
        "--dynamic-kd-prior",
        type=str,
        choices=["uniform", "high_layer_focus", "mid_high_focus"],
        default=None,
    )
    parser.add_argument("--dynamic-kd-warmup-epochs", type=int, default=None)
    parser.add_argument("--dynamic-kd-transition-epochs", type=int, default=None)
    parser.add_argument("--dynamic-kd-temperature", type=float, default=None)
    parser.add_argument("--dynamic-kd-max-mix", type=float, default=None)
    parser.add_argument(
        "--use-emotion-preserve-kd",
        dest="use_emotion_preserve_kd",
        action="store_true",
    )
    parser.add_argument(
        "--no-use-emotion-preserve-kd",
        dest="use_emotion_preserve_kd",
        action="store_false",
    )
    parser.set_defaults(use_emotion_preserve_kd=None)
    parser.add_argument("--emotion-gate-min", type=float, default=None)
    parser.add_argument("--emotion-gate-gamma", type=float, default=None)
    parser.add_argument(
        "--emotion-gate-use-student-hardness",
        dest="emotion_gate_use_student_hardness",
        action="store_true",
    )
    parser.add_argument(
        "--no-emotion-gate-use-student-hardness",
        dest="emotion_gate_use_student_hardness",
        action="store_false",
    )
    parser.set_defaults(emotion_gate_use_student_hardness=None)
    parser.add_argument("--raw-condition-detach", dest="raw_condition_detach", action="store_true")
    parser.add_argument(
        "--no-raw-condition-detach", dest="raw_condition_detach", action="store_false"
    )
    parser.set_defaults(raw_condition_detach=None)
    parser.add_argument(
        "--loss-schedule",
        type=str,
        choices=["fixed", "staged"],
        default=None,
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--save-best-full", dest="save_best_full", action="store_true")
    parser.add_argument("--no-save-best-full", dest="save_best_full", action="store_false")
    parser.add_argument("--save-best-proxy", dest="save_best_proxy", action="store_true")
    parser.add_argument("--no-save-best-proxy", dest="save_best_proxy", action="store_false")
    parser.set_defaults(save_best_full=None, save_best_proxy=None)
    parser.add_argument("--rerank_topk_only", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    if "model" not in config:
        config["model"] = {}

    if "training" not in config:
        config["training"] = {}
    if "loss" not in config:
        config["loss"] = {}
    if "student_val" not in config:
        config["student_val"] = {}

    max_epochs = args.max_epochs if args.max_epochs is not None else args.num_epochs
    if max_epochs is not None:
        config["training"]["epochs"] = int(max_epochs)
    if args.batch_size is not None:
        config["training"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        config["training"]["lr"] = float(args.lr)
    if args.scheduler is not None:
        config["training"]["scheduler"] = str(args.scheduler)
    if args.warmup_epochs is not None:
        config["training"]["warmup_epochs"] = int(args.warmup_epochs)
    if args.warmup_start_lr is not None:
        config["training"]["warmup_start_lr"] = float(args.warmup_start_lr)
    if args.min_lr is not None:
        config["training"]["min_lr"] = float(args.min_lr)
    if args.early_stop_patience is not None:
        config["training"]["early_stop_patience"] = int(args.early_stop_patience)
        config["training"]["early_stopping"] = int(args.early_stop_patience)
    if args.monitor is not None:
        config["training"]["monitor"] = str(args.monitor)
    if args.grad_clip is not None:
        config["training"]["grad_clip"] = float(args.grad_clip)
    if args.use_raw_condition_estimator is not None:
        config["model"]["use_raw_condition_estimator"] = bool(
            args.use_raw_condition_estimator
        )
    if args.raw_condition_dim is not None:
        config["model"]["raw_condition_dim"] = int(args.raw_condition_dim)
    if args.raw_condition_layers is not None:
        config["model"]["raw_condition_layers"] = [
            int(item.strip()) if item.strip().lower() != "last" else "last"
            for item in str(args.raw_condition_layers).split(",")
            if item.strip()
        ]
    if args.use_condition_film is not None:
        config["model"]["use_condition_film"] = bool(args.use_condition_film)
    if args.use_aux_snr is not None:
        config["model"]["use_aux_snr"] = bool(args.use_aux_snr)
    if args.use_aux_noise is not None:
        config["model"]["use_aux_noise"] = bool(args.use_aux_noise)
    if args.dynamic_kd_prior is not None:
        config["model"]["dynamic_kd_prior"] = str(args.dynamic_kd_prior)
        config["loss"]["dynamic_kd_prior"] = str(args.dynamic_kd_prior)
    if args.dynamic_kd_warmup_epochs is not None:
        config["model"]["dynamic_kd_warmup_epochs"] = int(args.dynamic_kd_warmup_epochs)
    if args.dynamic_kd_transition_epochs is not None:
        config["model"]["dynamic_kd_transition_epochs"] = int(
            args.dynamic_kd_transition_epochs
        )
    if args.dynamic_kd_temperature is not None:
        config["model"]["dynamic_kd_temperature"] = float(args.dynamic_kd_temperature)
    if args.dynamic_kd_max_mix is not None:
        config["model"]["dynamic_kd_max_mix"] = float(args.dynamic_kd_max_mix)
    if args.use_emotion_preserve_kd is not None:
        config["model"]["use_emotion_preserve_kd"] = bool(args.use_emotion_preserve_kd)
    if args.emotion_gate_min is not None:
        config["model"]["emotion_gate_min"] = float(args.emotion_gate_min)
    if args.emotion_gate_gamma is not None:
        config["model"]["emotion_gate_gamma"] = float(args.emotion_gate_gamma)
    if args.emotion_gate_use_student_hardness is not None:
        config["model"]["emotion_gate_use_student_hardness"] = bool(
            args.emotion_gate_use_student_hardness
        )
    if args.raw_condition_detach is not None:
        config["model"]["raw_condition_detach"] = bool(args.raw_condition_detach)
    if args.lambda_dyn_kd is not None:
        config["loss"]["lambda_dyn_kd"] = float(args.lambda_dyn_kd)
    if args.lambda_cond is not None:
        config["loss"]["lambda_cond"] = float(args.lambda_cond)
    if args.use_layer_aware_nc_adapter is not None:
        config["model"]["use_layer_aware_nc_adapter"] = bool(
            args.use_layer_aware_nc_adapter
        )
    if args.nc_adapter_layers is not None:
        config["model"]["nc_adapter_layers"] = str(args.nc_adapter_layers)
    if args.nc_adapter_bottleneck is not None:
        config["model"]["nc_adapter_bottleneck"] = int(args.nc_adapter_bottleneck)
    if args.nc_adapter_residual_scale is not None:
        config["model"]["nc_adapter_residual_scale"] = float(
            args.nc_adapter_residual_scale
        )
    if args.nc_adapter_dropout is not None:
        config["model"]["nc_adapter_dropout"] = float(args.nc_adapter_dropout)
    if args.nc_adapter_fusion_temperature is not None:
        config["model"]["nc_adapter_fusion_temperature"] = float(
            args.nc_adapter_fusion_temperature
        )
    if args.lambda_adapter_reg is not None:
        config["loss"]["lambda_adapter_reg"] = float(args.lambda_adapter_reg)
    if args.use_clean_noisy_supcon is not None:
        config["loss"]["use_clean_noisy_supcon"] = bool(args.use_clean_noisy_supcon)
    if args.lambda_supcon is not None:
        config["loss"]["lambda_supcon"] = float(args.lambda_supcon)
    if args.supcon_temperature is not None:
        config["loss"]["supcon_temperature"] = float(args.supcon_temperature)
    if args.supcon_dim is not None:
        config["loss"]["supcon_dim"] = int(args.supcon_dim)
    if args.supcon_warmup_epochs is not None:
        config["loss"]["supcon_warmup_epochs"] = int(args.supcon_warmup_epochs)
    if args.supcon_ramp_epochs is not None:
        config["loss"]["supcon_ramp_epochs"] = int(args.supcon_ramp_epochs)
    if args.include_student_student_supcon is not None:
        config["loss"]["include_student_student_supcon"] = bool(
            args.include_student_student_supcon
        )
    if args.include_teacher_teacher_supcon is not None:
        config["loss"]["include_teacher_teacher_supcon"] = bool(
            args.include_teacher_teacher_supcon
        )

    if args.loss_schedule is not None:
        config["loss"]["schedule"] = str(args.loss_schedule)

    if args.full_val_every is not None:
        config["student_val"]["full_eval_every"] = int(args.full_val_every)
    if args.save_best_full is not None:
        config["training"]["save_best_full"] = bool(args.save_best_full)
    if args.save_best_proxy is not None:
        config["training"]["save_best_proxy"] = bool(args.save_best_proxy)

    resume_spec = args.resume if args.resume is not None else args.resume_ckpt

    metadata_csv = args.metadata_csv or config["paths"]["metadata_csv"]
    output_dir = args.output_dir

    os.makedirs(output_dir, exist_ok=True)

    if args.rerank_topk_only:
        ckpt_path = rerank_student_topk_checkpoints(
            metadata_csv=metadata_csv,
            teacher_ckpt=args.teacher_ckpt,
            output_dir=output_dir,
            fold_speaker=args.fold_speaker,
            config=config,
            batch_size=args.batch_size,
        )
    else:
        ckpt_path = train_student_mlkd(
            metadata_csv=metadata_csv,
            teacher_ckpt=args.teacher_ckpt,
            output_dir=output_dir,
            fold_speaker=args.fold_speaker,
            config=config,
            epochs=max_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            resume_ckpt=resume_spec,
        )
    print(f"Best student checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
