#!/usr/bin/env python3
# SageMaker training entry point for LeRobot model training

import os
import shutil
import sys
import json
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def get_env_bool(key, default=False):
    """Parse boolean from environment variable."""
    value = os.environ.get(key, str(default)).lower()
    return value in ("true", "1", "yes")


def copy_model_to_sagemaker(lerobot_output_dir, sagemaker_model_dir):
    """Copy final trained model to SageMaker's output directory."""
    checkpoints_dir = os.path.join(lerobot_output_dir, "checkpoints")
    last_checkpoint = os.path.join(checkpoints_dir, "last")

    if os.path.islink(last_checkpoint):
        resolved = os.readlink(last_checkpoint)
        if not os.path.isabs(resolved):
            resolved = os.path.join(checkpoints_dir, resolved)
        last_checkpoint = resolved

    pretrained_model_dir = os.path.join(last_checkpoint, "pretrained_model")

    if not os.path.isdir(pretrained_model_dir):
        logger.warning(f"pretrained_model not found, using checkpoint root instead")
        pretrained_model_dir = last_checkpoint

    if not os.path.isdir(pretrained_model_dir):
        logger.error(f"No model files found at {pretrained_model_dir}, model will not be available")
        return

    logger.info(f"Copying model from {pretrained_model_dir} to {sagemaker_model_dir}")
    shutil.copytree(pretrained_model_dir, sagemaker_model_dir, dirs_exist_ok=True)
    logger.info("Model copy complete")


def main():
    """Build training arguments and launch LeRobot training."""
    logger.info("=== SageMaker LeRobot Training ===")

    if not os.environ.get("HF_TOKEN"):
        logger.error("HF_TOKEN not set, pass it via Estimator environment parameter")
        sys.exit(1)

    dataset_repo_id = os.environ.get("SM_DATASET_REPO_ID", "")
    policy_repo_id = os.environ.get("SM_POLICY_REPO_ID", "")
    batch_size = int(os.environ.get("SM_BATCH_SIZE", "8"))
    training_steps = int(os.environ.get("SM_TRAINING_STEPS", "20000"))
    save_freq = int(os.environ.get("SM_SAVE_FREQ", "5000"))
    gradient_checkpointing = get_env_bool("SM_GRADIENT_CHECKPOINTING", False)
    wandb_enable = get_env_bool("SM_WANDB_ENABLE", True)

    model_key = os.environ.get("SM_MODEL_KEY", "smolvla")
    pretrained_path = os.environ.get("SM_PRETRAINED_PATH", "lerobot/smolvla_base")
    model_mode = os.environ.get("SM_MODEL_MODE", "finetune")
    extra_args_json = os.environ.get("SM_EXTRA_ARGS", "[]")

    if not dataset_repo_id:
        logger.error("SM_DATASET_REPO_ID is required, set it via Estimator environment parameter")
        sys.exit(1)

    if not policy_repo_id:
        logger.error("SM_POLICY_REPO_ID is required, set it via Estimator environment parameter")
        sys.exit(1)

    try:
        extra_args = json.loads(extra_args_json)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse SM_EXTRA_ARGS: {e}")
        logger.error(f"SM_EXTRA_ARGS value: {extra_args_json}")
        sys.exit(1)

    logger.info(f"Dataset: {dataset_repo_id}, Policy: {policy_repo_id}, Model: {model_key} ({model_mode}), Steps: {training_steps}")
    if pretrained_path:
        logger.info(f"Pretrained: {pretrained_path}")
    lerobot_output_dir = "/tmp/lerobot_output"
    sagemaker_model_dir = "/opt/ml/model"

    args = [
        "lerobot-train",
        f"--dataset.repo_id={dataset_repo_id}",
        f"--batch_size={batch_size}",
        f"--steps={training_steps}",
        f"--output_dir={lerobot_output_dir}",
        f"--job_name={model_key}_training",
        "--policy.device=cuda",
        f"--policy.repo_id={policy_repo_id}",
        f"--save_freq={save_freq}",
        "--log_freq=100",
        f"--wandb.enable={str(wandb_enable).lower()}",
        f"--policy.type={model_key}",
    ]
    if model_mode == "finetune":
        if not pretrained_path:
            logger.error("SM_PRETRAINED_PATH is required for finetune mode"); sys.exit(1)
        if model_key == "groot":
            args.append(f"--policy.base_model_path={pretrained_path}")
        else:
            args.append(f"--policy.pretrained_path={pretrained_path}")

    if gradient_checkpointing and not any("gradient_checkpointing" in a for a in extra_args):
        args.append("--policy.gradient_checkpointing=true")

    args.extend(extra_args)
    sys.argv = args

    logger.info(f"Launching LeRobot training with args: {' '.join(args[1:])}")
    logger.info("=" * 60)

    try:
        from lerobot.scripts.lerobot_train import main as lerobot_main
        lerobot_main()
        logger.info("Training completed successfully!")
        copy_model_to_sagemaker(lerobot_output_dir, sagemaker_model_dir)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
