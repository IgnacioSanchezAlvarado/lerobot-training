#!/usr/bin/env python3
# SageMaker processing entry point — merges multiple LeRobot datasets into one.
import os, sys, logging, subprocess

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def main():
    hf_token = os.environ.get("HF_TOKEN")
    source_str = os.environ.get("SM_SOURCE_DATASETS", "")
    merged = os.environ.get("SM_MERGED_DATASET", "")

    if not hf_token:
        log.error("HF_TOKEN not set"); sys.exit(1)
    sources = [d.strip() for d in source_str.split(",") if d.strip()]
    if len(sources) < 2:
        log.error(f"Need >=2 source datasets, got {len(sources)}"); sys.exit(1)
    if not merged:
        log.error("SM_MERGED_DATASET not set"); sys.exit(1)

    log.info(f"Merging {len(sources)} datasets -> {merged}")

    log.info("Installing lerobot...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git"
    ])

    repo_ids_str = "[" + ",".join(sources) + "]"
    cmd = [
        "lerobot-edit-dataset",
        f"--new_repo_id={merged}",
        "--operation.type=merge",
        f"--operation.repo_ids={repo_ids_str}",
        "--push_to_hub=true",
    ]
    log.info(f"Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)
    log.info(f"Done — merged dataset: {merged}")


if __name__ == "__main__":
    main()
