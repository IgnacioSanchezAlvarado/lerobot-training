FROM huggingface/lerobot-gpu:latest

# SageMaker runs containers as root — switch from user_lerobot
USER root

# Install SageMaker training toolkit into the existing venv
RUN uv pip install --python /lerobot/.venv/bin/python --no-cache sagemaker-training

# Ensure the venv Python is on PATH for SageMaker
ENV PATH="/lerobot/.venv/bin:$PATH"

# Redirect all caches to /tmp (always writable in SageMaker)
ENV HF_HOME="/tmp/hf_cache" \
    HF_LEROBOT_HOME="/tmp/hf_cache/lerobot" \
    XDG_CACHE_HOME="/tmp/.cache" \
    TORCH_HOME="/tmp/.cache/torch" \
    TRITON_CACHE_DIR="/tmp/.cache/triton" \
    HF_HUB_DISABLE_XET="1"

# Set default training script name
ENV SAGEMAKER_PROGRAM="train.py"

# Override the base image entrypoint so SageMaker toolkit controls execution
ENTRYPOINT []
