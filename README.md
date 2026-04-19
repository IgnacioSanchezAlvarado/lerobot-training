# LeRobot Training on Amazon SageMaker

Train [LeRobot](https://github.com/huggingface/lerobot) robotics models on Amazon SageMaker with a single notebook.

Supports 9 models: **SmolVLA**, **xVLA**, **Pi0**, **Pi0-FAST**, **GR00T-N1**, **ACT**, **Diffusion**, **TD-MPC**, **VQ-BeT** — covering both VLA fine-tuning and training from scratch.

## How It Works

1. A custom container (based on `huggingface/lerobot-gpu:latest`) has all dependencies pre-installed
2. You configure your model, dataset, and hyperparameters in a Jupyter notebook
3. SageMaker launches a managed GPU instance, runs training, and auto-terminates
4. The trained model is pushed to HuggingFace Hub and saved to S3

```mermaid
flowchart LR
    subgraph Local
        A[Build Container] --> B[Push to ECR]
    end
    subgraph AWS["AWS Cloud"]
        C[SageMaker Notebook] --> D[Training Job]
        D --> E[Save to S3]
    end
    B --> D
    F[HuggingFace Hub] --> D
    D --> F
    F --> G[Robot Inference]
```

## Project Structure

```
lerobot-training/
├── build_and_push.sh                 # Build and push Docker image to ECR
├── docker/
│   └── Dockerfile                    # Custom SageMaker training container
├── scripts/
│   ├── train.py                      # SageMaker training entry point
│   ├── merge_datasets.py             # Combine multiple datasets (optional)
│   └── requirements.txt              # Python dependencies
└── notebook/
    └── lerobot_training.ipynb        # Training notebook
```

## Quick Start

### Prerequisites

- AWS account with SageMaker permissions, [HuggingFace token](https://huggingface.co/settings/tokens) with write access
- Docker installed locally, AWS CLI configured

### 1. Build and Push Container

```bash
./build_and_push.sh
```

Builds the Docker image and pushes it to Amazon ECR. Takes 10-15 minutes on first build.

### 2. Open the Notebook

Open `notebook/lerobot_training.ipynb` in SageMaker Studio or a SageMaker Notebook Instance.

Edit the configuration cell with your settings:
- Model name (e.g., `smolvla`, `pi0`, `act`)
- Dataset repo ID (e.g., `your-username/my-robot-dataset`)
- HuggingFace username and token
- Training hyperparameters (batch size, steps, etc.)

### 3. Run Training

Execute the notebook cells. Training runs on a managed GPU instance — no SSH needed.

Progress is logged to CloudWatch and optionally to Weights & Biases. The trained model is pushed to HuggingFace Hub and saved to S3 when complete.

## Supported Models

| Model | Type | Mode | Language Conditioned | Default Instance |
|-------|------|------|---------------------|------------------|
| SmolVLA | Vision-Language-Action | Fine-tune | Yes | ml.g5.2xlarge (A10G 24GB) |
| xVLA | Vision-Language-Action | Fine-tune | Yes | ml.g5.2xlarge (A10G 24GB) |
| Pi0 | Vision-Language-Action | Fine-tune | Yes | ml.g6e.xlarge (L40S 48GB) |
| Pi0-FAST | Vision-Language-Action | Fine-tune | Yes | ml.g6e.xlarge (L40S 48GB) |
| GR00T-N1 | Vision-Language-Action | Fine-tune | Yes | ml.g6e.xlarge (L40S 48GB) |
| ACT | Behavior Cloning | Train from scratch | No | ml.g5.xlarge (A10G 24GB) |
| Diffusion | Diffusion Policy | Train from scratch | No | ml.g5.2xlarge (A10G 24GB) |
| TD-MPC | Model Predictive Control | Train from scratch | No | ml.g5.xlarge (A10G 24GB) |
| VQ-BeT | Behavior Transformer | Train from scratch | No | ml.g5.xlarge (A10G 24GB) |
## Cost Estimates

| Instance Type | On-Demand ($/hr) | Spot ($/hr) |
|---------------|------------------|-------------|
| ml.g5.xlarge | $1.41 | ~$0.42 |
| ml.g5.2xlarge | $1.52 | ~$0.46 |
| ml.g6e.xlarge | $2.61 | ~$0.78 |

*Spot instances save ~70%. Typical SmolVLA fine-tuning (20k steps, 2hr on ml.g5.2xlarge spot) costs ~$1-2.*
## Troubleshooting

- **Out of Memory:** Enable `gradient_checkpointing = True` or reduce batch size
- **Container not found:** Run `./build_and_push.sh`
- **Training fails:** Check CloudWatch logs; verify dataset format and HuggingFace token
