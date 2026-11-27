# Environment

The local machine is a MacBook Pro with an Apple M4 chip and 16 GB of unified memory. PyTorch is the primary framework. Local training on the Mac uses MLX.

The project uses uv for dependencies and MLflow for experiment tracking.

Google Colab is the single-GPU training environment. Select an NVIDIA A100 when available. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

For the first distributed training experiment, use PyTorch DistributedDataParallel on a single Google Cloud Compute Engine VM with two NVIDIA L4 GPUs (`g2-standard-24`). Amazon EC2 is an alternative. [Google Cloud GPU configurations](https://docs.cloud.google.com/compute/docs/gpus/)

Before a distributed run, check the GPU quota and confirm PyTorch sees both devices. Before a long run, add periodic checkpoints on persistent storage. The current trainer saves only the final model weights. [Google Cloud quotas](https://docs.cloud.google.com/compute/resource-usage) · [PyTorch distributed training](https://docs.pytorch.org/docs/stable/elastic/run.html)
