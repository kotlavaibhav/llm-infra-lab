# Training image. Built on an NVIDIA CUDA runtime base with PyTorch.
# Pin to a recent stable CUDA/PyTorch combo your cluster's drivers support.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /workspace

# System deps kept minimal.
RUN pip install --no-cache-dir \
    "transformers>=4.46" \
    "datasets>=3.0" \
    "pyyaml>=6.0" \
    "accelerate>=1.0"

COPY training/ /workspace/training/

# torchrun is the entrypoint; the K8s manifest supplies its arguments.
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["torchrun"]
