# Serving image. vLLM ships an official image; we extend it only to add the
# benchmark deps so the same image can both serve and self-benchmark.
FROM vllm/vllm-openai:latest

RUN pip install --no-cache-dir matplotlib

COPY serving/ /workspace/serving/
WORKDIR /workspace

# Default entrypoint stays vLLM's OpenAI server (inherited from base image).
# Override `command` in K8s to run serving/benchmark.py instead.
