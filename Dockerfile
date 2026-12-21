# FLUX.3 Image Klein (step-distilled + base) Runpod Serverless worker.
# Weights baked in: bf16 transformers for both checkpoints, shared bf16 Qwen3-VL-4B
# text encoder and FLUX.2 VAE. The prompt upsampler is not included; prompts are
# passed verbatim.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ARG DIFFUSERS_COMMIT=64e6f041ea6a5927fe0ad9655cdbd189585af8c8
RUN pip install --break-system-packages --no-cache-dir \
      "runpod==2.5.0" \
      "transformers==5.27.1" \
      "accelerate>=0.31.0" \
      "safetensors>=0.8.0" \
      "huggingface-hub>=1.32.0,<3.0" \
      "peft>=0.17.0" \
      torchvision Pillow numpy regex requests filelock importlib_metadata tqdm torchsde sentencepiece protobuf \
    && pip install --break-system-packages --no-cache-dir --no-deps \
      "git+https://github.com/huggingface/diffusers.git@${DIFFUSERS_COMMIT}"

# FLUX.3 Image Klein weights, diffusers layout, ungated mirrors of the official packages.
ARG HF_BASE=https://huggingface.co/ml-resources/flux-3-image-klein/resolve/main
ARG HF_BASE_BASE=https://huggingface.co/ml-resources/flux-3-image-klein-base/resolve/main
RUN set -e; mkdir -p /opt/models/flux3/transformer /opt/models/flux3/text_encoder /opt/models/flux3/vae \
      /opt/models/flux3-base/transformer \
    && cd /opt/models/flux3 \
    && for f in config.json modular_model_index.json LICENSE.md NOTICE.md \
                transformer/config.json \
                text_encoder/LICENSE text_encoder/README.md text_encoder/chat_template.json \
                text_encoder/config.json text_encoder/generation_config.json \
                text_encoder/model.safetensors.index.json text_encoder/preprocessor_config.json \
                text_encoder/video_preprocessor_config.json text_encoder/merges.txt \
                text_encoder/tokenizer.json text_encoder/tokenizer_config.json text_encoder/vocab.json \
                vae/config.json; do \
        curl -fsSL --retry 5 --retry-delay 3 -o "$f" "$HF_BASE/$f"; \
      done \
    && curl -fsSL --retry 5 --retry-delay 3 -o model.safetensors "$HF_BASE/model.safetensors" \
    && curl -fsSL --retry 5 --retry-delay 3 -o text_encoder/model-00001-of-00002.safetensors "$HF_BASE/text_encoder/model-00001-of-00002.safetensors" \
    && curl -fsSL --retry 5 --retry-delay 3 -o text_encoder/model-00002-of-00002.safetensors "$HF_BASE/text_encoder/model-00002-of-00002.safetensors" \
    && curl -fsSL --retry 5 --retry-delay 3 -o vae/diffusion_pytorch_model.safetensors "$HF_BASE/vae/diffusion_pytorch_model.safetensors" \
    && cd /opt/models/flux3-base \
    && for f in config.json modular_model_index.json LICENSE.md NOTICE.md transformer/config.json; do \
        curl -fsSL --retry 5 --retry-delay 3 -o "$f" "$HF_BASE_BASE/$f"; \
      done \
    && curl -fsSL --retry 5 --retry-delay 3 -o model.safetensors "$HF_BASE_BASE/model.safetensors" \
    && printf '%s\n' \
       "c3e9813cdd049c831c836b2e9db61150e49a93fc1a4c63b256494642fee0bd7c  /opt/models/flux3/model.safetensors" \
       "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9  /opt/models/flux3/text_encoder/model-00001-of-00002.safetensors" \
       "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6  /opt/models/flux3/text_encoder/model-00002-of-00002.safetensors" \
       "d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5  /opt/models/flux3/vae/diffusion_pytorch_model.safetensors" \
       "5c921759dc03663dbb67df11d8e3d317d2d5b893b31b969c95dc77ebf861b19c  /opt/models/flux3-base/model.safetensors" \
       | sha256sum -c -

COPY handler.py /opt/handler.py

ENV FLUX3_DIR=/opt/models/flux3 \
    FLUX3_BASE_DIR=/opt/models/flux3-base \
    FLUX3_LORA_CACHE=/tmp/flux3_loras \
    HF_HOME=/tmp/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "/opt/handler.py"]
