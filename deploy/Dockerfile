# The ExeaLM demo in a container. Build from the repository root:
#
#     docker build -f deploy/Dockerfile -t exealm-demo .
#     docker run --gpus all -p 127.0.0.1:8080:8080 -v /models:/models -v /data:/data \
#         -e EXEALM_API_KEY=... exealm-demo
#
# The model folder and the library file are mounted, not copied into the image (deploy/README.md says how to make
# them). The container listens on 0.0.0.0:8080 inside; publish it on 127.0.0.1 and put a reverse proxy with HTTPS in
# front.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app
RUN pip install --no-cache-dir "numpy>=1.24" "tqdm>=4.60" "tokenizers>=0.19" "safetensors>=0.4" "huggingface_hub>=0.23"
COPY pyproject.toml README.md ./
COPY exealm ./exealm
COPY experiments/library/index.py ./experiments/library/index.py
COPY deploy ./deploy
RUN pip install --no-cache-dir --no-deps -e .

ENV EXEALM_HOST=0.0.0.0 EXEALM_PORT=8080 EXEALM_DEVICE=cuda PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["bash", "deploy/run.sh"]
