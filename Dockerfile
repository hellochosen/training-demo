# Reuse your existing MiniMind training image (PyTorch 2.8 + CUDA 12.8).
FROM minimind-train:torch2.8-cu128

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/nvme/yedc/training-demo/src

WORKDIR /nvme/yedc/training-demo

# Only install extras not already in minimind-train (deepspeed etc.).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    || pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple \
       --trusted-host mirrors.aliyun.com -r requirements.txt

COPY . .

CMD ["bash"]
