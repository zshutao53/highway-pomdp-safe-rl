FROM python:3.11-slim

# Prevent python from buffering stdout/stderr and writing pyc files
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    DISPLAY=:99 \
    USE_XVFB=1

# Install required system packages for compilation, rendering, and video recording
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    xvfb \
    libgl1 \
    libglib2.0-0 \
    libosmesa6 \
    libglx-mesa0 \
    curl \
    htop \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip and install PyTorch (CPU-only by default to skip ~2.7GB CUDA wheels)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} torch torchvision torchaudio

# Install remaining core dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy HighwayEnv source and install in editable mode
COPY HighwayEnv /app/HighwayEnv
RUN pip install --no-cache-dir -e /app/HighwayEnv

# Copy entrypoint script
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# Create workspace directory
WORKDIR /app/workspace

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

# Default command starts a bash shell
CMD ["/bin/bash"]
