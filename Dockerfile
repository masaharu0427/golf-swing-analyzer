# Hugging Face Spaces (Docker SDK) image for the golf swing analysis NiceGUI app.
FROM python:3.12-slim

# OpenCV / MediaPipe need these shared libraries in a slim Linux container.
# fonts-noto-cjk draws Japanese labels on the exported images and videos.
# FFmpeg itself comes from the imageio-ffmpeg wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs the container as user 1000.
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/app \
    && chown user:user /home/user/app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GOLF_MODEL_DIR=/home/user/models \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user --upgrade pip \
    && pip install --user -r requirements.txt

COPY --chown=user . .
# Fetch the pose model at build time so the first analysis starts quickly.
# If the download fails during the build, the app downloads it on first use instead.
RUN python -c "from core import ensure_model; print(ensure_model())" \
    || echo "The pose model will be downloaded on first use."

EXPOSE 7860
CMD ["python", "app.py"]
