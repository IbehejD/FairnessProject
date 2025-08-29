# syntax=docker/dockerfile:1

FROM python:3.10-slim

# Install build tools and C dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    git \
    python3-setuptools \
    python3-wheel \
    && rm -rf /var/lib/apt/lists/*

# Set workdir
WORKDIR /workspace

# Copy requirements if present
COPY requirements.txt ./
RUN pip install --upgrade pip --root-user-action=ignore && \
    pip install --no-cache-dir -r requirements.txt --root-user-action=ignore || true

# Copy the rest of the code
COPY . .

# Set environment variables for Python
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default shell
CMD ["/bin/bash"]
