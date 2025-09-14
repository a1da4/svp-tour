FROM ubuntu:24.04

# Set timezone and install required packages
RUN apt-get update && \
    apt-get install -y \
    tzdata \
    curl \
    git \
    vim \
    tmux \
    libsndfile-dev \
    apt-utils \
    software-properties-common \
    build-essential \
    libgsl-dev \
    language-pack-ja-base \
    language-pack-ja 

ENV TZ Asia/Tokyo
ENV LANG ja_JP.UTF-8

# Python installation (main: 3.10, LSCDetection: 3.7)
RUN add-apt-repository -y ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y \
    python3.10 \
    python3.10-distutils \
    python3.10-dev \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    cython3 \
    python3.7 \
    python3.7-venv \
    python3.7-dev \
    && ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/python3.10 /usr/bin/python3 && \
    curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python get-pip.py && \
    rm get-pip.py

# Set working directory
WORKDIR /work

# Copy source code and data
COPY src/ /work/src/

# Create and set up virtual environment for LSCDetection/
RUN cd /work/src/LSCDetection-master && \
    python3.7 -m venv lscd && \
    . lscd/bin/activate && \
    pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install packages
COPY requirements.txt /work/
RUN pip install -r /work/requirements.txt

COPY setup.sh /work/
RUN bash /work/setup.sh

# Non-root user creation
RUN groupadd mygroup && \
    useradd -m -s /bin/bash -u 2000 -g mygroup myuser
RUN chown -R myuser /work

# Switch to non-root user
USER myuser
