FROM ubuntu:20.04

WORKDIR /building

# Install build dependencies BEFORE building Python
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    build-essential \
    wget \
    zlib1g-dev \
    libssl-dev \
    libbz2-dev \
    liblzma-dev \
    libncurses5-dev \
    libreadline-dev \
    libffi-dev \
    libblas-dev \
    liblapack-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

# Download and build Python 2.7.18
RUN wget https://www.python.org/ftp/python/2.7.18/Python-2.7.18.tgz && \
    tar xzf Python-2.7.18.tgz && \
    cd Python-2.7.18 && \
    ./configure && \
    make && \
    make install

# Upgrade pip/setuptools/wheel (last versions supporting Python 2)
RUN python2.7 -m ensurepip --upgrade
RUN python2.7 -m pip install --upgrade "pip<21" setuptools==44.1.1 wheel==0.34.2

# Warning: next installations depend on the numpy present
RUN python2.7 -m pip install numpy==1.16.6
RUN python2.7 -m pip install scipy==1.2.3

# Copy requirements and install
COPY requirements.txt .
RUN python2.7 -m pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

CMD ["./docker_script.sh"]
