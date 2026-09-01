FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

ENV TZ=Europe/Berlin
ARG DEBIAN_FRONTEND=noninteractive
ENV TORCH_CUDA_ARCH_LIST="8.9 9.0 12.0"
ENV CUDA_VERSION="128"

# System dependencies
RUN apt update && \
    apt -y install git wget tmux zsh curl bc htop nvtop unzip \
    libopenblas-dev libsparsehash-dev \
    build-essential cmake ninja-build \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Setup environment
COPY requirements.txt /workspace/requirements.txt
# Or requirements frozen (should "definitely" work)
# COPY requirements_frozen.txt /workspace/requirements.txt
RUN pip install -r /workspace/requirements.txt

# Install torch and other packages
RUN pip install torch-geometric==2.7.0
RUN pip install pyg-lib torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.7.1+cu128.html

# Install FlashAttention
# RUN pip install git+https://github.com/Dao-AILab/flash-attention.git
RUN pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.5.4/flash_attn-2.8.3+cu128torch2.7-cp311-cp311-linux_x86_64.whl

# Install spconv
ENV CUMM_CUDA_VERSION=${CUDA_VERSION}
ENV CUMM_DISABLE_JIT=1
ENV SPCONV_DISABLE_JIT=1
ENV CUMM_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
RUN pip install pccm wheel
RUN git clone https://github.com/FindDefinition/cumm.git /opt/cumm && \
    cd /opt/cumm && pip install .
RUN git clone https://github.com/kenomo/spconv.git /opt/spconv && \
    cd /opt/spconv && pip install .

RUN git clone https://github.com/Pointcept/Pointcept.git /opt/Pointcept
RUN pip install /opt/Pointcept/libs/pointops -v
# Build pointgroup_ops - pointcept dependency
RUN pip install /opt/Pointcept/libs/pointgroup_ops -v
# Pointgroup - pointcept dependency
RUN conda install -c bioconda google-sparsehash 
RUN cd /opt/Pointcept/libs/pointgroup_ops && \
    python setup.py install --include_dirs=${CONDA_PREFIX}/include

# Add segmentator
RUN git clone https://github.com/kenomo/segmentator.git /opt/segmentator
RUN cd /opt/segmentator/csrc && mkdir build && cd build && \
    cmake .. \
        -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'` \
        -DPYTHON_INCLUDE_DIR=$(python -c "from distutils.sysconfig import get_python_inc; print(get_python_inc())")  \
        -DPYTHON_LIBRARY=$(python -c "import distutils.sysconfig as sysconfig; print(sysconfig.get_config_var('LIBDIR'))") \
        -DCMAKE_INSTALL_PREFIX=`python -c 'from distutils.sysconfig import get_python_lib; print(get_python_lib())'` && \
    make -j$(nproc) && make install

# Set working directory
WORKDIR /workspace