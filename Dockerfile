# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: Apache-2.0

FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY include ./include
COPY src ./src
COPY third_party ./third_party

ARG G4_ARCH="-mavx2 -mfma"
RUN make -j"$(nproc)" ARCH="${G4_ARCH}" g4-api

FROM ubuntu:24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 ocl-icd-libopencl1 \
    && mkdir -p /etc/OpenCL/vendors \
    && printf '%s\n' 'libnvidia-opencl.so.1' > /etc/OpenCL/vendors/nvidia.icd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/bin/g4-api /usr/local/bin/g4-api

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/g4-api"]
