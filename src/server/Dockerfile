# syntax=docker/dockerfile:1.7

FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git perl python3 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /usr/local/bin/bazel \
    https://github.com/bazelbuild/bazelisk/releases/download/v1.25.0/bazelisk-linux-amd64 \
    && chmod +x /usr/local/bin/bazel
USER ubuntu
WORKDIR /home/ubuntu/caracal
COPY --chown=ubuntu:ubuntu . .
# shortcut: blind retry (a real compile error also runs 5x) for raw.githubusercontent.com's intermittent 501 on llvm-raw's empty overlay file, drop once that fetch stops flaking
RUN --mount=type=cache,target=/home/ubuntu/.cache,uid=1000,gid=1000,id=caracal-bazel,sharing=locked \
    for i in 1 2 3 4 5; do bazel build -c opt //src/server:caracal_server && break; done \
    && cp bazel-bin/src/server/caracal_server /home/ubuntu/caracal_server

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /home/ubuntu/caracal_server /usr/local/bin/caracal_server
RUN mkdir -p /opt/caracal && chown ubuntu:ubuntu /opt/caracal
USER ubuntu
VOLUME /opt/caracal
EXPOSE 50051 8081
ENTRYPOINT ["/usr/local/bin/caracal_server", "--data_dir=/opt/caracal", "--listen=0.0.0.0:50051", "--rest_listen=0.0.0.0:8081"]
