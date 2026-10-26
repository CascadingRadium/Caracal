# 🐈 Caracal

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?logo=cplusplus&logoColor=white)
![Bazel](https://img.shields.io/badge/build-Bazel-43A047?logo=bazel&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED?logo=docker&logoColor=white)

A vector database with private search: it can't read your query, and you
can't see its data.

## Features

- **Private queries:** the server never sees your query or its results
- **Private data:** clients see only their top-*k* IDs; no stored vectors or distances
- **Two-process design:** the server holds the index; the client serves REST
  and searches over streaming RPC
- **No accuracy tax:** private search, plain-search results

## Quick start

Two images: `caracal-server` holds the index, and `caracal-client` serves a
REST endpoint and runs each search privately against the server.

### Local deployment

The server reads its index from `./data/index.bin`.

```console
$ docker compose up --build
$ curl -X POST localhost:8080/search -d '{"vector": [0.12, 0.53, 0.12], "k": 3}'
{"ids":[61376,30051,75728]}
```

### Remote deployment

Build both images and push them to your registry:

```console
$ docker compose build
$ docker tag caracal-server <registry>/caracal-server
$ docker tag caracal-client <registry>/caracal-client
$ docker push <registry>/caracal-server
$ docker push <registry>/caracal-client
```

On the server host, mount the index and publish the RPC port:

```console
$ docker run -d -p 50051:50051 -v /path/to/index.bin:/data/index.bin:ro <registry>/caracal-server
```

On the client host, point the client at the server and pick a REST port:

```console
$ docker run -d -p 8080:8080 -e CARACAL_SERVER_IP=<server IP> -e CARACAL_REST_PORT=8080 <registry>/caracal-client
```

## Dependencies

- [SecretFlow SPU](https://github.com/secretflow/spu)
- [SecretFlow PSI](https://github.com/secretflow/psi)
- [YACL](https://github.com/secretflow/yacl)
- [Microsoft SEAL](https://github.com/microsoft/SEAL)
- [EMP-toolkit](https://github.com/emp-toolkit)
- [Apache brpc](https://github.com/apache/brpc)
- [Protocol Buffers](https://github.com/protocolbuffers/protobuf)

## License

Apache 2.0. See [LICENSE](LICENSE).
