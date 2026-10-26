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
- **Two-process design:** the server holds named indexes and takes ingests
  over REST; the client serves search over REST and runs it over streaming RPC
- **No accuracy tax:** private search, plain-search results

## Quick start

Two images: `caracal-server` holds the indexes and serves an admin REST API,
and `caracal-client` serves the search REST API and runs each search
privately against the server.

### Local deployment

```bash
docker compose up --build
```

The server keeps everything under `/opt/caracal` (the `caracal-data` volume),
one directory per index: `<index>/data/vectors.fvecs` holds every vector
ever ingested (append-only) and `<index>/index/index.bin` the index built
from them.

### Build an index (server, port 8081)

```bash
curl -X POST localhost:8081/api/index/create -d '{"index": "demo"}'
curl -X POST localhost:8081/api/index/ingest \
  -d '{"index": "demo", "dims": 3, "vectors": [0.12, 0.53, 0.12, 0.90, 0.10, 0.44]}'
# {"num_vectors":2}
curl -X POST localhost:8081/api/index/rebuild -d '{"index": "demo"}'
# {"num_vectors":2,"num_lists":1}
```

- `ingest` appends `dims`-long rows (fp32, row-major); vector IDs are their
  ingest order, from 0. Vectors can't be updated or deleted.
- `rebuild` indexes every vector ingested before it started and swaps the
  new index in; searches started afterwards use it. Ingests may run during a
  rebuild; they land in the next one.
- `delete` removes the index and its vectors.

### Search (client, port 8080)

```bash
curl -X POST localhost:8080/api/index/search \
  -d '{"index": "demo", "vector": [0.12, 0.53, 0.12], "k": 1}'
# {"ids":[0]}
```

Every endpoint takes `POST` with a JSON body. Errors: 400 bad input, 404
unknown (or not yet rebuilt) index, 405 not `POST`, 409 index exists or is
being rebuilt.

The admin API has no authentication: keep port 8081 off untrusted networks.

### Remote deployment

Build both images and push them to your registry:

```bash
docker compose build
docker tag caracal-server <registry>/caracal-server
docker tag caracal-client <registry>/caracal-client
docker push <registry>/caracal-server
docker push <registry>/caracal-client
```

On the server host, give it a data volume and publish the RPC and admin
ports:

```bash
docker run -d -p 50051:50051 -p 8081:8081 -v caracal-data:/opt/caracal <registry>/caracal-server
```

On the client host, point the client at the server and pick a REST port:

```bash
docker run -d -p 8080:8080 -e CARACAL_SERVER_IP=<server IP> -e CARACAL_REST_PORT=8080 <registry>/caracal-client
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
