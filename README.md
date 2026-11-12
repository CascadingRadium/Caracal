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
privately against the server. The server's directory is `/opt/caracal`.

REST API reference: [openapi.yaml](openapi.yaml).

### Local deployment

```bash
docker compose up
```

#### Build an index (server)

```bash
curl -X POST caracal-server:8081/api/index/create -d '{"index": "demo"}' # Create an index named "demo"
curl -X POST caracal-server:8081/api/index/ingest \
  -d '{"index": "demo", "dims": 3, "vectors": [0.12, 0.53, 0.12, 0.90, 0.10, 0.44]}' # Add two vectors of dims 3 to the demo index
curl -X POST caracal-server:8081/api/index/rebuild -d '{"index": "demo"}' # Rebuild the index after ingest
```

#### Search an index (client)

```bash
curl -X POST caracal-client:8080/api/index/search \
  -d '{"index": "demo", "vector": [0.12, 0.53, 0.12], "k": 1}' # {"ids":[0]}
```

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

## Two-choice batch PIR

Each search fetches the cluster lists nearest the query with batch PIR. The
lists are spread over buckets and the client sends one PIR query to every
bucket, so the server can't tell which lists it fetched. Caracal lays out the
buckets with two-choice hashing rather than the usual cuckoo hashing:

- **Two buckets per list:** cuckoo hashing stores each list in 3 buckets;
  two-choice stores it in 2 and uses one bucket per probed list, a third less
  PIR work
- **Nearest lists first:** the client places the closest lists first and skips
  a far list only when both its buckets are taken
- **Nothing new leaked:** the server still gets one query per bucket
- **Faster at about the same recall:** probing 1.23× more lists than cuckoo
  hashing needs, latency drops 13% on SIFT-1M and 17% on Deep1B-1M, with
  recall@10 0.918 vs 0.925 and 0.903 vs 0.905

Set the lists probed per query with a server flag:

```bash
docker run -d -p 50051:50051 -p 8081:8081 -v caracal-data:/opt/caracal <registry>/caracal-server \
  --nprobe=225 # 225 lists per query
```

- `--nprobe`: lists probed per query; defaults to round(1.23·√lists)

## Dependencies

- [SecretFlow SPU](https://github.com/secretflow/spu)
- [YACL](https://github.com/secretflow/yacl)
- [Microsoft SEAL](https://github.com/microsoft/SEAL)
- [EMP-toolkit](https://github.com/emp-toolkit)
- [Apache brpc](https://github.com/apache/brpc)
- [Protocol Buffers](https://github.com/protocolbuffers/protobuf)

## License

Apache 2.0. See [LICENSE](LICENSE).
