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
- **Approximate search:** recall@10 of 0.84 on SIFT-1M and Deep1B-1M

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

## One-bucket batch PIR

Each search fetches the cluster lists nearest the query with batch PIR. The
lists are spread over buckets and the client sends one PIR query to every
bucket, so the server can't tell which lists it fetched. Caracal stores each
list in one hashed bucket rather than the usual cuckoo hashing's three:

- **One bucket per list:** each list is stored once, and there is one bucket
  per probed list, a third of cuckoo hashing's PIR work
- **Nearest list wins:** when probed lists share a bucket, the client fetches
  the nearest and skips the rest, about a third of the probed lists
- **Nothing new leaked:** the server still gets one query per bucket
- **Lower recall:** the skipped lists cost accuracy; recall@10 is 0.84 on
  SIFT-1M and Deep1B-1M, against 0.93 and 0.90 with cuckoo hashing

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
