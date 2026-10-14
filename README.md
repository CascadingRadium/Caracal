# 🐈 Caracal

![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C)
![Bazel](https://img.shields.io/badge/build-Bazel-43A047)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

A static vector database with private search. The client gets its *k*
nearest neighbors back; the server never sees the query, and the client
never sees the rest of the database.

## Features

- **Private vector search:** query a database you can't see, with a query it can't read
- **Query privacy:** the server never sees the query or the results
- **Database privacy:** the client learns only its top-*k* IDs, nothing
  else about the stored vectors
- **Single server:** no second server or trusted third party needed
- **Disk-backed:** the index is memory-mapped, so it loads instantly

## Roadmap

- [ ] IVF-PQ: product-quantized vectors for smaller, faster retrieval
- [ ] Vector updates: insert and delete without rebuilding the index
- [ ] Benchmarks on SIFT-1M and Deep1B over emulated LAN and WAN

## Quick start

You need Linux, GCC 11+, and
[Bazelisk](https://github.com/bazelbuild/bazelisk) installed as `bazel`.

```bash
bazel build -c opt //...
bazel test -c opt //...
```

Run the demo: it builds a 100k-vector index, then starts a client and a
server that talk over a channel.

```bash
bazel run -c opt //demo:build_index
bazel run -c opt //demo:client_server_demo
```

## Repository layout

The client and the server are separate programs, and `src/` is split the
same way:

```text
src/
├── common/     linked by both: public parameters, wire messages, MPC protocols
│   ├── he/         BFV parameters and serialization
│   ├── pir/        PIR parameters and messages
│   ├── mpc/        two-party sessions and secure top-k
│   ├── protocol/   request/response messages and the channel
│   └── io/, util/  file IO, quantization, randomness
├── client/     client only: HE secret keys, PIR client, Client
├── server/     server only: database, index, PIR server, QueryService, Server
│   └── offline/    index build (k-means), run before serving
└── e2e/        tests that run both parties in one process
```

Bazel enforces the split: targets in `src/client/` and `src/server/` are not
visible to each other (`src/BUILD.bazel`). Only `src/e2e/`, `demo/` and
`bench/` may use both sides.

## Dependencies

All pinned in `MODULE.bazel` and fetched by Bazel; nothing is vendored.

- [SecretFlow SPU](https://github.com/secretflow/spu): Cheetah two-party
  protocols (secure comparison, oblivious selection)
- [SecretFlow PSI](https://github.com/secretflow/psi): cuckoo hashing for
  batch PIR
- [YACL](https://github.com/secretflow/yacl): SecretFlow's crypto and
  networking library, used for links between parties
- [Microsoft SEAL](https://github.com/microsoft/SEAL): BFV homomorphic
  encryption
- [EMP-toolkit](https://github.com/emp-toolkit): garbled circuits and
  oblivious transfer

## License

Apache 2.0. See [LICENSE](LICENSE).
