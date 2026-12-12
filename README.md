# ML Inference Template

An AI-assisted prototype for serving ML models with a **Go gateway + Python/JAX workers**, now with a versioned gRPC/Protocol Buffers service contract. The sample model is a dummy linear model; replace it with your own trained model.

## Architecture

```text
REST / JSON client                    Native gRPC client
       :8080                                  :50051
          |                                      |
          +-------- Go inference gateway --------+
                    round-robin + health probes
                      |       |       |
               gRPC / Protobuf (inference.v1)
                      |       |       |
                   Worker 1 Worker 2 Worker 3
                    Python / JAX (CPU or GPU)
```

The gateway translates the existing REST prediction, batch and health endpoints into typed RPCs. Native gRPC clients can call the same gateway without JSON translation. FastAPI remains available through the gateway for documentation and auxiliary endpoints; its model is shared with the worker's gRPC service. The inference gateway selects healthy workers using round-robin routing. It propagates request cancellation and deadlines and does not automatically retry predictions. Workers serialize model execution within each process to avoid concurrent access to the same model instance; parallelism comes from multiple workers and JAX batch vectorization.

| Layer | Technology |
| --- | --- |
| Gateway | Go, grpc-go |
| Service contract | Protocol Buffers, `proto/inference.proto` |
| Worker | Python, grpcio, JAX, FastAPI |
| Deployment | Docker Compose, CPU or NVIDIA CUDA 12 |
| Verification | Go unit tests, Python gRPC integration tests, REST API tests |

This is a replicated inference-serving template, not a complete multi-agent orchestration or consensus implementation.

## Run

Install Docker and Docker Compose. Commands below use Compose v2; the existing Makefile uses the `docker-compose` command.

```sh
docker compose build
docker compose up -d
curl -f http://localhost:8080/gateway/health
```

Wait for healthy workers before testing. Both host ports are bound to loopback by default: REST `8080`, gRPC `50051`. Worker ports stay on the Compose network. Go and Python protobuf stubs are generated from the same schema during image builds; no generated stubs are checked in.

For the NVIDIA GPU configuration (three GPU IDs 0, 1, 2 by default; adjust to match your machine):

```sh
docker compose -f docker-compose.gpu.yml up --build -d
```

The GPU build installs the CUDA 12 JAX extra. It requires a compatible NVIDIA driver and container runtime; macOS/Apple Silicon users should use the CPU configuration unless they adapt the worker image.

## REST API (backward compatible prediction payloads)

```sh
curl -X POST http://localhost:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"input_data":[1,2,3,4],"return_probabilities":true}'

curl -X POST http://localhost:8080/batch_predict \
  -H 'Content-Type: application/json' \
  -d '[{"input_data":[1,2,3,4]},{"input_data":[2,3,4,5]}]'
```

Other endpoints: `/health`, `/gateway/health`, `/gateway/info`, `/docs`, `/redoc`, `/openapi.json`, `/metrics`. The prediction response includes `prediction`, `worker_id`, `inference_time_ms`, and optional/nullable `probabilities`. Invalid RPC inputs map to HTTP 422, unavailable workers to 503, and deadline expiry to 504.

## Native gRPC API

Use `grpcurl` with the checked-in schema (server reflection is not required):

```sh
grpcurl -plaintext -import-path proto -proto inference.proto \
  -d '{"inputData":[1,2,3,4]}' \
  localhost:50051 inference.v1.InferenceService/Predict

grpcurl -plaintext -import-path proto -proto inference.proto \
  -d '{"requests":[{"inputData":[1,2,3,4]},{"inputData":[2,3,4,5]}]}' \
  localhost:50051 inference.v1.InferenceService/BatchPredict

grpcurl -plaintext -import-path proto -proto inference.proto \
  -d '{}' localhost:50051 inference.v1.InferenceService/Health
```

See [the versioned service definition](proto/inference.proto). Native clients receive protobuf messages, while REST clients keep JSON arrays and snake_case field names.

## Test

```sh
# Go unit tests run in the gateway build.
docker compose build gateway
# End-to-end native gRPC, REST parity, batch, health, routing and invalid input tests:
docker compose exec -T worker1 python - < test_grpc.py
# Existing REST integration tests (requires requests on the host):
python test_api.py
# Or make test-grpc with the legacy docker-compose binary.
```

For local development, generate Python bindings with `grpcio-tools` (from the repository root):

```sh
python -m grpc_tools.protoc -I proto --python_out=worker --grpc_python_out=worker proto/inference.proto
cd worker
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For Go, install protoc and the pinned protoc-gen-go / protoc-gen-go-grpc versions shown in `gateway/Dockerfile`, then generate from the root:

```sh
protoc -I proto --go_out=gateway --go_opt=module=github.com/ml-inference-template/gateway \
  --go-grpc_out=gateway --go-grpc_opt=module=github.com/ml-inference-template/gateway proto/inference.proto
cd gateway
go mod tidy
go test ./...
WORKERS=127.0.0.1:50051 go run .
```

For single-host development set a different gateway GRPC_PORT (e.g. 50052) so it does not conflict with the worker port. The default Compose setup uses separate containers.

## Local validation on macOS (2026-12-12)

Verified on an Apple Silicon Mac Studio (macOS host, Docker Compose, CPU-based JAX workers) using the native ARM64 build of `grpcurl` v1.9.4. The gateway and all three workers ran in separate containers.

| Check | Observed result |
| --- | --- |
| Native gRPC prediction via Go gateway to Python/JAX worker | PASS |
| Worker health and model readiness | 3/3 healthy |
| Round-robin routing with all workers healthy | 9/9 health RPCs; 3 per worker |
| gRPC integration suite (REST parity, batch/health, routing, invalid input) | 4/4 passed in 0.098 s |
| Worker failure detection | 2/3 healthy; gateway reported `degraded` after stopping worker 2 and waiting 10 s |
| Inference continuity after failure detection | 6/6 successful prediction RPCs via workers 1 and 3; identical predictions |

Integration test output:

```text
....
----------------------------------------------------------------------
Ran 4 tests in 0.098s

OK
```

Degraded-mode health response:

```json
{"alive_backends":2,"status":"degraded","total_backends":3}
```

These results validate local cross-language gRPC/Protobuf communication and basic worker-failure isolation. The failure test began after the health probe detected the stopped worker; it does not establish uninterrupted service during the detection window. Routing remained available, but the surviving workers received 2 and 4 requests respectively, so degraded-mode balancing needs improvement. Automatic worker recovery, multi-host deployment, GPU inference and production-scale performance were not verified in this run.

## Integrate your model

Edit `worker/app/model.py`: implement model loading, `predict` and `batch_predict`. The default example uses JAX JIT and vmap. For model-specific inputs, extend the protobuf contract with new field numbers and update the worker and REST mapping together. Never reuse removed field numbers. The current contract uses repeated doubles and is not intended as an efficient general-purpose tensor serialization protocol.

Workers are explicitly configured via the gateway's `WORKERS` environment variable (comma-separated gRPC host:port pairs). For more replicas, add named services and include their addresses. The gateway's native gRPC port can be set with `GRPC_PORT`, its REST port with `PORT`, and the worker documentation proxy port with `WORKER_HTTP_PORT`.

## Limitations and roadmap

- Prototype: no production security or performance claims. RPC traffic is plaintext inside the local Compose network. Before remote deployment add TLS/mTLS, authentication, authorization, quotas and appropriate network controls.
- One gateway is a single point of failure; no dynamic service discovery, autoscaling, multi-host orchestration, distributed tracing or distributed consensus yet.
- The RPC deadline does not preempt JAX computation already executing on a worker.
- The custom Health RPC reports model readiness; the standard gRPC health-checking protocol is not yet implemented.
- Future: standard gRPC health service, TLS, Kubernetes manifests, Prometheus, OpenTelemetry, service discovery, load-aware scheduling, versioned model routing and multi-agent service contracts.

License: MIT.
