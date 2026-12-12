FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

ARG JAX_EXTRA=cpu
COPY worker/requirements.txt ./
RUN case "$JAX_EXTRA" in cpu|cuda12) ;; *) exit 1 ;; esac \
    && sed -i "s/^jax\[cpu\]==/jax[$JAX_EXTRA]==/" requirements.txt \
    && pip install --no-cache-dir -r requirements.txt

COPY proto/ ./proto/
RUN python -m grpc_tools.protoc -I ./proto --python_out=. --grpc_python_out=. ./proto/inference.proto
COPY worker/app/ ./app/
RUN python -m compileall -q app inference_pb2.py inference_pb2_grpc.py \
    && useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000 50051
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import grpc, inference_pb2 as p, inference_pb2_grpc as s; c=grpc.insecure_channel('localhost:50051'); assert s.InferenceServiceStub(c).Health(p.HealthRequest(), timeout=5).model_loaded"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
