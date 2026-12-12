"""Typed inference RPCs; share the loaded model with the REST documentation app."""
from concurrent import futures
import logging
import math
import os
import threading
import time

import grpc
import inference_pb2 as pb
import inference_pb2_grpc as rpc

logger = logging.getLogger(__name__)


class InferenceService(rpc.InferenceServiceServicer):
    def __init__(self, model, worker_id, gpu_id, lock):
        self.model = model
        self.worker_id = worker_id
        self.gpu_id = gpu_id
        self.lock = lock

    def _validate(self, request, context):
        if not request.input_data or not all(math.isfinite(x) for x in request.input_data):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "input_data must be nonempty and finite")

    def _predict(self, request):
        start = time.perf_counter()
        result = self.model.predict(list(request.input_data),
                                    return_probabilities=request.return_probabilities)
        return pb.PredictionResponse(
            prediction=result["prediction"],
            probabilities=result.get("probabilities", []) if request.return_probabilities else [],
            worker_id=self.worker_id,
            inference_time_ms=(time.perf_counter() - start) * 1000,
        )

    def Predict(self, request, context):
        self._validate(request, context)
        with self.lock:
            if not context.is_active():
                context.abort(grpc.StatusCode.CANCELLED, "request cancelled")
            try:
                return self._predict(request)
            except (ValueError, TypeError):
                logger.exception("Invalid prediction input")
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid prediction input")
            except Exception:
                logger.exception("Prediction failed")
                context.abort(grpc.StatusCode.INTERNAL, "prediction failed")

    def BatchPredict(self, request, context):
        if not request.requests:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "batch must not be empty")
        for item in request.requests:
            self._validate(item, context)
        with self.lock:
            if not context.is_active():
                context.abort(grpc.StatusCode.CANCELLED, "request cancelled")
            try:
                # Preserve vectorized inference for batches without probability requests.
                if any(item.return_probabilities for item in request.requests):
                    responses = [self._predict(item) for item in request.requests]
                else:
                    start = time.perf_counter()
                    predictions = self.model.batch_predict([list(item.input_data) for item in request.requests])
                    elapsed = (time.perf_counter() - start) * 1000 / len(request.requests)
                    responses = [pb.PredictionResponse(prediction=p, worker_id=self.worker_id,
                                                       inference_time_ms=elapsed) for p in predictions]
                return pb.BatchPredictionResponse(responses=responses)
            except (ValueError, TypeError):
                logger.exception("Invalid batch input")
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid batch input")
            except Exception:
                logger.exception("Batch prediction failed")
                context.abort(grpc.StatusCode.INTERNAL, "batch prediction failed")

    def Health(self, request, context):
        return pb.HealthResponse(
            status="healthy" if self.model is not None else "unhealthy",
            worker_id=self.worker_id, gpu_id=self.gpu_id, model_loaded=self.model is not None,
        )


def start_grpc(model, worker_id, gpu_id, lock=None):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    rpc.add_InferenceServiceServicer_to_server(
        InferenceService(model, worker_id, gpu_id, lock or threading.Lock()), server)
    address = "0.0.0.0:" + os.getenv("GRPC_PORT", "50051")
    if server.add_insecure_port(address) == 0:
        raise RuntimeError("Unable to bind " + address)
    server.start()
    logger.info("gRPC inference worker listening on %s", address)
    return server
