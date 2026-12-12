"""Integration tests: run inside a built worker with make test-grpc."""
import json
import math
import os
import time
import unittest
import urllib.request

import grpc
import inference_pb2 as pb
import inference_pb2_grpc as rpc


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.channel = grpc.insecure_channel(os.getenv("GATEWAY_GRPC", "gateway:50051"))
        cls.stub = rpc.InferenceServiceStub(cls.channel)
        cls.http = os.getenv("GATEWAY_HTTP", "http://gateway:8080")
        # Transport may be ready before JAX workers finish loading.
        for _ in range(60):
            try:
                with urllib.request.urlopen(cls.http + "/gateway/health", timeout=2) as r:
                    if json.load(r)["alive_backends"] == 3:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Three healthy workers did not become ready")

    @classmethod
    def tearDownClass(cls):
        cls.channel.close()

    def test_prediction_rest_parity(self):
        data = [1., 2., 3., 4.]
        result = self.stub.Predict(pb.PredictionRequest(input_data=data, return_probabilities=True), timeout=30)
        req = urllib.request.Request(self.http + "/predict",
                                     data=json.dumps({"input_data": data, "return_probabilities": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=35) as r:
            legacy = json.load(r)
        self.assertTrue(result.worker_id)
        self.assertGreaterEqual(result.inference_time_ms, 0)
        self.assertEqual(len(result.prediction), len(legacy["prediction"]))
        for a, b in zip(result.prediction, legacy["prediction"]):
            self.assertTrue(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6))
        self.assertEqual(list(result.probabilities), legacy["probabilities"])

    def test_batch_and_health(self):
        requests = [pb.PredictionRequest(input_data=[float(i), 2, 3, 4]) for i in range(3)]
        res = self.stub.BatchPredict(pb.BatchPredictionRequest(requests=requests), timeout=30)
        self.assertEqual(len(res.responses), 3)
        self.assertTrue(all(r.worker_id == res.responses[0].worker_id for r in res.responses))
        self.assertTrue(self.stub.Health(pb.HealthRequest(), timeout=5).model_loaded)
        req = urllib.request.Request(self.http + "/batch_predict",
                                     data=json.dumps([{"input_data": list(i.input_data)} for i in requests]).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=35) as r:
            legacy = json.load(r)
        for a,b in zip(res.responses,legacy):
            self.assertTrue(all(math.isclose(x,y,rel_tol=1e-6,abs_tol=1e-6)
                                for x,y in zip(a.prediction,b["prediction"])))

    def test_round_robin(self):
        workers = {self.stub.Health(pb.HealthRequest(), timeout=5).worker_id for _ in range(9)}
        self.assertEqual(len(workers), 3)

    def test_invalid_requests(self):
        with self.assertRaises(grpc.RpcError) as caught:
            self.stub.Predict(pb.PredictionRequest(), timeout=5)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)
        with self.assertRaises(grpc.RpcError) as caught:
            self.stub.BatchPredict(pb.BatchPredictionRequest(), timeout=5)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.INVALID_ARGUMENT)


if __name__ == "__main__":
    unittest.main()
