"""OpenAI-compatible CPU embedding service for the full-precision Transformers.js export.

The caller prefixes raw inputs using the paper repo's documented query/document prompts.
Install onnxruntime==1.32.0, transformers==4.56.2 and numpy, then run this
script. With no --model-dir it downloads the pinned public FP32 export to
the Hugging Face cache. An explicit directory uses a local copy only.
"""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPOSITORY = "onnx-community/embeddinggemma-300m-ONNX"
REVISION = "5090578d9565bb06545b4552f76e6bc2c93e4a66"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--port", type=int, default=18179)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    model_dir = args.model_dir
    if model_dir is None:
        model_dir = Path(
            snapshot_download(
                REPOSITORY,
                revision=REVISION,
                allow_patterns=[
                    "config.json",
                    "tokenizer*",
                    "added_tokens.json",
                    "special_tokens_map.json",
                    "onnx/model.onnx",
                    "onnx/model.onnx_data",
                ],
            )
        )
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    # The local inference directory can contain the two graph files directly.
    graph = model_dir / "onnx" / "model.onnx"
    if not graph.exists():
        graph = model_dir / "model.onnx"
    runner = ort.InferenceSession(
        str(graph), sess_options=options, providers=["CPUExecutionProvider"]
    )
    lock = Lock()
    model_name = "google/embeddinggemma-300m"

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-type", "application/json")
            self.send_header("Content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": model_name, "object": "model", "owned_by": "google"}
                        ],
                    },
                )
            else:
                self.send_json(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path != "/v1/embeddings":
                self.send_json(404, {"error": "Unknown endpoint"})
                return
            try:
                req = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                )
                if req["model"] != model_name:
                    raise ValueError("Unknown model")
                texts = req["input"]
                if isinstance(texts, str):
                    texts = [texts]
                if not isinstance(texts, list) or not all(
                    isinstance(t, str) for t in texts
                ):
                    raise ValueError("Expected a string or list of strings")
                if req.get("dimensions", 768) != 768:
                    raise ValueError("Only full-dimensional embeddings supported")
                records = []
                n_tokens = 0
                with lock:
                    for offset in range(0, len(texts), 8):
                        batch = tok(
                            texts[offset : offset + 8],
                            truncation=True,
                            max_length=2048,
                            padding=True,
                            return_tensors="np",
                        )
                        feed = {
                            k: batch[k].astype("int64")
                            for k in ["input_ids", "attention_mask"]
                        }
                        n_tokens += int(feed["attention_mask"].sum())
                        (embs,) = runner.run(["sentence_embedding"], feed)
                        if not np.isfinite(embs).all() or not np.allclose(
                            np.linalg.norm(embs, axis=1), 1.0, atol=1e-4
                        ):
                            raise ValueError("Invalid embedding output")
                        for emb in embs:
                            if req.get("encoding_format") == "base64":
                                encoded = base64.b64encode(
                                    np.asarray(emb, dtype="<f4").tobytes()
                                ).decode()
                            else:
                                encoded = emb.tolist()
                            records.append(
                                {
                                    "object": "embedding",
                                    "embedding": encoded,
                                    "index": len(records),
                                }
                            )
                self.send_json(
                    200,
                    {
                        "object": "list",
                        "model": model_name,
                        "data": records,
                        "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens},
                    },
                )
            except (ValueError, KeyError, RuntimeError, TypeError) as e:
                self.send_json(400, {"error": str(e)})

        def log_message(self, *_):
            pass

    print("Ready", args.port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
