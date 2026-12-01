from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime as ort
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

from .corpus import Chunk
from .retrieval import Hit


@dataclass(frozen=True, slots=True)
class ModelFiles:
    folder: str
    repo: str
    revision: str
    model_file: str


E5 = ModelFiles(
    "e5", "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "onnx/model_qint8_avx512_vnni.onnx",
)
RERANKER = ModelFiles(
    "reranker", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "1427fd652930e4ba29e8149678df786c240d8825", "onnx/model_quint8_avx2.onnx",
)


class TextEncoder:
    def __init__(self, directory: Path, files: ModelFiles, threads: int, max_length: int):
        base = directory / files.folder
        model_path = base / files.model_file
        tokenizer_path = base / "tokenizer.json"
        if not model_path.is_file() or not tokenizer_path.is_file():
            raise FileNotFoundError(f"Missing {files.folder} model files in {base}. Run python -m scripts.fetch_models.")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("Tokenizer must define a padding token")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.output_names = [item.name for item in self.session.get_outputs()]
        stamp = model_path.stat()
        tokenizer_stamp = tokenizer_path.stat()
        self.identity = f"{files.repo}/{files.revision}/{stamp.st_size}/{stamp.st_mtime_ns}/{tokenizer_stamp.st_mtime_ns}"

    def infer(self, texts: list[str] | list[tuple[str, str]], output: str) -> tuple[np.ndarray, np.ndarray]:
        encodings = self.tokenizer.encode_batch(texts)
        attention = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": attention,
            "token_type_ids": np.asarray([item.type_ids for item in encodings], dtype=np.int64),
        }
        actual_inputs = {name: inputs[name] for name in self.input_names}
        actual_output = output if output in self.output_names else self.output_names[0]
        return self.session.run([actual_output], actual_inputs)[0], attention

    def embed(self, texts: list[str], prefix: str) -> np.ndarray:
        hidden, attention = self.infer([f"{prefix}: {text}" for text in texts], "last_hidden_state")
        if hidden.ndim != 3:
            raise ValueError("The E5 export must return token embeddings")
        mask = attention[..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
        return normalized.astype(np.float32)


class DenseIndex:
    def __init__(self, chunks: list[Chunk], encoder: TextEncoder, cache_dir: Path):
        self.chunks = chunks
        self.encoder = encoder
        vectors = self._document_vectors(cache_dir)
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            collection_name="wallet_support",
            vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        self.client.upsert(
            collection_name="wallet_support",
            points=models.Batch(ids=list(range(len(chunks))), vectors=vectors.tolist()),
        )

    def _document_vectors(self, cache_dir: Path) -> np.ndarray:
        digest = sha256((self.encoder.identity + "\n" + "\n".join(
            f"{chunk.chunk_id}\t{chunk.search_text}" for chunk in self.chunks
        )).encode("utf-8")).hexdigest()[:20]
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"e5-{digest}.npy"
        if path.is_file():
            try:
                vectors = np.load(path, allow_pickle=False)
                if vectors.shape == (len(self.chunks), 384) and np.all(np.isfinite(vectors)):
                    return vectors
            except (ValueError, OSError, EOFError):
                pass
        batches = [self.encoder.embed([chunk.search_text for chunk in self.chunks[i:i + 12]], "passage")
                   for i in range(0, len(self.chunks), 12)]
        vectors = np.concatenate(batches)
        with NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                np.save(temporary, vectors, allow_pickle=False)
            except Exception:
                temporary.close()
                temp_path.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
        return vectors

    def search(self, question: str, limit: int) -> list[Hit]:
        vector = self.encoder.embed([question], "query")[0].tolist()
        results = self.client.query_points(collection_name="wallet_support", query=vector, limit=limit)
        return [Hit(self.chunks[int(point.id)], float(point.score)) for point in results.points]

    def close(self) -> None:
        self.client.close()


class CrossEncoder:
    def __init__(self, encoder: TextEncoder):
        self.encoder = encoder

    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        logits, _ = self.encoder.infer([(question, hit.chunk.search_text) for hit in hits], "logits")
        ranked = [Hit(hit.chunk, float(score)) for hit, score in zip(hits, logits.ravel(), strict=True)]
        return sorted(ranked, key=lambda hit: -hit.score)
