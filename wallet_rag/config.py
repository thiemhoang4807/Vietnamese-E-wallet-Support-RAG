from dataclasses import dataclass, field
from os import getenv
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


def _enabled(name: str) -> bool:
    value = getenv(name, "false").strip().lower()
    if value in {"true", "yes", "1"}:
        return True
    if value in {"false", "no", "0", ""}:
        return False
    raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True, slots=True)
class Settings:
    sources_path: Path = Path("data/sources.jsonl")
    model_dir: Path = Path(".runtime/models")
    cache_dir: Path = Path(".runtime/cache")
    enable_dense: bool = False
    enable_reranker: bool = False
    default_retrieval: str | None = None
    onnx_threads: int = 4
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(Path.cwd() / ".env", override=False)
        threads = int(getenv("RAG_ONNX_THREADS", "4"))
        if not 1 <= threads <= 32:
            raise ValueError("RAG_ONNX_THREADS must be between 1 and 32")
        return cls(
            sources_path=Path(getenv("RAG_SOURCES_PATH", "data/sources.jsonl")),
            model_dir=Path(getenv("RAG_MODEL_DIR", ".runtime/models")),
            cache_dir=Path(getenv("RAG_CACHE_DIR", ".runtime/cache")),
            enable_dense=_enabled("RAG_ENABLE_DENSE"),
            enable_reranker=_enabled("RAG_ENABLE_RERANKER"),
            default_retrieval=getenv("RAG_DEFAULT_RETRIEVAL") or None,
            onnx_threads=threads,
            gemini_api_key=getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        )
