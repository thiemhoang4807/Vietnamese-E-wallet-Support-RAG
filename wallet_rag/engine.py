from dataclasses import dataclass
import re
from time import perf_counter
from typing import Literal, cast

from pydantic import BaseModel

from .config import Settings
from .corpus import Chunk, Source, load_sources, split_sources
from .generation import GeminiAnswerer, GeneratedAnswer
from .retrieval import Hit, Mode, Retriever
from .text import keywords, lexemes


GenerationMode = Literal["extractive", "gemini"]
ABSTAIN = "Mình chưa tìm được hướng dẫn đủ rõ trong bộ tài liệu. Bạn có thể mô tả loại giao dịch hoặc mở mục Trợ giúp trong MoMo để tra cứu."
CLARIFY = "Bạn đang chuyển tiền, thanh toán hay chờ hoàn tiền? Hãy cho mình biết loại giao dịch và trạng thái hiển thị để tìm hướng dẫn phù hợp."
ACCOUNT = "Bạn có thể xem trạng thái trong chi tiết giao dịch hoặc gửi yêu cầu từ mục Trợ giúp trong MoMo. Demo này chỉ tra cứu tài liệu công khai."
_OTHER_WALLETS = re.compile(r"\b(?:zalo\s*pay|shop\s*ee\s*pay|viettel\s*money|viettel\s*pay|vn\s*pay|paypal|grabpay)\b")
_PRIVATE_LOOKUP = re.compile(r"\b(?:kiem tra|tra cuu|tra|xem|doi soat) (?:giup|ho|gium|cho minh)\b.*\b(?:so du|vi|tien|giao dich|ma|tai khoan)\b")
_LIVE_ACTION = re.compile(
    r"^(?:(?:ban|momo|bot) (?:oi )?)?(?:hay )?(?:dat|mua|huy|chuyen|thanh toan|hoan|rut|nap)\b"
    r".{0,45}\b(?:giup|ho|gium|cho (?:minh|toi|em))\b"
)
_LONG_NUMBER = re.compile(r"(?<!\d)(?:\d[ -]?){8,}(?!\d)")
_DOMAIN_CLUES = (
    "chuyen tien", "chuyen khoan", "chuyen nham", "gui tien", "ngan hang", "thanh toan",
    "hoa don", "nap vi", "rut tien", "dat xe", "grab", "xanh sm", "lazada", "hoan tien", "hoan tra",
    "tra tien", "doi soat", "so du", "nguon tien", "lich su", "bien lai", "ma giao dich", "khieu nai",
    "tro giup", "uu dai", "cashback", "khuyen mai", "huy don", "ho tro", "lien ket", "bieu phi",
    "han muc", "mat khau", "xac thuc", "otp", "ve may bay", "ve xem phim", "ve xe khach",
    "tra cham", "nap tien", "thu tien", "yeu cau", "ma qr", "tu dong", "tu tru", "truy thu",
)
_INSTRUMENT_CLUES = (
    "chuyen", "gui tien", "ngan hang", "hoa don", "grab", "xanh sm", "lazada", "nguon tien",
    "nap", "rut", "ma qr", "ve may bay", "ve xem phim", "ve xe khach", "ve tau", "uu dai",
    "cashback", "khuyen mai", "don hang", "tra cham", "hoc phi", "bao hiem", "tu dong",
)


def _mentions(text: str, phrases: tuple[str, ...]) -> bool:
    padded = f" {text} "
    return any(f" {phrase} " in padded for phrase in phrases)


class Citation(BaseModel):
    chunk_id: str
    source_id: str
    title: str
    url: str
    excerpt: str

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> "Citation":
        return cls(chunk_id=chunk.chunk_id, source_id=chunk.source_id, title=chunk.title,
                   url=chunk.url, excerpt=chunk.text)


class Timings(BaseModel):
    retrieval: float
    generation: float
    total: float


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    citations: list[Citation]
    retrieval_mode: Mode
    generation_mode: GenerationMode
    timings_ms: Timings
    reason: Literal["insufficient_evidence", "clarification", "outside_scope"] | None = None


@dataclass(slots=True)
class Engine:
    sources: list[Source]
    chunks: list[Chunk]
    retriever: Retriever
    default_retrieval: Mode
    generator: GeminiAnswerer | None = None

    @property
    def generation_mode(self) -> GenerationMode:
        return "gemini" if self.generator is not None else "extractive"

    def retrieve(self, question: str, mode: Mode, top_k: int = 5) -> list[Hit]:
        return self.retriever.retrieve(question, mode, top_k)

    def ask(self, question: str, mode: Mode | None = None) -> Answer:
        started = perf_counter()
        mode = mode or self.default_retrieval
        if mode not in self.retriever.available_modes:
            raise ValueError(f"Retrieval mode is unavailable: {mode}")
        normalized = " ".join(lexemes(question))
        if _OTHER_WALLETS.search(normalized):
            return self._answer(started, started, mode, ABSTAIN, reason="outside_scope")
        if _LONG_NUMBER.search(question) or _PRIVATE_LOOKUP.search(normalized) or _LIVE_ACTION.search(normalized):
            return self._answer(started, started, mode, ACCOUNT, reason="outside_scope")
        if self._needs_clarification(normalized):
            return self._answer(started, started, mode, CLARIFY, reason="clarification")

        hits = self.retrieve(question, mode, top_k=5)
        retrieved = perf_counter()
        evidence = self._grounded_hits(question, normalized, hits)
        if not evidence:
            return self._answer(started, retrieved, mode, ABSTAIN, reason="insufficient_evidence")
        if self.generator is not None:
            generated = self.generator.generate(question, hits)
            if generated is not None:
                if generated.status == "abstained":
                    return self._answer(started, retrieved, mode, ABSTAIN, reason="insufficient_evidence", generation="gemini")
                answer, sources = self._format_generated(generated, hits)
                return self._answer(started, retrieved, mode, answer, sources, generation="gemini")

        chunk = evidence[0].chunk
        return self._answer(started, retrieved, mode, f"{chunk.text} [1]", [chunk])

    @staticmethod
    def _needs_clarification(normalized: str) -> bool:
        if _mentions(normalized, _INSTRUMENT_CLUES):
            return False
        if _mentions(normalized, ("ve",)) and _mentions(normalized, ("huy", "hoan", "tra lai")):
            return True
        narrow_refund = _mentions(normalized, ("hoan",)) and _mentions(normalized, ("bao lau", "bao nhieu ngay", "khi nao"))
        generic_error = _mentions(normalized, ("bao loi", "tru tien", "tien mat", "vi bi loi", "tien chua ve",
                                                      "giao dich loi", "giao dich bi loi", "loi giao dich", "giao dich that bai"))
        return narrow_refund or (generic_error and not _mentions(normalized, _DOMAIN_CLUES))

    def _grounded_hits(self, question: str, normalized: str, hits: list[Hit]) -> list[Hit]:
        if not _mentions(normalized, _DOMAIN_CLUES) or len(set(keywords(question))) < 2:
            return []
        evidence = []
        for hit in hits:
            coverage, matched = self.retriever.bm25.evidence(question, hit)
            if matched >= 2 and coverage >= 0.24:
                evidence.append(hit)
        return evidence

    @staticmethod
    def _format_generated(draft: GeneratedAnswer, hits: list[Hit]) -> tuple[str, list[Chunk]]:
        chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
        cited: dict[str, int] = {}
        lines = []
        for statement in draft.statements:
            numbers = [cited.setdefault(chunk_id, len(cited) + 1) for chunk_id in dict.fromkeys(statement.chunk_ids)]
            lines.append(f"{statement.text.strip()} " + "".join(f"[{number}]" for number in numbers))
        return "\n\n".join(lines), [chunks[chunk_id] for chunk_id in cited]

    @staticmethod
    def _answer(started: float, retrieved: float, mode: Mode, answer: str, sources: list[Chunk] | None = None,
                *, reason: Literal["insufficient_evidence", "clarification", "outside_scope"] | None = None,
                generation: GenerationMode = "extractive") -> Answer:
        ended = perf_counter()
        return Answer(
            status="answered" if sources else "abstained",
            answer=answer,
            citations=[Citation.from_chunk(chunk) for chunk in (sources or [])],
            retrieval_mode=mode,
            generation_mode=generation,
            timings_ms=Timings(retrieval=round((retrieved - started) * 1000, 3),
                               generation=round((ended - retrieved) * 1000, 3),
                               total=round((ended - started) * 1000, 3)),
            reason=reason,
        )

    def close(self) -> None:
        close_dense = getattr(self.retriever.dense, "close", None)
        if close_dense is not None:
            close_dense()
        if self.generator is not None:
            self.generator.close()


def build_engine(settings: Settings) -> Engine:
    if settings.enable_reranker and not settings.enable_dense:
        raise ValueError("RAG_ENABLE_RERANKER requires RAG_ENABLE_DENSE")
    sources = load_sources(settings.sources_path)
    chunks = split_sources(sources)
    dense = None
    reranker = None
    if settings.enable_dense:
        from .semantic import CrossEncoder, DenseIndex, E5, RERANKER, TextEncoder

        if settings.enable_reranker:
            reranker = CrossEncoder(TextEncoder(settings.model_dir, RERANKER, settings.onnx_threads, max_length=384))
        dense = DenseIndex(chunks, TextEncoder(settings.model_dir, E5, settings.onnx_threads, max_length=512), settings.cache_dir)
    retriever = Retriever(chunks, dense, reranker)
    default_mode = settings.default_retrieval or ("hybrid" if dense else "bm25")
    if default_mode not in retriever.available_modes:
        if dense is not None:
            dense.close()
        raise ValueError(f"RAG_DEFAULT_RETRIEVAL is not available: {default_mode}")
    generator = GeminiAnswerer(settings.gemini_api_key, settings.gemini_model) if settings.gemini_api_key else None
    return Engine(sources, chunks, retriever, cast(Mode, default_mode), generator)
