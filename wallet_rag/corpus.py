from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


Category = Literal["transfer", "payment", "refund", "support"]


class Section(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    heading: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Source(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    source_id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(min_length=1)
    url: str
    category: Category
    retrieved_at: date
    sections: list[Section] = Field(min_length=1)

    @field_validator("url")
    @classmethod
    def official_momo_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme != "https" or parts.netloc not in {"www.momo.vn", "momo.vn"}:
            raise ValueError("expected an HTTPS URL on momo.vn")
        return value


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    source_id: str
    title: str
    heading: str
    text: str
    url: str
    category: Category

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.heading}\n{self.text}"


def load_sources(path: Path) -> list[Source]:
    sources = []
    ids: set[str] = set()
    urls: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            source = Source.model_validate_json(line)
        except ValidationError as error:
            raise ValueError(f"Invalid source at {path}:{line_number}") from error
        canonical_url = urlsplit(source.url).path.rstrip("/")
        if source.source_id in ids or canonical_url in urls:
            raise ValueError(f"Duplicate source ID or URL at {path}:{line_number}")
        ids.add(source.source_id)
        urls.add(canonical_url)
        sources.append(source)
    if not sources:
        raise ValueError(f"No sources found in {path}")
    return sources


def split_sources(sources: list[Source], max_words: int = 150, overlap: int = 24) -> list[Chunk]:
    if not 0 <= overlap < max_words:
        raise ValueError("chunk overlap must be smaller than max_words")
    chunks = []
    for source in sources:
        for section_number, section in enumerate(source.sections, start=1):
            words = section.text.split()
            start = 0
            part = 1
            while start < len(words):
                end = min(start + max_words, len(words))
                chunks.append(Chunk(
                    chunk_id=f"{source.source_id}:{section_number}:{part}",
                    source_id=source.source_id,
                    title=source.title,
                    heading=section.heading,
                    text=" ".join(words[start:end]),
                    url=source.url,
                    category=source.category,
                ))
                if end == len(words):
                    break
                start = end - overlap
                part += 1
    return chunks
