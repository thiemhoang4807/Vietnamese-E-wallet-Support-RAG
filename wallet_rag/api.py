from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .engine import Answer, Engine, GenerationMode, build_engine
from .retrieval import Mode


STATIC_DIR = Path(__file__).with_name("static")


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=2, max_length=500)
    mode: Mode | None = None


class Health(BaseModel):
    status: str
    document_count: int
    chunk_count: int
    retrieval_modes: tuple[Mode, ...]
    default_retrieval: Mode
    generation_mode: GenerationMode


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = build_engine(settings or Settings.from_env())
        application.state.engine = engine
        try:
            yield
        finally:
            engine.close()

    application = FastAPI(title="Ví Giải Đáp", lifespan=lifespan)
    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health", response_model=Health)
    def health(request: Request) -> Health:
        engine: Engine = request.app.state.engine
        return Health(status="ok", document_count=len(engine.sources), chunk_count=len(engine.chunks),
                      retrieval_modes=engine.retriever.available_modes,
                      default_retrieval=engine.default_retrieval, generation_mode=engine.generation_mode)

    @application.get("/api/sources")
    def sources(request: Request) -> list[dict]:
        engine: Engine = request.app.state.engine
        return [source.model_dump(exclude={"sections"}, mode="json") for source in engine.sources]

    @application.post("/api/ask", response_model=Answer)
    def ask(body: AskRequest, request: Request) -> Answer:
        engine: Engine = request.app.state.engine
        if body.mode is not None and body.mode not in engine.retriever.available_modes:
            raise HTTPException(status_code=422, detail="Chế độ truy xuất này chưa được bật.")
        return engine.ask(body.question, body.mode)

    return application


app = create_app()
