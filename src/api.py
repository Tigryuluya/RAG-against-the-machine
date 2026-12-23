import typing

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from src.wrapper.cli import RagCLI
from src.search.retriever import Retriever


class SearchRequest(BaseModel):
    query: str
    k: int = 10


class AskRequest(BaseModel):
    question: str
    k: int = 5


def create_app(processed_dir: str) -> FastAPI:
    """Main point for create app for HTTTP protocol"""

    app = FastAPI(title="RAG API")
    rag = RagCLI()
    retriever = Retriever(processed_dir)

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(content="RAG API: see /docs", status_code=200)

    @app.get("/status")
    def status() -> dict[str, typing.Any]:
        return {
            "status": "OK",
            "chunks": len(retriever.chunks)
        }

    @app.post("/search")
    def search(request: SearchRequest) -> typing.Any:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="empty query")

        sources = retriever.search(request.query, request.k)

        return {
            "sources": [s.model_dump() for s in sources]
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> typing.Any:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="empty question")

        return rag.answer(
            query=request.question,
            k=request.k,
            processed_dir=processed_dir,
        )

    return app
