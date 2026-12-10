from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
import typing

from src.wrapper.cli import RagCLI

app = FastAPI(title="RAG API")
rag = RagCLI()


class SearchRequest(BaseModel):
    query: str
    k: int = 10


class AskRequest(BaseModel):
    question: str
    k: int = 5


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    html_content = "HI, LOL ^^"

    return HTMLResponse(content=html_content, status_code=200)


@app.get("/status")
def status() -> dict[str, str]:
    return {
        "status": "OK"
    }


@app.post("/search")
def search(request: SearchRequest) -> typing.Any:
    return rag.search(
        query=request.query,
        k=request.k
    )


@app.post("/ask")
def ask(request: AskRequest) -> typing.Any:
    return rag.answer(
        query=request.question,
        k=request.k
    )
