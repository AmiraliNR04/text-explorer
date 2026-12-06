"""FastAPI wrapper around the text-explorer CLI.

Endpoints:
- GET  /health          — health check
- POST /analyze         — analyze a file (upload)
- POST /ask             — RAG Q&A on uploaded text
- POST /summarize       — summarize uploaded text
- POST /agent           — run the agent on uploaded text
"""

import io

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from analyzer import Analyzer
from llm import LLMError


app = FastAPI(
    title="Text Explorer API",
    description="Single-pass text analyzer with LLM and Agent.",
    version="0.5.0",
)


class StatsResponse(BaseModel):
    path: str
    line_count: int
    word_count: int
    char_count: int
    top_words: list[dict]


class HealthResponse(BaseModel):
    status: str
    version: str


def _read_upload(file: UploadFile) -> str:
    """Read an uploaded file and return its text content."""
    try:
        content = file.file.read()
        return content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file must be UTF-8 text")


def _lines_from_text(text: str):
    """Yield lines from a string, mimicking FileReader."""
    for line in io.StringIO(text):
        yield line.rstrip("\n")


@app.get("/health", response_model=HealthResponse)
def health():
    """Health check — useful for deployment platforms."""
    return HealthResponse(status="ok", version=app.version)


@app.post("/analyze", response_model=StatsResponse)
async def analyze(
    file: UploadFile = File(...),
    top_n: int = Form(10),
):
    """Analyze an uploaded text file. No LLM needed."""
    if top_n < 1 or top_n > 100:
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 100")

    text = _read_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="file is empty")

    stats = Analyzer(_lines_from_text(text), top_n=top_n).analyze()
    return StatsResponse(
        path=file.filename or "upload",
        line_count=stats.line_count,
        word_count=stats.word_count,
        char_count=stats.char_count,
        top_words=[{"word": w, "count": c} for w, c in stats.top_words],
    )


@app.post("/summarize")
async def summarize_endpoint(file: UploadFile = File(...)):
    """Summarize an uploaded text file with the LLM."""
    from summarizer import summarize

    text = _read_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="file is empty")

    try:
        result = summarize(text, max_chars=4000)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")
    return JSONResponse(content={"path": file.filename or "upload", "summary": result})


@app.post("/ask")
async def ask_endpoint(
    file: UploadFile = File(...),
    question: str = Form(...),
):
    """RAG Q&A on an uploaded text file."""
    from rag import RAG

    if not question.strip():
        raise HTTPException(status_code=400, detail="question is required")

    text = _read_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="file is empty")

    try:
        rag = RAG()
        rag.ingest(text)
        result = rag.ask(question, top_k=3)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM error: {e}")
    return JSONResponse(content={
        "path": file.filename or "upload",
        "question": question,
        "answer": result["answer"],
        "sources": result.get("sources", []),
    })


@app.post("/agent")
async def agent_endpoint(
    file: UploadFile = File(...),
    question: str = Form(...),
    max_iterations: int = Form(5),
):
    """Run the multi-step agent on an uploaded text file."""
    from agent_loop import Agent, AgentError
    from tools import build_registry

    if not question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    if max_iterations < 1 or max_iterations > 10:
        raise HTTPException(status_code=400,
                            detail="max_iterations must be between 1 and 10")

    text = _read_upload(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="file is empty")

    import os
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)

        registry = build_registry(path)
        agent = Agent(registry, max_iterations=max_iterations, file_path=path)
        result = agent.run(question)
    except AgentError as e:
        raise HTTPException(status_code=502, detail=f"agent error: {e}")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    return JSONResponse(content={
        "path": file.filename or "upload",
        "question": question,
        "answer": result.answer,
        "iterations": result.iterations,
        "steps": [
            {
                "iteration": s.iteration,
                "action": s.action,
                "params": s.params,
                "success": s.result.success if s.result else None,
            }
            for s in result.steps
        ],
    })