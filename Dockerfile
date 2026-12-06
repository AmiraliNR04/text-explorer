FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY reader.py analyzer.py timing.py context.py retry.py ./
COPY llm.py summarizer.py usage.py ./
COPY embedder.py vector_store.py chunker.py rag.py evaluator.py ./
COPY agent.py tools.py agent_loop.py ./
COPY api.py ./

RUN useradd -m appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]