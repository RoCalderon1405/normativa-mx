from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from app.models import AskRequest, AskResponse
from app.pipeline import answer
from app.tracing import setup_tracing

setup_tracing()
app = FastAPI(title="Normativa MX", version="0.1.0")
FastAPIInstrumentor.instrument_app(app)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    result, _ = answer(req.question)
    ctx = trace.get_current_span().get_span_context()
    result.trace_id = format(ctx.trace_id, "032x") if ctx.trace_id else None
    return result
