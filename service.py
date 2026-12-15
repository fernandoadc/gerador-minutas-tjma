import hmac
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src import rag_pipeline as pipeline
from src.document_input import MAX_UPLOAD_BYTES, prepare_text, process_document_bytes

# Silencia logs internos do pypdf para evitar vazamento de trechos dos autos
pdf_logger = logging.getLogger("pypdf")
pdf_logger.handlers = [logging.NullHandler()]
pdf_logger.propagate = False

MAX_BODY = 11 * 1024 * 1024  # 11 MiB
MAX_CHARACTERS = 250_000


class SecurityBoundary:
    """Autentica via X-API-Key e limita o tamanho do corpo antes do parse."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        if scope["path"] not in ("/health/live", "/health/ready"):
            headers = dict(scope["headers"])
            supplied = headers.get(b"x-api-key", b"")
            expected = os.environ.get("TJMA_API_KEY", "").encode()
            if not expected or not hmac.compare_digest(supplied, expected):
                return await JSONResponse({"detail": "Não autorizado."}, 401)(scope, receive, send)

        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            body.extend(event.get("body", b""))
            if len(body) > MAX_BODY:
                return await JSONResponse({"detail": "Requisição excede 11 MiB."}, 413)(scope, receive, send)
            if not event.get("more_body", False):
                break

        delivered = False

        async def bounded_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if len(os.environ.get("TJMA_API_KEY", "")) < 32:
        raise RuntimeError("Configure TJMA_API_KEY com pelo menos 32 caracteres.")
    app.state.resources = pipeline.load_resources()
    app.state.busy = Lock()
    yield
    app.state.resources = None


app = FastAPI(
    title="Gerador Assistido de Minutas — TJMA",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)
app.add_middleware(SecurityBoundary)


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=MAX_CHARACTERS)
    macroclasse: str = Field(min_length=3, max_length=120)
    clean: bool = True


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Não ecoa o payload recebido para proteger dados processuais nos logs
    return JSONResponse({"detail": "Entrada inválida. Verifique os parâmetros enviados."}, 422)


@app.get("/health/live")
def live():
    return {"status": "alive"}


@app.get("/health/ready")
def ready():
    if getattr(app.state, "resources", None) is None:
        raise HTTPException(503, "Modelo de embeddings ou ChromaDB indisponível.")
    return {"status": "ready"}


def validar_macroclasse(macroclasse: str) -> None:
    if macroclasse not in pipeline.MACROCLASSES_VALIDAS:
        raise HTTPException(
            422,
            f"Macroclasse inválida. Opções permitidas: {', '.join(pipeline.MACROCLASSES_VALIDAS)}.",
        )


def guarded(operation):
    if not app.state.busy.acquire(blocking=False):
        raise HTTPException(
            429,
            "Serviço ocupado gerando outra minuta. Tente novamente em instantes.",
            headers={"Retry-After": "10"},
        )
    try:
        return operation()
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    except Exception:
        logging.exception("Falha interna durante a geração da minuta:")
        raise HTTPException(500, "Falha interna durante a geração da minuta.") from None
    finally:
        app.state.busy.release()


@app.post("/v1/generate")
def generate_from_text(payload: GenerateRequest):
    validar_macroclasse(payload.macroclasse)

    def operation():
        if not payload.text.strip():
            raise HTTPException(422, "O texto dos autos não pode estar vazio.")
        text, report = prepare_text(payload.text) if payload.clean else (payload.text, None)
        result = pipeline.gerar_minuta_assistida(text, payload.macroclasse, app.state.resources)
        result["preparation"] = asdict(report) if report else None
        result["review_required"] = True
        result["api_version"] = app.version
        return result

    return guarded(operation)


@app.post("/v1/generate/file")
def generate_from_file(
    file: UploadFile = File(...),
    macroclasse: str = Form(...),
    clean: bool = Form(True),
):
    validar_macroclasse(macroclasse)

    def operation():
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Arquivo excede o limite de 10 MiB.")
        text, report = process_document_bytes(file.filename or "", content, clean=clean)
        result = pipeline.gerar_minuta_assistida(text, macroclasse, app.state.resources)
        result["preparation"] = asdict(report) if report else None
        result["review_required"] = True
        result["api_version"] = app.version
        return result

    try:
        return guarded(operation)
    finally:
        file.file.close()