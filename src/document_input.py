import io
import re
import unicodedata
from dataclasses import dataclass
from pypdf import PdfReader

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB


@dataclass
class PreparationReport:
    source_type: str
    pages_extracted: int
    original_chars: int
    cleaned_chars: int


def prepare_text(text: str) -> tuple[str, PreparationReport]:
    original_len = len(text)
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\x00", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    report = PreparationReport(
        source_type="text",
        pages_extracted=0,
        original_chars=original_len,
        cleaned_chars=len(cleaned),
    )
    return cleaned, report


def process_document_bytes(
    filename: str, content: bytes, clean: bool = True
) -> tuple[str, PreparationReport]:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "pdf":
        try:
            reader = PdfReader(io.BytesIO(content))
            pages_text = [page.extract_text() or "" for page in reader.pages]
            raw_text = "\n\n".join(pages_text)
            num_pages = len(reader.pages)
        except Exception as exc:
            raise ValueError("Arquivo PDF corrompido ou ilegível.") from exc

        if not raw_text.strip():
            raise ValueError("O PDF não possui camada de texto pesquisável (OCR necessário).")
    elif ext == "txt":
        raw_text = content.decode("utf-8", errors="replace")
        num_pages = 1
    else:
        raise ValueError("Formato não suportado. Envie um arquivo .pdf ou .txt.")

    if clean:
        final_text, report = prepare_text(raw_text)
        report.source_type = ext
        report.pages_extracted = num_pages
        return final_text, report

    report = PreparationReport(
        source_type=ext,
        pages_extracted=num_pages,
        original_chars=len(raw_text),
        cleaned_chars=len(raw_text),
    )
    return raw_text, report