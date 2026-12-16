"""PDF extraction with Docling: offline models, no OCR (version 1 supports digital PDFs only)."""

from pathlib import Path
from typing import Any

from docling_core.types.doc import DoclingDocument


class ExtractionError(RuntimeError):
    """Docling did not convert the whole document."""


class DoclingExtractor:
    """Converts PDFs with locally stored Docling models; the converter is created once."""

    def __init__(self, models_path: Path) -> None:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption

        if not models_path.is_dir():
            raise FileNotFoundError(f"Docling models folder not found: {models_path}")
        options = pipeline_options(models_path)
        self._converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    def __call__(self, pdf: Path) -> DoclingDocument:
        result = self._converter.convert(pdf, raises_on_error=False)
        check_conversion(result)
        return result.document


def pipeline_options(models_path: Path) -> Any:
    """Docling settings: local models, no OCR, table structure, always on the CPU.

    Docling's default device is "auto", which takes the GPU whenever Torch has CUDA (as the
    default Linux wheels do). The GPU stays free for the answer model, and imports behave the
    same on every machine.
    """
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    return PdfPipelineOptions(
        artifacts_path=models_path,
        do_ocr=False,
        do_table_structure=True,
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU),
    )


def check_conversion(result: Any) -> None:
    """Accept only a complete conversion; a partial one would be released with missing pages."""
    status = getattr(result.status, "name", str(result.status))
    if status != "SUCCESS":
        messages = "; ".join(str(getattr(e, "error_message", e)) for e in result.errors)
        raise ExtractionError(f"Docling conversion status {status}: {messages or 'no details'}")
