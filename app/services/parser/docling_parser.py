import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.document_converter import DocumentConverter, PdfFormatOption


@dataclass
class ImageArtifact:
    page_num: int
    data: bytes
    mime_type: str = "image/png"


@dataclass
class ParseResult:
    markdown: str
    pages: int
    images: list[ImageArtifact] = field(default_factory=list)


class DoclingParser:
    def __init__(self):
        device = AcceleratorDevice.CUDA if torch.cuda.is_available() else AcceleratorDevice.CPU

        pipeline_options = PdfPipelineOptions(
            accelerator_options=AcceleratorOptions(num_threads=4, device=device),
            do_table_structure=True,
            table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE),
            generate_picture_images=True,
            images_scale=2.0,
            do_ocr=True,
        )

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend,  # avoids docling-parse v4 pydantic bug
                )
            }
        )

    def parse(self, pdf_bytes: bytes) -> ParseResult:
        # Write to a temp file — converter.convert(Path) is the stable API
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = Path(tmp.name)

        try:
            result = self.converter.convert(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        doc = result.document
        markdown = doc.export_to_markdown()

        if hasattr(doc, "num_pages") and callable(doc.num_pages):
            pages = doc.num_pages()
        elif hasattr(doc, "pages"):
            pages = len(doc.pages)
        else:
            pages = 0

        images: list[ImageArtifact] = []
        for page in getattr(doc, "pages", []):
            img = getattr(page, "image", None)
            if img is not None:
                img_bytes = img.tobytes() if hasattr(img, "tobytes") else bytes(img)
                images.append(ImageArtifact(page_num=page.page_no, data=img_bytes))

        return ParseResult(markdown=markdown, pages=pages, images=images)
