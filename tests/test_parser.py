from unittest.mock import MagicMock, patch
from app.services.parser.docling_parser import DoclingParser, ParseResult, ImageArtifact


def test_parse_returns_parse_result():
    with patch("app.services.parser.docling_parser.DocumentConverter") as MockConverter:
        mock_doc = MagicMock()
        mock_doc.export_to_markdown.return_value = "# Contract\n\nThis is a contract."
        mock_doc.num_pages.return_value = 3
        mock_doc.pages = []
        mock_result = MagicMock()
        mock_result.document = mock_doc
        MockConverter.return_value.convert.return_value = mock_result

        parser = DoclingParser()
        result = parser.parse(b"%PDF-fake-content")

    assert isinstance(result, ParseResult)
    assert result.markdown == "# Contract\n\nThis is a contract."
    assert result.pages == 3
    assert result.images == []


def test_parse_extracts_page_images():
    with patch("app.services.parser.docling_parser.DocumentConverter") as MockConverter:
        mock_page = MagicMock()
        mock_page.page_no = 1
        mock_page.image.tobytes.return_value = b"fake-image-bytes"

        mock_doc = MagicMock()
        mock_doc.export_to_markdown.return_value = "content"
        mock_doc.num_pages.return_value = 1
        mock_doc.pages = [mock_page]

        mock_result = MagicMock()
        mock_result.document = mock_doc
        MockConverter.return_value.convert.return_value = mock_result

        parser = DoclingParser()
        result = parser.parse(b"%PDF-fake")

    assert len(result.images) == 1
    assert isinstance(result.images[0], ImageArtifact)
    assert result.images[0].page_num == 1
    assert result.images[0].data == b"fake-image-bytes"


def test_parse_handles_missing_num_pages():
    with patch("app.services.parser.docling_parser.DocumentConverter") as MockConverter:
        mock_doc = MagicMock(spec=["export_to_markdown", "pages"])
        mock_doc.export_to_markdown.return_value = "content"
        mock_doc.pages = []

        mock_result = MagicMock()
        mock_result.document = mock_doc
        MockConverter.return_value.convert.return_value = mock_result

        parser = DoclingParser()
        result = parser.parse(b"%PDF-fake")

    assert result.pages == 0
