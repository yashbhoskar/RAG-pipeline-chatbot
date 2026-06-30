from unittest.mock import MagicMock
from app.services.storage.minio_client import MinioStorage


def test_upload_pdf_builds_correct_key():
    mock_client = MagicMock()
    storage = MinioStorage(mock_client)
    key = storage.upload_pdf("doc-123", "contract.pdf", b"%PDF-fake")
    assert key == "doc-123/contract.pdf"
    mock_client.put_object.assert_called_once()


def test_ensure_buckets_creates_missing():
    mock_client = MagicMock()
    mock_client.bucket_exists.return_value = False
    storage = MinioStorage(mock_client)
    storage.ensure_buckets()
    assert mock_client.make_bucket.call_count == 2


def test_ensure_buckets_skips_existing():
    mock_client = MagicMock()
    mock_client.bucket_exists.return_value = True
    storage = MinioStorage(mock_client)
    storage.ensure_buckets()
    mock_client.make_bucket.assert_not_called()


def test_upload_artifact_uses_artifacts_bucket():
    mock_client = MagicMock()
    storage = MinioStorage(mock_client)
    key = storage.upload_artifact("doc-123", "page_1.png", b"fake-image", "image/png")
    assert key == "doc-123/page_1.png"
    call_args = mock_client.put_object.call_args
    assert call_args[0][0] == "docugpt-artifacts"
