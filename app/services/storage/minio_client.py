import io
from minio import Minio

RAW_BUCKET = "docugpt-raw"
ARTIFACTS_BUCKET = "docugpt-artifacts"


class MinioStorage:
    def __init__(self, client: Minio):
        self.client = client

    def ensure_buckets(self) -> None:
        for bucket in [RAW_BUCKET, ARTIFACTS_BUCKET]:
            if not self.client.bucket_exists(bucket):
                self.client.make_bucket(bucket)

    def upload_file(self, bucket: str, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.client.put_object(bucket, key, io.BytesIO(data), len(data), content_type=content_type)
        return key

    def get_file(self, bucket: str, key: str) -> bytes:
        response = self.client.get_object(bucket, key)
        try:
            return response.read()
        finally:
            response.close()

    def upload_pdf(self, doc_id: str, filename: str, data: bytes) -> str:
        key = f"{doc_id}/{filename}"
        return self.upload_file(RAW_BUCKET, key, data, "application/pdf")

    def upload_artifact(self, doc_id: str, name: str, data: bytes, content_type: str) -> str:
        key = f"{doc_id}/{name}"
        return self.upload_file(ARTIFACTS_BUCKET, key, data, content_type)
