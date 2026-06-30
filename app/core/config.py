from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "docugpt"
    postgres_user: str = "docugpt"
    postgres_password: str = "docugpt"
    minio_endpoint: str = "minio:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_secure: bool = False
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    llm_model: str = "gpt-4.1"
    embedding_model: str = "text-embedding-3-large"
    embedding_dims: int = 3072
    stream_default: bool = True
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    reranker_threshold: float = 0.5
    history_turns: int = 5

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    model_config = {"env_file": ".env"}


settings = Settings()
