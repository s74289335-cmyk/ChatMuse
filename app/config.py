from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ChatMuse"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    embedding_backend: str = "hashed"  # "hashed" (offline) or "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 20
    chunk_size_words: int = 450
    chunk_overlap_words: int = 80
    top_k: int = 5
    # Chroma cosine distance: lower is more similar. Calibrate on your evaluation set.
    max_cosine_distance: float = 0.78
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
