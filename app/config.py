from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ChatMuse"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    embedding_backend: str = "hashed"  # "hashed" (offline) or "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 20
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50
    top_k: int = 8
    # Permissive cutoff for the offline hashed embedder; relevance is enforced by
    # the strict generator + verifier agents. Tighten (~0.75) for sentence-transformers.
    max_cosine_distance: float = 0.98
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
