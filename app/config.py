from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ChatMuse"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    embedding_backend: str = "auto"  # "auto" (local MiniLM, fallback hashed), "hashed"
    local_model_dir: str = "./models/all-MiniLM-L6-v2"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_path: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 20
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50
    top_k: int = 12
    selected_chunk_limit: int = 6
    # Cosine distance for the bundled MiniLM model (lower is more similar).
    # A permissive gate lets the passage selector + verifier decide relevance,
    # which avoids false abstentions on short or paraphrased questions.
    max_cosine_distance: float = 0.78
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
