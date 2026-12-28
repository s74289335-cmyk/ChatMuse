from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "ChatMuse"
    # Groq cloud LLM (fast default) or any OpenAI-compatible local server (e.g. Ollama).
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    # Set LLM_BASE_URL to run against Ollama / LM Studio / any local OpenAI-compatible server,
    # e.g. http://localhost:11434/v1 — enables 100% free and private local inference.
    llm_base_url: str = ""
    llm_api_key: str = ""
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
    # Cosine distance (lower is more similar). A permissive gate lets the passage
    # selector and verifier decide relevance, avoiding false abstentions on short
    # or paraphrased questions.
    max_cosine_distance: float = 0.98
    # OCR for scanned PDFs (uses system tesseract binary when available).
    use_ocr: bool = True
    ocr_languages: str = "eng"  # e.g. "eng+hin+tam" for multilingual scanned pages
    # API protection / abuse prevention for public deployments.
    rate_limit_enabled: bool = True
    rate_limit_ask_per_min: int = 12
    rate_limit_upload_per_min: int = 6
    admin_api_key: str = ""  # optional X-Admin-Key to list/manage all users' documents
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
