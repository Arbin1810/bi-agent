from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    # ----- LLM -----
    openai_api_key: str = "ollama-local"          # ignored by Ollama; required by SDK
    openai_model: str = "llama3.1"                # must match `ollama list`
    openai_embedding_model: str = "nomic-embed-text"  # Ollama embedding model (see note)
    openai_base_url: str = "http://localhost:11434/v1"  # default to Ollama

    # ----- Database -----
    database_url: str = ""                        # empty => CSV mode

    # ----- Storage -----
    storage_path: str = "./storage"
    max_upload_size_mb: int = 100
    log_level: str = "INFO"

    @property
    def uploads_dir(self) -> Path:
        p = Path(self.storage_path) / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_dir(self) -> Path:
        p = Path(self.storage_path) / "reports"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def charts_dir(self) -> Path:
        p = Path(self.storage_path) / "charts"
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ----- Phase B: multi-tenancy (additive) -----
    @property
    def tenants_dir(self) -> Path:
        """
        Root for per-tenant data. The DEFAULT_TENANT_ID ('default')
        does NOT use this directory — it maps to the legacy paths
        (data/transactions.csv, storage/reports/, storage/charts/)
        so existing tests and scripts are unaffected.
        """
        p = Path(self.storage_path) / "tenants"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()