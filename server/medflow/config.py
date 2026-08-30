from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_PROJECT_ROOT = "/mnt/sda/yuyue/project"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=f"{DEFAULT_PROJECT_ROOT}/.env", extra="ignore", case_sensitive=False)

    app_name: str = "VesselTwin AI"
    environment: str = "development"
    auth_required: bool = False
    admin_username: str = "admin"
    admin_password: str = "change-me"
    jwt_secret: str = "change-this-secret"
    jwt_expire_minutes: int = 720
    refresh_expire_days: int = 7
    cookie_secure: bool = False
    allow_registration: bool = True

    # This project is intentionally deployable without Docker or root privileges.
    project_root: str = DEFAULT_PROJECT_ROOT
    database_url: str = f"sqlite:///{DEFAULT_PROJECT_ROOT}/data/vesseltwin.db"
    object_store_root: str = f"{DEFAULT_PROJECT_ROOT}/data/storage"
    job_data_root: str = f"{DEFAULT_PROJECT_ROOT}/data/jobs"
    log_root: str = f"{DEFAULT_PROJECT_ROOT}/logs"
    segmentation_timeout_seconds: int = 21600
    background_workers: int = 1

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_chat_model: str = ""
    llm_embedding_model: str = ""
    embedding_dimensions: int = 256
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origins(self) -> list[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]

    def ensure_local_directories(self) -> None:
        for value in (self.object_store_root, self.job_data_root, self.log_root):
            Path(value).mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            Path(self.database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
