from pydantic_settings import BaseSettings, SettingsConfigDict


class IngestionConfig(BaseSettings):
    # default matches docker-compose.yml; DATABASE_URL in .env overrides it
    # 127.0.0.1 not localhost: on Windows localhost tries IPv6 first and hangs against Docker's IPv4-only port
    database_url: str = (
        "postgresql+psycopg://postgres:postgres@127.0.0.1:5433/molecules"
    )
    page_size: int = 1000  # ChEMBL's maximum
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


ingestion_config = IngestionConfig()
