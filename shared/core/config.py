"""Settings for the offline app and the opt-in personal database runtime."""
from dataclasses import dataclass, field
import os
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Settings:
    execution: str = "offline_synthetic"
    chatbot_collection: str = "ch4_personal_policy_offline"
    recommend_collection: str = "ch4_personal_catalog_offline"
    batch_size: int = 100


settings = Settings()


@dataclass(frozen=True)
class LiveSettings:
    database_url: str = field(repr=False)
    chat_class: str
    chat_model: str
    embedding_class: str
    embedding_model: str
    reasoning_effort: str | None = None

    @classmethod
    def from_env(cls):
        names = ("CH4_DATABASE_URL", "CH4_CHAT_CLASS", "CH4_CHAT_MODEL",
                 "CH4_EMBEDDING_CLASS", "CH4_EMBEDDING_MODEL")
        values = [os.getenv(name, "").strip() for name in names]
        missing = [name for name, value in zip(names, values, strict=True) if not value]
        if missing:
            raise ValueError("필수 환경변수 누락: " + ", ".join(missing))
        values[0] = personal_database_url(values[0])
        return cls(*values, reasoning_effort=os.getenv("CH4_REASONING_EFFORT") or None)


def personal_database_url(value):
    value = value.replace("postgresql+psycopg://", "postgresql://", 1)
    try:
        url = urlsplit(value)
        valid = (url.scheme in {"postgresql", "postgres"} and url.hostname == "127.0.0.1"
                 and url.port == 5544 and url.path == "/ch4_personal" and not (url.query or url.fragment))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("CH4 전용 PostgreSQL(127.0.0.1:5544/ch4_personal)을 사용하세요.")
    return value
