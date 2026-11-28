"""개인 CH4 준비본. .env/키를 읽지 않으며 실제 외부 실행을 지원하지 않는다."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    execution: str = "offline_synthetic"
    chatbot_collection: str = "ch4_personal_policy_offline"
    recommend_collection: str = "ch4_personal_catalog_offline"
    batch_size: int = 100


settings = Settings()
