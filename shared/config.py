from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap: str = "localhost:9092"
    redis_url: str = "redis://localhost:6379/0"
    postgres_url: str = "postgresql+psycopg://mlops:mlops@localhost:5432/mlops"
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "fraud_classifier"
    topic_transactions: str = "transactions"
    topic_predictions: str = "predictions"
    topic_retrain: str = "retrain"
    topic_dlq: str = "transactions_dlq"
    topic_feedback: str = "feedback"
    psi_threshold: float = 0.25
    ks_threshold: float = 0.20
    retrain_cooldown_sec: int = 120
    serving_url: str = "http://serving:8080"
    review_threshold: float = 0.35
    block_threshold: float = 0.70
    champion_auc_tolerance: float = 0.02


settings = Settings()
