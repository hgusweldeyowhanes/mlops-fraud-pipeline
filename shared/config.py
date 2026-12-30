from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap: str = "localhost:9092"
    redis_url: str = "redis://localhost:6379/0"
    postgres_url: str = "postgresql+psycopg://mlops:mlops@localhost:5432/mlops"
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_name: str = "fraud_classifier"

    # Kafka topics
    topic_transactions: str = "transactions"
    topic_predictions: str = "predictions"
    topic_retrain: str = "retrain"
    topic_dlq: str = "transactions_dlq"
    topic_feedback: str = "feedback"

    # Drift detection thresholds
    psi_threshold: float = 0.25
    psi_max_threshold: float = 0.30
    ks_threshold: float = 0.20
    js_threshold: float = 0.15
    min_drifted_features: int = 2
    concept_drift_auc_drop: float = 0.08
    concept_drift_brier_max: float = 0.25
    retrain_cooldown_sec: int = 120

    # Serving & decisioning
    serving_url: str = "http://serving:8080"
    review_threshold: float = 0.35
    block_threshold: float = 0.70
    shadow_enabled: bool = True
    shadow_sample_rate: float = 1.0
    api_key: str = ""
    prediction_log_enabled: bool = True
    online_redis_timeout_sec: float = 0.25
    publish_feedback_to_kafka: bool = False

    # Cost-sensitive threshold optimization & promotion gates
    fp_cost: float = 5.0
    fn_cost: float = 100.0
    max_fpr_target: float = 0.05
    champion_auc_tolerance: float = 0.02
    champion_pr_auc_tolerance: float = 0.03
    champion_brier_tolerance: float = 0.02
    feedback_weight: float = 2.5

    # Stream processor circuit breaker
    cb_failure_threshold: int = 5
    cb_recovery_sec: float = 30.0


settings = Settings()
