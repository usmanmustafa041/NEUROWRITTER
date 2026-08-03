from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("NEUROWRITER_DATA_DIR", BASE_DIR / "data"))
    max_upload_bytes: int = 50 * 1024 * 1024
    segment_seconds: int = 10
    target_frequency: int = 128
    highpass_hz: float = 0.5
    lowpass_hz: float = 40.0
    lime_samples: int = int(os.getenv("NEUROWRITER_LIME_SAMPLES", "300"))
    model_path: str | None = os.getenv("NEUROWRITER_MODEL_PATH", str(BASE_DIR / "models" / "chbmit_cnn.npz"))
    session_secret: str = os.getenv("NEUROWRITER_SESSION_SECRET", "change-me-in-production")
    environment: str = os.getenv("NEUROWRITER_ENV", "development")
    admin_username: str = os.getenv("NEUROWRITER_ADMIN_USERNAME", "admin")
    admin_password: str = os.getenv("NEUROWRITER_ADMIN_PASSWORD", "admin123")
    session_max_age: int = 8 * 60 * 60

    @property
    def secure_cookies(self) -> bool:
        return self.environment.lower() == "production"

    def validate_security(self) -> None:
        if self.secure_cookies and (self.session_secret == "change-me-in-production" or len(self.session_secret) < 32):
            raise RuntimeError("Production requires NEUROWRITER_SESSION_SECRET with at least 32 characters.")
        if self.secure_cookies and self.admin_password == "admin123":
            raise RuntimeError("Production requires a non-default NEUROWRITER_ADMIN_PASSWORD.")

    @property
    def eeg_dir(self) -> Path:
        return self.data_dir / "eeg"

    @property
    def report_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{(self.data_dir / 'neurowriter.db').as_posix()}"


settings = Settings()
