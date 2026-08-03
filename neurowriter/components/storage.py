from pathlib import Path
from uuid import uuid4
from ..config import settings


class FileStorageComponent:
    def __init__(self) -> None:
        settings.eeg_dir.mkdir(parents=True, exist_ok=True)
        settings.report_dir.mkdir(parents=True, exist_ok=True)

    def eeg_path(self, original_name: str) -> Path:
        safe = Path(original_name).name.replace(" ", "_")
        return settings.eeg_dir / f"{uuid4().hex}_{safe}"

    def report_path(self, analysis_id: int) -> Path:
        return settings.report_dir / f"neurowriter-report-{analysis_id}.pdf"

