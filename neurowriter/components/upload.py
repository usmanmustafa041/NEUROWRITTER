from pathlib import Path
from fastapi import UploadFile
from ..config import settings
from .storage import FileStorageComponent


class EDFUploadComponent:
    def __init__(self, storage: FileStorageComponent) -> None:
        self.storage = storage

    async def save(self, upload: UploadFile) -> tuple[Path, int]:
        name = upload.filename or ""
        if Path(name).suffix.lower() != ".edf":
            raise ValueError("Unsupported file format. Please upload an EDF file.")
        destination = self.storage.eeg_path(name)
        size = 0
        try:
            with destination.open("wb") as handle:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise ValueError("EEG file exceeds the 50 MB upload limit.")
                    handle.write(chunk)
            if size < 256:
                raise ValueError("Selected file could not be processed.")
            return destination, size
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally:
            await upload.close()

