"""Загрузка, проверка и кеширование исходных файлов UCI."""

import hashlib
import logging
import os
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.config import ARCHIVE_NAME, CSV_NAME, UCI_SOURCE, DatasetSource

LOGGER = logging.getLogger(__name__)
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024


class DatasetError(ValueError):
    """Ошибка получения или проверки источника."""


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_checksum(content: bytes, expected: str, name: str) -> None:
    actual = sha256(content)
    if actual != expected:
        raise DatasetError(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")


def read_bank_member(archive: bytes, member: str = CSV_NAME) -> bytes:
    """Прочитать конкретный член вложенного ZIP без извлечения по путям архива."""
    try:
        with ZipFile(BytesIO(archive)) as outer:
            nested = outer.read("bank.zip")
        with ZipFile(BytesIO(nested)) as inner:
            if inner.namelist().count(member) != 1:
                raise DatasetError(f"Expected exactly one {member} in bank.zip")
            return inner.read(member)
    except (BadZipFile, KeyError, RuntimeError) as exc:
        raise DatasetError("Invalid Bank Marketing archive or nested bank.zip") from exc


def download_archive(url: str) -> bytes:
    LOGGER.info("Downloading %s", url)
    try:
        with urlopen(url, timeout=30) as response:
            content: bytes = response.read(MAX_ARCHIVE_BYTES + 1)
    except (OSError, HTTPException) as exc:
        raise DatasetError(f"Could not download UCI archive: {exc}") from exc
    if len(content) > MAX_ARCHIVE_BYTES:
        raise DatasetError("UCI archive exceeds the expected download size limit")
    return content


def ensure_dataset(
    cache_dir: Path, *, offline: bool = False, source: DatasetSource = UCI_SOURCE
) -> Path:
    archive_path = cache_dir / ARCHIVE_NAME
    csv_path = cache_dir / CSV_NAME
    archive_cached = archive_path.is_file()
    csv_cached = csv_path.is_file()
    if csv_cached:
        verify_checksum(csv_path.read_bytes(), source.csv_sha256, csv_path.name)
    if archive_cached:
        archive = archive_path.read_bytes()
    elif offline:
        raise DatasetError(f"Offline mode requires the cached archive: {archive_path}")
    else:
        archive = download_archive(source.url)
    verify_checksum(archive, source.archive_sha256, archive_path.name)
    if archive_cached and csv_cached:
        LOGGER.info("Using verified local cache at %s", cache_dir)
        return csv_path

    csv = read_bank_member(archive)
    verify_checksum(csv, source.csv_sha256, csv_path.name)
    if not archive_cached:
        write_atomic(archive_path, archive)
    if not csv_cached:
        write_atomic(csv_path, csv)
    return csv_path
