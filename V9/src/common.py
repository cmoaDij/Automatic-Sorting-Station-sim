"""Project root and file fingerprint."""

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()
