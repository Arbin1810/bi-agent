"""
API key generation, hashing, and lookup (Phase C2).

Keys are opaque high-entropy strings. Only the sha256 hash is stored;
the plaintext key is shown exactly once at issue time and cannot be
recovered. Lookup is by hash — a plaintext key never touches the DB.

Format: "bi_" + secrets.token_urlsafe(32)  →  ~46 chars, 256 bits.
The "bi_" prefix makes keys greppable in logs/leak scanners.
"""

from __future__ import annotations

import hashlib
import secrets

KEY_PREFIX = "bi_"
_PREFIX_LEN = 3


def generate_key() -> tuple[str, str]:
    """
    Return (plaintext, sha256_hex). The caller stores only the hash
    and returns the plaintext to the user exactly once.
    """
    plaintext = KEY_PREFIX + secrets.token_urlsafe(32)
    return plaintext, hash_key(plaintext)


def hash_key(plaintext: str) -> str:
    """sha256 hex digest of a plaintext key. Deterministic."""
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def looks_like_key(value: str) -> bool:
    """Cheap pre-check before a DB lookup. Not a security boundary —
    only a way to reject obviously-malformed Authorization headers
    without hitting the registry."""
    return bool(value) and value.startswith(KEY_PREFIX) and len(value) >= 20