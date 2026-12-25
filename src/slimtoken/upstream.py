"""Upstream endpoint resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

@dataclass
class Upstream:
    """Parsed upstream endpoint (scheme, host, port, TLS flag)."""
    scheme: str
    host: str
    port: int
    tls: bool
    path: str = ""

    @property
    def base_url(self) -> str:
        """Base URL string for this upstream."""
        return f"{self.scheme}://{self.host}:{self.port}{self.path}"

    @classmethod
    def from_env(cls, default: str = "http://127.0.0.1:8080") -> "Upstream":
        """Parse SLIMTOKEN_UPSTREAM (or a default) into an Upstream."""
        url = os.environ.get("SLIMTOKEN_UPSTREAM", default)
        p = urlparse(url if "://" in url else f"http://{url}")
        scheme = (p.scheme or "http").lower()
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if scheme == "https" else 80)
        return cls(scheme=scheme, host=host, port=port, tls=(scheme == "https"),
                   path=p.path.rstrip("/"))
