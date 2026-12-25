"""slimtoken: a token-optimization layer for LLM requests."""
__version__ = "1.0.0"

from .pipeline import MinifyConfig, MinifyStats, minify_request

__all__ = ["MinifyConfig", "MinifyStats", "minify_request"]
