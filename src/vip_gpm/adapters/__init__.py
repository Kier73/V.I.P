"""Adapters bridging vip_gpm with Structural-Vision, FileVisor, The Virtual Layer Stage 17, and G-CPU."""

from .filevisor_bridge import FileVisorRangeClient, default_http_transport

__all__ = [
    "FileVisorRangeClient",
    "default_http_transport",
]
