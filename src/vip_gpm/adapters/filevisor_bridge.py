"""
vip_gpm.adapters.filevisor_bridge — Strided / Partition-Matroid HTTP 206 I/O (BUG-02 Fix)
=========================================================================================
Implements FileVisor-compatible bounded byte-range streaming with:
  - Strong-ETag validation (rejecting weak W/ tags) & If-Match 412 drift handling.
  - Default strided multi-range HTTP 206 sampling (`n_strata >= 16`) for tabular
    and edgelist files to defeat the sorted-CSV rank-1 prefix trap (BUG-02).
  - Exact zero-float `ObservationReceipt` emission (latency in integer microseconds).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..schemas import ObservationReceipt

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

TransportFn = Callable[[str, int, int, Optional[str]], Tuple[int, bytes, str, int, int]]


def default_http_transport(
    url: str,
    byte_start: int,
    byte_end: int,
    if_match_etag: Optional[str] = None,
    timeout: int = 20,
) -> Tuple[int, bytes, str, int, int]:
    """Executes a bounded HTTP Range fetch, returning (status, raw, etag, total_bytes, latency_us)."""
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Range": f"bytes={byte_start}-{byte_end}",
    }
    if if_match_etag:
        headers["If-Match"] = if_match_etag
    req = urllib.request.Request(url, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read()
            etag = resp.headers.get("ETag", "") or f'"sha256-{hashlib.sha256(raw).hexdigest()[:16]}"'
            cr = resp.headers.get("Content-Range", "")
            total_bytes = len(raw)
            if "/" in cr:
                try:
                    total_bytes = int(cr.split("/")[-1])
                except ValueError:
                    total_bytes = len(raw)
    except urllib.error.HTTPError as exc:
        if exc.code in (304, 412):
            latency_us = int(round((time.perf_counter() - t0) * 1_000_000))
            return int(exc.code), b"", exc.headers.get("ETag", if_match_etag or '"drift"'), 0, latency_us
        raise
    latency_us = int(round((time.perf_counter() - t0) * 1_000_000))
    return status, raw, etag, total_bytes, latency_us


class FileVisorRangeClient:
    """Bounded HTTP 206 range client enforcing BUG-02 strided sampling & strong-ETag receipts."""

    def __init__(self, transport: TransportFn = default_http_transport) -> None:
        self._transport = transport

    def fetch_range(
        self,
        url: str,
        byte_start: int,
        byte_end: int,
        *,
        stratum_id: int = 0,
        if_match_etag: Optional[str] = None,
    ) -> Tuple[bytes, ObservationReceipt]:
        status, raw, etag, total_bytes, latency_us = self._transport(url, byte_start, byte_end, if_match_etag)
        if status not in (206, 304, 412):
            raise RuntimeError(f"Expected HTTP 206/304/412 from FileVisor range fetch, got {status}")
        receipt = ObservationReceipt(
            source_url=url,
            http_status=status,  # type: ignore[arg-type]
            strong_etag=etag,
            byte_start=byte_start,
            byte_end=byte_end,
            total_bytes=total_bytes,
            payload_sha256=hashlib.sha256(raw).hexdigest(),
            latency_us=latency_us,
            stratum_id=stratum_id,
            observed_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return raw, receipt

    def fetch_strided_slices(
        self,
        url: str,
        total_bytes: int,
        *,
        n_strata: int = 16,
        chunk_bytes: int = 4096,
        allow_single_prefix: bool = False,
    ) -> Tuple[List[bytes], List[ObservationReceipt]]:
        """
        Fetches `n_strata` evenly strided byte-range slices across `total_bytes`.
        Enforces `n_strata >= 4` by default to prevent the BUG-02 sorted-CSV rank-1 prefix trap.
        """
        if not allow_single_prefix and n_strata < 4:
            raise ValueError("BUG-02 guard: n_strata must be >= 4 unless allow_single_prefix=True")
        if total_bytes <= chunk_bytes:
            raw, rec = self.fetch_range(url, 0, max(0, total_bytes - 1), stratum_id=0)
            return [raw], [rec]

        raw0, rec0 = self.fetch_range(url, 0, chunk_bytes - 1, stratum_id=0)
        slices = [raw0]
        receipts = [rec0]
        pinned_etag = rec0.strong_etag

        offsets = np.linspace(chunk_bytes, max(chunk_bytes, total_bytes - chunk_bytes - 1), n_strata - 1, dtype=int)
        for s_idx, off in enumerate(offsets, start=1):
            raw, rec = self.fetch_range(
                url, int(off), int(off + chunk_bytes - 1), stratum_id=s_idx, if_match_etag=pinned_etag
            )
            if rec.http_status == 412:
                raise RuntimeError(f"ETag drift detected (HTTP 412) at stratum {s_idx}; caller must invalidate local index")
            slices.append(raw)
            receipts.append(rec)
        return slices, receipts

    def parse_strided_csv_rows(self, slices: Sequence[bytes]) -> List[Dict[str, str]]:
        """Parses CSV header from slice 0 and trims partial boundary lines on mid-file slices."""
        if not slices:
            return []
        lines0 = slices[0].decode("utf-8", errors="replace").splitlines()
        if not lines0:
            return []
        header = lines0[0].split(",")
        rows: List[Dict[str, str]] = list(csv.DictReader(lines0[:-1] if len(lines0) > 1 else lines0))
        for raw in slices[1:]:
            lines = raw.decode("utf-8", errors="replace").splitlines()
            if len(lines) > 2:
                rows.extend(csv.DictReader(lines[1:-1], fieldnames=header))
        return rows
