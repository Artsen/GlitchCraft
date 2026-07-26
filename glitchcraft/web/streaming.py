"""Bounded single-range HTTP streaming helpers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from flask import Response, request


def _parse_range(value: str, size: int) -> tuple[int, int]:
    if not value.startswith("bytes=") or "," in value:
        raise ValueError("Only one byte range is supported.")
    start_text, separator, end_text = value[6:].partition("-")
    if not separator or (not start_text and not end_text):
        raise ValueError("Invalid byte range.")
    if not start_text:
        length = int(end_text)
        if length <= 0:
            raise ValueError("Invalid suffix range.")
        start = max(0, size - length)
        return start, size - 1
    start = int(start_text)
    end = int(end_text) if end_text else size - 1
    if start < 0 or start >= size or end < start:
        raise ValueError("Unsatisfiable byte range.")
    return start, min(end, size - 1)


def stream_path(path: Path, *, mime_type: str, download_name: str) -> Response:
    size = path.stat().st_size
    range_value = request.headers.get("Range")
    start, end, status = 0, size - 1, 200
    if range_value:
        try:
            start, end = _parse_range(range_value, size)
            status = 206
        except (ValueError, TypeError):
            response = Response(status=416)
            response.headers["Content-Range"] = f"bytes */{size}"
            response.headers["Accept-Ranges"] = "bytes"
            return response
    length = end - start + 1

    def chunks() -> Iterator[bytes]:
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining:
                chunk = stream.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    response = Response(None if request.method == "HEAD" else chunks(), status, mimetype=mime_type)
    response.headers["Accept-Ranges"] = "bytes"
    response.headers["Content-Length"] = str(length)
    response.headers["Content-Disposition"] = f'inline; filename="{download_name}"'
    if status == 206:
        response.headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return response
