"""Zero-dependency PEP 517 / PEP 660 build backend for offline `pip install --no-build-isolation -e .`."""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import zipfile

DIST_NAME = "event_alpha_bench"
VERSION = "1.0.0"
DIST_INFO = f"{DIST_NAME}-{VERSION}.dist-info"


def _record_line(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def _build_wheel_impl(wheel_directory: str, editable: bool) -> str:
    root = Path(__file__).resolve().parent
    wheel_name = f"{DIST_NAME}-{VERSION}-py3-none-any.whl"
    wheel_path = Path(wheel_directory) / wheel_name

    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: event-alpha-bench\n"
        f"Version: {VERSION}\n"
        "Summary: EventAlpha-CL Compositional Benchmark and Live Continual Learning Arena\n"
        "Requires-Python: >=3.10\n"
    ).encode("utf-8")
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: event-alpha-pep517\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")
    entry_points = "[console_scripts]\nevent-alpha = event_alpha.cli:main\n".encode("utf-8")

    records: list[str] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if editable:
            pth_bytes = (str(root) + "\n").encode("utf-8")
            zf.writestr(f"{DIST_NAME}.pth", pth_bytes)
            records.append(_record_line(f"{DIST_NAME}.pth", pth_bytes))
        else:
            for py_file in sorted((root / "event_alpha").rglob("*.py")):
                arc = py_file.relative_to(root).as_posix()
                raw = py_file.read_bytes()
                zf.writestr(arc, raw)
                records.append(_record_line(arc, raw))

        for name, blob in (
            (f"{DIST_INFO}/METADATA", metadata),
            (f"{DIST_INFO}/WHEEL", wheel_meta),
            (f"{DIST_INFO}/entry_points.txt", entry_points),
        ):
            zf.writestr(name, blob)
            records.append(_record_line(name, blob))

        records.append(f"{DIST_INFO}/RECORD,,")
        zf.writestr(f"{DIST_INFO}/RECORD", ("\n".join(records) + "\n").encode("utf-8"))

    return wheel_name


def build_wheel(wheel_directory: str, config_settings: dict | None = None, metadata_directory: str | None = None) -> str:
    return _build_wheel_impl(wheel_directory, editable=False)


def build_editable(wheel_directory: str, config_settings: dict | None = None, metadata_directory: str | None = None) -> str:
    return _build_wheel_impl(wheel_directory, editable=True)
