"""Write tiny, deterministic text PDFs without extra dependencies (Helvetica, one line per Tj).

Also defines the text of the synthetic example PDF. Regenerate it with:

    python tests/pdf_helpers.py examples/synthetic_corpus/beacon_tower_manual.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

BEACON_MANUAL_PAGES: list[list[str]] = [
    [
        "Beacon Tower Mk II - Operator Manual",
        "Fictional device; synthetic test document for this repository.",
        "",
        "Overview",
        "The Beacon Tower Mk II is a solar powered harbour lamp. Its rotating lens",
        "completes one turn every 8 seconds and the light is visible for 22 nautical miles.",
        "The tower is controlled from the keeper panel at the base of the stairs.",
    ],
    [
        "Maintenance",
        "Replace the lamp filter every 400 operating hours.",
        "Calibrate the wind sensor once a month; the calibration code is BX-77.",
        "If the main supply fails, the emergency battery keeps the lamp running for 36 hours.",
        "Grease the lens bearing with marine grease after every storm season.",
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    """Return the bytes of a PDF with one text page per entry in ``pages`` (ASCII/Latin-1 text)."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            "<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages))) + "]"
            f" /Count {len(pages)} >>"
        ).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, lines in enumerate(pages):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
            ).encode()
        )
        ops = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"] + [f"({_escape(line)}) Tj T*" for line in lines] + ["ET"]
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def write_pdf(path: Path, pages: list[list[str]]) -> Path:
    path.write_bytes(build_pdf(pages))
    return path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "examples/synthetic_corpus/beacon_tower_manual.pdf")
    write_pdf(target, BEACON_MANUAL_PAGES)
    print(f"wrote {target}")
