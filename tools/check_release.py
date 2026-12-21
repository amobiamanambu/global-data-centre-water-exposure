"""Fail when private data or working-document artefacts enter the code repository."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BLOCKED_SUFFIXES = {
    ".docx",
    ".gpkg",
    ".nc",
    ".nc4",
    ".parquet",
    ".shp",
    ".tif",
    ".tiff",
    ".xlsx",
}
BLOCKED_PARTS = {"data/raw", "data/interim", "data/processed", "data/external"}
MAX_BYTES = 10 * 1024 * 1024


def main() -> None:
    problems: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or ".venv" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            problems.append(f"blocked file type: {relative}")
        if any(relative == part or relative.startswith(f"{part}/") for part in BLOCKED_PARTS):
            problems.append(f"blocked data directory: {relative}")
        if path.stat().st_size > MAX_BYTES:
            problems.append(f"file exceeds 10 MB: {relative}")
        if path.suffix.lower() in {".py", ".md", ".sh", ".toml", ".yml", ".yaml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "/" + "Users/" in text or "One" + "Drive-" in text:
                problems.append(f"local private path in: {relative}")

    if problems:
        raise SystemExit("Public-release audit failed:\n- " + "\n- ".join(sorted(problems)))
    print("Public-release audit passed: no research data or local private paths found.")


if __name__ == "__main__":
    main()
