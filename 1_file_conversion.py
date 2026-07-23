"""
File Conversion — copy aiseason-document.txt into docs/ for ingestion.
Since our knowledge base is already a .txt file, this script simply copies
and cleans it into the docs/ directory that the ingestion pipeline expects.

Run: python 1_file_conversion.py
"""
import os
import re
from pathlib import Path

SOURCE_FILE = Path("aiseason-document.txt")
DOCS_DIR = Path("docs")


def clean_text(text):
    """Normalize whitespace: collapse runs of spaces/tabs and excess newlines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    print("=== File Conversion: aiseason-document.txt -> docs/ ===\n")

    # Ensure directories exist
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_FILE.exists():
        print(f"ERROR: Source file not found: {SOURCE_FILE}")
        print("Please ensure aiseason-document.txt is in the project root.")
        return

    # Read and clean the source text
    raw_text = SOURCE_FILE.read_text(encoding="utf-8")
    cleaned = clean_text(raw_text)

    # Write to docs/ directory
    output_path = DOCS_DIR / "aiseason_document.txt"
    output_path.write_text(cleaned, encoding="utf-8")

    print(f"Source: {SOURCE_FILE} ({len(raw_text)} chars)")
    print(f"Output: {output_path} ({len(cleaned)} chars)")
    print("\nDone. Clean text is ready in docs/ for ingestion.")


if __name__ == "__main__":
    main()
