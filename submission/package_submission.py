"""Create a clean, reproducible project ZIP from the current repository."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "submission/ReTrace-MAMR_Submission.zip"
EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "rudra_wheels", "node_modules"}
EXCLUDED_NAMES = {OUTPUT.name, ".DS_Store"}


def main():
    with ZipFile(OUTPUT, "w", ZIP_DEFLATED, compresslevel=7) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file() or path.name in EXCLUDED_NAMES:
                continue
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDED_DIRS for part in relative.parts):
                continue
            archive.write(path, Path("ReTrace-MAMR") / relative)
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
