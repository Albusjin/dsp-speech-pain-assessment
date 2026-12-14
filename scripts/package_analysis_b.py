"""Package analysis source files and documented entry points without local data."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "analysis-b-1.3.0"


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    required = ["requirements.txt", "docs/ANALYSIS_B.md", "docs/ANALYSIS_B_SERVER.md",
                "docs/tame_b394f4c.sha256", "scripts/analysis_b_server.py", "scripts/make_ab_fixture.py"]
    source = [p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")]
    included = {name: (ROOT / name).read_bytes() for name in sorted([*required, *source])}
    files = {name: hashlib.sha256(data).hexdigest() for name, data in included.items()}
    manifest = {"package_version": RELEASE, "files": files,
                "content_sha256": hashlib.sha256(json.dumps(
                    files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path, data in included.items():
            archive.writestr(path, data)
        archive.writestr("release.json", json.dumps(manifest, indent=2) + "\n")
    print(f"{RELEASE}: {args.output} [{manifest['content_sha256']}]")


if __name__ == "__main__":
    cli()
