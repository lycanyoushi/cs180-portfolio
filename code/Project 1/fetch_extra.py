"""Download three original, full-resolution LoC separation scans and provenance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parent


def fetch(entry, output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / (entry["name"] + ".tif")
    if not destination.exists():
        request = urllib.request.Request(entry["download_url"], headers={"User-Agent": "CS180 educational image alignment project"})
        temporary = destination.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with temporary.open("rb") as stream:
            if stream.read(4) not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
                raise ValueError(f"Downloaded content for {entry['name']} is not a TIFF")
        temporary.replace(destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    result = dict(entry, file=destination.name, bytes=destination.stat().st_size, sha256=digest,
                  retrieved_utc=datetime.now(timezone.utc).isoformat(),
                  credit="Prokudin-Gorskii photograph collection, Library of Congress, Prints and Photographs Division",
                  rights="No known restrictions on publication; see the linked LoC item record.")
    print(f"Ready: {destination.name} ({result['bytes']:,} bytes)", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "extra")
    args = parser.parse_args()
    sources = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = list(pool.map(lambda source: fetch(source, args.output), sources))
    (args.output / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
