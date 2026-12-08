"""Restore the image inputs and document their provenance.

Run `python fetch_data.py` before main.py if data/ is missing. Existing inputs
are kept so an offline copy remains reproducible. Downloaded content is checked
as an image/archive before it can become an input. No project solution code is
downloaded or executed. See sources.json for exact URLs and input SHA-256s.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REFERENCE = DATA / "reference"
ASSIGNMENT = "https://cal-cs180.github.io/fa26/hw/proj2/"
HYBRID = "https://courses.engr.illinois.edu/cs498dh/fa2011/projects/hybrid/hybrid.zip"
SKIMAGE_DOC = "https://scikit-image.org/docs/0.23.x/api/skimage.data.html"
OPENCV = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/"
FULL_MOON = "https://svs.gsfc.nasa.gov/vis/a000000/a005000/a005048/phase_full.1571_print.jpg"
PROJECT0_PHOTOS = "https://musical-scone-86c87c.netlify.app/assets/img/"
PREPARED_BASE = "https://musical-scone-86c87c.netlify.app/project2/source-inputs/"
# JPEG encoders vary across Pillow builds (IJG JPEG versus libjpeg-turbo).
# These are the exact prepared inputs used for the published experiments.
# Their upstream origins remain documented separately in sources.json.
PREPARED_HASHES = {
    "derek.jpg": "23595c14d0acf9195dcdfa522c069fedcc50592fe999ef4fe794ce9e5982a20f",
    "nutmeg.jpg": "6ef66de66a5778f96733d7cdd530f7f574eeba9745855a6b0268026773b876dd",
    "astronaut.jpg": "e4dc902d47d4cf9fba053b42b141cea9dc0a33052e4955e43b44f762fd597c5e",
    "coffee.jpg": "158a8870d32b0235da180d64c8ca09666dedcedfda4aa4dbc70167448459dfd1",
}


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "CS180-Project2-data/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def save_image(name: str, content: bytes, max_size: int | None = None) -> None:
    with Image.open(io.BytesIO(content)) as original:
        original.load()  # Reject error pages masquerading as an image.
        if max_size is None:
            (DATA / name).write_bytes(content)
        else:
            original.thumbnail((max_size, max_size))
            original.convert("RGB").save(DATA / name, quality=95)


def restore_prepared(name: str, expected_hash: str | None = None) -> None:
    """Restore byte-identical input, checking its hash before touching the cache."""
    expected = expected_hash or PREPARED_HASHES[name]
    content = download(PREPARED_BASE + name)
    observed = hashlib.sha256(content).hexdigest()
    if observed != expected:
        raise ValueError(f"Prepared input hash mismatch: {name}. Existing data was preserved.")
    save_image(name, content)


def build_inputs() -> list[dict]:
    DATA.mkdir(exist_ok=True)
    REFERENCE.mkdir(exist_ok=True)
    records = []
    manifest_path = ROOT / "sources.json"
    expected_hashes = {}
    previous_records = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_hashes = {item["file"]: item["sha256"] for item in previous["sources"]}
        previous_records = {item["file"]: item for item in previous["sources"]}

    def record(name, title, source, credit, processing="Unmodified source bytes", **extra):
        if name in PREPARED_HASHES:
            extra["prepared_url"] = PREPARED_BASE + name
        records.append(dict(file="data/" + name, title=title, source_url=source,
                            credit=credit, processing=processing, **extra))

    # Keep supplied photographs in their existing resolution. The alias names
    # are the canonical inputs used by main.py.
    local = [
        ("part1-close.jpg", "portrait_close.jpg", "Close portrait from Project 0"),
        ("part1-distance.jpg", "portrait_distance.jpg", "Distance portrait from Project 0"),
        ("part2-wide.jpg", "architecture_wide.jpg", "Wide architecture photograph from Project 0"),
        ("part2-zoomed.jpg", "architecture_zoomed.jpg", "Zoomed architecture photograph from Project 0"),
    ]
    for source, name, title in local:
        relative = "../Project 0/assets/img/" + source
        if not (DATA / name).exists():
            if (ROOT / relative).exists():
                shutil.copy2(ROOT / relative, DATA / name)
            else:
                save_image(name, download(PROJECT0_PHOTOS + source))
        record(name, title, PROJECT0_PHOTOS + source, "Ang Cheng Jun, Lucas; original Project 0 photograph, reused from the workspace or its published project site.",
               local_source=relative)
    for name, source in [("portrait.jpg", "portrait_distance.jpg"), ("architecture.jpg", "architecture_wide.jpg")]:
        if not (DATA / name).exists():
            shutil.copy2(DATA / source, DATA / name)
        record(name, "Canonical alias of " + source, None, "Existing Project 0 workspace photograph.",
               local_source="data/" + source)

    direct = [
        ("taj.jpg", ASSIGNMENT + "files/taj.jpg", "Taj Mahal", "Berkeley CS180 Project 2 supplied image."),
        ("apple.jpg", OPENCV + "apple.jpg", "Apple", "Classic multiresolution blending teaching image, official OpenCV sample mirror."),
        ("orange.jpg", OPENCV + "orange.jpg", "Orange", "Classic multiresolution blending teaching image, official OpenCV sample mirror."),
        ("full_moon.jpg", FULL_MOON, "Full Moon visualization", "NASA Scientific Visualization Studio / Ernie Wright; lunar data from LRO.")
    ]
    for name, url, title, credit in direct:
        if not (DATA / name).exists():
            save_image(name, download(url))
        record(name, title, url, credit)

    # Illinois is the original source acknowledged by the Berkeley assignment.
    archive_path = REFERENCE / "hybrid.zip"
    if not archive_path.exists():
        content = download(HYBRID)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            archive.getinfo("DerekPicture.jpg")
            archive.getinfo("nutmeg.jpg")
        archive_path.write_bytes(content)
    with zipfile.ZipFile(archive_path) as archive:
        for member, name, title in [("DerekPicture.jpg", "derek.jpg", "Derek"), ("nutmeg.jpg", "nutmeg.jpg", "Nutmeg")]:
            original = archive.read(member)
            original_hash = hashlib.sha256(original).hexdigest()
            expected_original = previous_records.get("data/" + name, {}).get("original_sha256")
            if expected_original and original_hash != expected_original:
                raise ValueError(f"Upstream archive member hash mismatch: {member}.")
            if not (DATA / name).exists():
                restore_prepared(name, expected_hashes.get("data/" + name))
            record(name, title, HYBRID, "Derek Hoiem / University of Illinois computational photography course.",
                   "Archive image resized preserving aspect ratio to maximum dimension 1000; JPEG quality 95.",
                   archive_member=member, original_sha256=original_hash)

    from skimage import data as sample_data
    import skimage
    samples = [
        ("camera", "cameraman.png", "Cameraman", "Standard camera test image distributed by scikit-image."),
        ("astronaut", "astronaut.jpg", "Astronaut Eileen Collins", "NASA via scikit-image; public domain per scikit-image documentation."),
        ("moon", "moon.jpg", "Lunar surface", "Standard lunar surface test image distributed by scikit-image; not a full-disk image."),
        ("coffee", "coffee.jpg", "Coffee cup", "Rachel Michetti, courtesy of Pikolo Espresso Bar; CC0 per scikit-image documentation."),
    ]
    for function, name, title, credit in samples:
        if not (DATA / name).exists():
            if name in PREPARED_HASHES:
                restore_prepared(name, expected_hashes.get("data/" + name))
            else:
                im = Image.fromarray(getattr(sample_data, function)())
                im.save(DATA / name, **({"quality": 95} if name.endswith(".jpg") else {}))
        preparation_version = previous_records.get("data/" + name, {}).get("package_version", "0.23.2" if name in PREPARED_HASHES else skimage.__version__)
        record(name, title, SKIMAGE_DOC + "#skimage.data." + function, credit,
               "Loaded via skimage.data." + function + "(); saved as " + ("JPEG quality 95" if name.endswith(".jpg") else "lossless PNG"),
               package="scikit-image", package_version=preparation_version)

    for item in records:
        path = ROOT / item["file"]
        item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = expected_hashes.get(item["file"])
        if expected and item["sha256"] != expected:
            raise ValueError(f"Input hash does not match sources.json: {path}. "
                             "The source may have changed; the existing manifest was preserved.")
        item["bytes"] = path.stat().st_size
        with Image.open(path) as image:
            item["width"], item["height"] = image.size
        if item["bytes"] >= 800_000:
            raise ValueError(f"Input exceeds assignment's suggested 0.8 MB: {path}")
    return records


def contact_sheet(records: list[dict]) -> None:
    sheet = Image.new("RGB", (1000, 280 * ((len(records) + 3) // 4)), (236, 236, 230))
    draw = ImageDraw.Draw(sheet)
    for i, record in enumerate(records):
        with Image.open(ROOT / record["file"]) as original:
            im = original.convert("RGB")
        im.thumbnail((240, 242))
        x, y = i % 4 * 250, i // 4 * 280
        sheet.paste(im, (x + (250 - im.width) // 2, y))
        draw.text((x + 8, y + 248), Path(record["file"]).name, fill=(0, 0, 0))
    sheet.save(REFERENCE / "contact_sheet.jpg", quality=92)


def main() -> None:
    records = build_inputs()
    manifest = {
        "assignment_url": ASSIGNMENT,
        "submission_instructions_url": "https://cal-cs180.github.io/fa26/hw/submitting.html",
        "provenance_note": "Custom results are newly selected combinations of existing workspace photographs and credited reference images. Not all source photographs were taken by the student.",
        "fallback_note": "The assignment's old inst.eecs.berkeley.edu cameraman/spline links returned HTML, and its Google Drive hybrid archive required sign-in. Cameraman uses scikit-image; apple/orange use official OpenCV mirrors; Derek/Nutmeg use the original Illinois course archive.",
        "sources": records,
    }
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    contact_sheet(records)
    print(f"Checked {len(records)} images and all available expected hashes; each is below 0.8 MB. Wrote sources.json.")


if __name__ == "__main__":
    main()
