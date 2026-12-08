# CS180 Project 1 — Images of the Russian Empire

This project reconstructs color photographs from vertically stacked blue, green,
and red exposures. It includes exhaustive single-scale alignment, a manually
constructed image pyramid, both L2 and NCC scoring, and an optional gradient-feature
extension. All output shifts are computed automatically.

The existing `Untitled.ipynb` is preserved as the original learning notebook.
Use **`Project1.ipynb`** for the complete walkthrough, **`main.py`** to reproduce
the experiments. The report belongs to your existing website at **`/project1/`**;
Project 0 remains its homepage.

Published page: https://musical-scone-86c87c.netlify.app/project1/
The existing Netlify site was updated in place. `submission.zip` contains the
verified public-page PDF and private code for the course upload.

## Run everything

Use Python 3.12. In the original workspace, run commands from `Project 1`.
After extracting `submission.zip`, run them from its **`code/` directory**
(the directory containing `main.py` and this README).

Before running the commands below, download `data.zip` from the
[assignment page](https://cal-cs180.github.io/fa26/hw/proj1/index.html) and extract
the 14 supplied images directly into `data/` beside `main.py`, so that paths such
as `data/cathedral.jpg` and `data/emir.tif` exist. Input images are intentionally
excluded from the submission ZIP, as required by the course.

```powershell
python -m pip install -r requirements.txt
python fetch_extra.py
python main.py --suite --resume
python build_report.py
```

To update the existing website in this workspace, also run `python build_site.py`.
It builds `../Project 0/project1/` and stages the complete existing website in
`artifacts/site-update/`. Project 0's homepage and photographs are included.

The `fetch_extra.py` download script obtains three additional full-resolution
16-bit TIFF separation scans from
the Library of Congress and records their source URLs and SHA-256 hashes in
`data/extra/provenance.json`.

`--resume` reuses outputs only when settings, input hash, source-code/runtime
fingerprint, and expected output files match. Changes to the implementation or
its dependencies trigger recomputation. To measure fresh times, omit `--resume`.
A complete suite produces 24 experiment
records: six single-scale JPEG runs (three images × two metrics), 17 raw-intensity
NCC pyramid runs, and the Emir gradient-NCC extension.

The working Python on this computer is:

```text
C:\Users\angch\AppData\Local\Programs\Python\Python312\python.exe
```

If `python` selects another installation, use that full path with PowerShell's `&`
operator. Tested core versions: NumPy 1.26.4, scikit-image 0.26.0, SciPy 1.12.0,
and Pillow 10.2.0. The test suite covers alignment, cache freshness, and submission
validation using standard-library `unittest`:

```powershell
python -m unittest discover -s tests -v
```

## Run a particular experiment

```powershell
python main.py --input data/cathedral.jpg --method single --metric l2
python main.py --input data/harvesters.tif --method pyramid --metric ncc
python main.py --input data/emir.tif --features gradient
```

Fixed defaults: scoring crop 10% per side, coarsest shorter-side threshold 300,
coarse search radius 15, refinement radius 3. CLI options allow controlled
experiments, but the submitted baseline uses the same defaults for every image.

## Files and outputs

- `alignment.py`: split/normalize, shift, score, exhaustive search, explicit pyramid,
  gradient features, and valid RGB composition.
- `main.py`: the runnable entry point; saves images, offsets, input hashes, and timing.
- `Project1.ipynb`: clean executable teaching notebook that imports the implementation.
- `WALKTHROUGH.md`: explanations from first principles through the final results.
- `sources.json`, `fetch_extra.py`: the selected LoC sources and downloader.
- `tests/test_alignment.py`: known-answer tests, including shifts larger than 15 pixels.
- `tests/test_runner.py`, `tests/test_submission.py`: cache and PDF verification tests.
- `outputs/*.result.json`: per-image measurements and each pyramid level's search trace.
- `outputs/*.jpg`: full-resolution aligned results and derived inspection previews.
- `outputs/results.json`: aggregate experiment data.
- `reviews.json`: qualitative image-by-image visual observations.
- `report_assets/`, `build_report.py`: website template and builder.
- `build_site.py`: assembles the existing website with Project 0 at `/` and
  Project 1 at `/project1/`, plus `existing-site-update.zip` for that site's update.
- `report_assets/theme/`: the original Project 0 Bootstrap/Grayscale styles and
  navigation, bundled with their licenses so this project rebuilds independently.
- `web/`: the public static report, images, and offsets CSV. No alignment source code.

Image filenames include the experiment, for example
`harvesters_pyramid_ncc_intensity.jpg`. That JPEG removes only invalid overlap;
`*_preview.jpg` also removes a fixed 4% display margin and is resized for the web.
`*_before.jpg` shows an unaligned stack with the same scene rectangle as its paired
preview. `*_detail.jpg` is a center-region crop at original pixel resolution.

Internal shifts are **(dy, dx)**. Positive dy moves down; positive dx moves right.
The report and CLI explicitly print **(x, y) = (dx, dy)**, as the assignment asks.
JSON records contain both conventions. NCC is implemented as minimization of
`1 - NCC`; it uses mean-subtracted correlation, not an uncentered dot product.

## Results and limits

The three JPEGs produce the same shifts using L2 and NCC. Visual inspection finds
one clear global translation failure among the 17 raw-NCC pyramid results: Emir's
red channel. The separate gradient-NCC extension corrects that large displacement.
The other results substantially align stationary structure, but small fringes,
moving subjects, water, scratches, and color casts remain. No ground-truth offsets
are available for the historical scenes; the visual judgments are qualitative.

A Tver negative was initially inspected but has a large damaged region. It was not
included in the final three selected examples; its files are archived under
`artifacts/rejected-tver/` when working in the original workspace.

## Preview the website

```powershell
python build_site.py
python -m http.server 8001 --bind 127.0.0.1 --directory artifacts/site-update
```

Open `http://127.0.0.1:8001/` for the existing homepage, or
`http://127.0.0.1:8001/project1/` for Project 1. The upload folder is
`artifacts/site-update/`, which contains public website files only. The course
[submission instructions](https://cal-cs180.github.io/fa26/hw/submitting.html)
say not to host project source code publicly. This folder's `.gitignore` therefore
allows only the finished `web/` directory into a public repository by default.

The website uses the same theme as Project 0: the gradient masthead and grid,
fixed responsive navigation, cream sections and cards, orange accents, typography,
and footer. The copied theme files are unchanged; `report_assets/styles.css` adds
the alignment report's tables, galleries, comparison sliders, and print layout.
Bootstrap JavaScript is bundled locally at the same 5.2.3 version used by Project
0, so navigation also works without a CDN connection.

## Submission

The course requires one ZIP under 100 MB with at most 256 files:

```text
submission.zip
  code/
    main.py
    alignment.py
    README.md
    ... supporting code and configuration ...
  web/
    page.pdf
```

The package builder excludes input images, generated JPEGs, and notebook outputs
from `code/`. Photographs are embedded in `web/page.pdf`, which is the required
printed report. The PDF must show the **published** webpage URL in its header or
footer. A local preview PDF is not the final published-URL version.

`existing-site-update.zip` contains the complete update for your **existing**
website: Project 0 at the root, and Project 1 inside `project1/`. Use the deployment
settings of the existing site; do not create a new hosting project or upload only
the Project 1 subdirectory as the whole site.

For Netlify, open the **existing site's Deploys tab**, then upload the complete
`artifacts/site-update` folder to that site's deployment dropzone. If using the
ZIP, extract it first and upload its extracted folder. This updates the existing
domain. Its Project 1 URL is `https://musical-scone-86c87c.netlify.app/project1/`.
The saved Netlify site identifier remains in `../Project 0/.netlify/state.json`.

After updating the existing site, generate the final PDF and submission ZIP:

```powershell
python -m pip install playwright
python verify_web.py --public-url https://musical-scone-86c87c.netlify.app/project1/ --pdf artifacts/page.pdf
python package_submission.py --pdf artifacts/page.pdf --website-url https://musical-scone-86c87c.netlify.app/project1/
```

The audit opens the live webpage in the installed Chrome browser, checks its
images and controls, and prints the public URL on every PDF page. `--public-url`
selects the actual page being checked; it cannot merely relabel a local page.
The audit also writes a `.verification.json` sidecar beside the PDF. Keep the
sidecar with the PDF: packaging verifies its URL, public status, and PDF hash,
and refuses a mismatched or modified report. Use `--chrome`
if Chrome is installed somewhere other than the default Windows path. In this
workspace, Playwright is already available under `artifacts/browser_tools`.

A local draft has already been built as `submission_preview.zip`; its PDF is
marked **LOCAL PREVIEW**, so it is not the final published-URL submission. To
rebuild that draft while the local preview server is running:

```powershell
python verify_web.py
python package_submission.py --pdf artifacts/report-preview.pdf --website-url http://127.0.0.1:8001/project1/ --preview
```

Submit the public URL to the gallery Google Form linked from the assignment and
include it in the Gradescope submission, alongside the final `submission.zip`.
The scripts do not submit anything to the course or publish a site automatically.

## Acknowledgment

Implementation, debugging, documentation, and report preparation received assistance
from OpenAI Codex. All reported experiment outputs were generated by the code here.
Photographs are from the Prokudin-Gorskii collection, Library of Congress, Prints
and Photographs Division; see the item links for rights information.
