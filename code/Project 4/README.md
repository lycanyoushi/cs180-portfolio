# Project 4: [Auto]Stitching Photo Mosaics

The report follows the established Projects 0-3 portfolio design. Part A and
Part B share https://musical-scone-86c87c.netlify.app/project4/.

## Current data status

The three panorama pairs use my own photographs:
statue/stadium entrance (4146 + 4145), building/autumn trees (4148 + 4147), and
interior hall (4150 + 4149). The complete original filenames begin with
`626937762658563`. Original files are retained privately in `data/personal`.
Rectification uses two different objects: the stadium gate in my Project 0
photograph and the rectangular decorative ceiling bay in my hall photograph.
The project uses seven distinct personal photographs; the hall photo is reused.
`completion.json` checks technical outputs and recorded capture provenance;
it does not certify academic policy or submission approval.

## Reproduce

Use Python 3.12. The executed environment used NumPy 1.26.4. Install dependencies:

```text
python -m pip install -r requirements.txt
python test_numerics.py
python main.py
python build_report.py
```

The prepared working-resolution inputs are included in `data/processed`.
No external image download is needed to reproduce the submitted figures.
`data/sources.json` records original filenames, SHA-256 hashes and dimensions.
The source record also retains attribution for the former reference-data draft;
those reference images are not used in the current report or private package.
`data/dataset.json` defines scene pairs and rectification quadrilaterals.
`data/manual_points.clicked.json` contains eight actual mouse-clicked landmark
pairs per scene. `data/manual_clicks.json` records the click events, input image
hashes and point-file hash. The active manual branch fits H directly to these
raw clicks, with local refinement disabled. It does not use the Part B
keypoints, descriptors, matches or RANSAC. `point_provenance.py` checks that the
active coordinates match the interactive event record. Earlier approximate
seed data is retained locally for history and is excluded from the ZIP.

`data/rectification_points.clicked.json` contains the four clicked corners of
each rectification object. `data/rectification_clicks.json` records the mouse
events and image hashes. To replace these selections, run
`python select_points.py --rectify`, click top left, top right, bottom right,
then bottom left, and save each object. Existing configuration is replaced
only after both objects are saved. Regenerate the results and report afterwards.
The event record preserves the raw click sequence. A recorded cyclic permutation
starts each clockwise quadrilateral at its top-left vertex without changing any
clicked coordinate.

Pixel coordinates are `(x,y)`; array indexing is `[y,x]`. Images are float RGB
in [0,1]. H maps the left image to the right image. Both manual and automatic
mosaics use the same custom bilinear inverse warp and support-aware feathering.
Outside support is tracked separately from image color; black source pixels
remain valid. No high-level homography, projective warp, interpolation, feature
descriptor, descriptor matching, RANSAC, or stitching API is used. Harris corner
response uses the permitted scikit-image implementation. SciPy provides only
Gaussian smoothing, local maximum filtering and distance transforms.

The rectification targets assume aspect ratios: a 480x480 square for the gate
and a 240x480 rectangle for the ceiling bay. These are two different objects.
The target shapes do not establish their physical dimensions.

## Use personal panorama photos

Capture three static scenes, 2-3 shots each. Keep the lens position approximately
fixed, rotate the camera, lock exposure and focus, and retain 40-70% overlap.
For the present pairwise workflow, choose two overlapping frames per scene.
For each input, preserve aspect ratio and reduce the largest dimension to 960
pixels before selecting coordinates. Change `data/dataset.json` image paths,
update scene provenance and `personal_capture` only if the photos are personal,
and select at least eight spatially distributed corresponding points per pair
in the exact working-resolution images. `select_points.py` offers a local
Matplotlib interface. Run `python select_points.py --project` to collect all
three pairs. Click a point in the left photo, then its match in the right photo;
save each pair after 8-12 matches. The tool updates the active config only after
all three pairs are saved. Then rerun the commands above and review every result.

## Files

- `geometry.py`: normalized least-squares H; manual nearest/bilinear sampling;
  bounded inverse warp; distance-weighted feather blend; cylindrical sampling.
- `features.py`: Harris, ANMS (250 retained points, robustness 0.9), blurred
  40x40 support sampled to 8x8, gain/bias normalization, SSD ratio <0.65 plus
  mutual nearest neighbors, four-point RANSAC (3px threshold, seed 180).
- `main.py`: all figures, measured metrics, audit arrays, unordered-image
  panorama recognition with geometric and coverage thresholds.
- `manual_refine.py`: optional local patch refinement; disabled in the current run.
- `point_provenance.py`: validates active coordinates against the click log.
- `test_numerics.py`: nine independent analytic/planted-ground-truth checks,
  including landmark refinement with a known planted image translation.
- `results/metrics.json`: executed measurement record.
- `results/*-audit.npz`: raw/refined manual points, matches, descriptors,
  inlier masks and H.
- `build_report.py`: copies the vendored shared theme and builds the report.
- `verify_web.py`: Playwright desktop/mobile rendering and actual browser PDF.
- `package_submission.py`: creates the course-specified private ZIP layout.
- `deploy_site.py`: reconciles the Projects 3/4 public files, removes retired
  assets and public code downloads, and preserves the other project pages.

Browser QA and PDF export require Playwright and Chromium:

```text
python -m pip install playwright
python -m playwright install chromium
python verify_web.py
python package_submission.py
```

In the current workspace, Playwright is also available through the sibling
`Project 3/.venv/Scripts/python.exe` interpreter. The source can run standalone
using the installation commands above.

The ZIP has `code/` (including working inputs, results and the report builder)
and `web/page.pdf`. It is checked against the 100 MB / 256 file limits. Upload
the PDF separately to the course's website-PDF-only assignment as instructed.
The public webpage contains the report and figures, with no assignment code
archive or notebook downloads. Package validity is distinct from completeness
of personal capture and from course-policy compliance.

## References

- Assignment A: https://cal-cs180.github.io/fa26/hw/proj3/partA.html
- Assignment B: https://cal-cs180.github.io/fa26/hw/proj3/partB.html
- Submission: https://cal-cs180.github.io/fa26/hw/submitting.html
- Brown, Szeliski and Winder (2005):
  https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf
- OpenCV extra input sources and pinned revision: `data/sources.json`.
- Rectification sources: Project 0's `part2-wide.jpg` and hall photo `4150.jpg`.
- Theme: Start Bootstrap Grayscale, MIT license; licenses vendored in `theme`.
