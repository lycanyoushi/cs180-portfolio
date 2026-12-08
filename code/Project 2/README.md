# CS180 Project 2 — Fun with Filters and Frequencies

This project implements all seven core sections of the supplied assignment,
plus gradient orientation without built-in angle functions, hybrid color
comparisons, and RGB multiresolution blending. The report uses the same visual
theme as Projects 0 and 1.

**Published on the existing website:**
https://musical-scone-86c87c.netlify.app/project2/

**Submission policy issue found in the September 29 audit:** the official
[course introduction, pages 27–28](https://cal-cs180.github.io/fa26/Lectures/Introduction2026.pdf)
prohibits using LLMs to code Projects 1–4. This implementation was written with
Codex and is not compliant with that instruction. Passing technical checks or
acknowledging AI assistance does not resolve this issue. Treat these files as a
technical reference; a course submission needs to follow the instructor's rules.
The code package and PDF have not been submitted to the course.

Project 0 remains at `/` and Project 1 at `/project1/`. Both now link to Project 2.
The experiments, notebook, webpage, and combined-site update are generated.
The public-page PDF and final private code package are `artifacts/page.pdf` and
`submission.zip`. Nothing has been submitted to the course. Review the image
choices and first-person observations before submitting; report drafting and
implementation assistance are acknowledged.

## Run

Use Python 3.12 from this directory, or from `code/` after extracting the private
submission archive:

```powershell
python -m pip install -r requirements.txt
python fetch_data.py
python main.py
python build_report.py
python -m unittest discover -s tests -v
```

The working Python in this workspace is
`C:\Users\angch\AppData\Local\Programs\Python\Python312\python.exe`.
In PowerShell, put `&` before its quoted full path if `python` selects a different
installation. The full experiment run takes roughly a minute on this computer;
timings are measured afresh and may vary.

`fetch_data.py` restores course/reference images from their credited sources.
It reuses existing local inputs. My Project 0 photographs are copied from the
sibling project when available, or downloaded from their existing public site
when running the private package elsewhere. `sources.json` records origin,
processing, dimensions, and SHA-256; it also explains inaccessible original
course links and the mirrors used. The Moon is a NASA SVS visualization based
on lunar data, not an original camera photograph.

Four color JPEGs were initially prepared with an IJG JPEG 9 codec. Re-encoding
them with libjpeg-turbo changes their bytes despite identical quality settings.
For exact restoration across those environments, the downloader retrieves the
prepared Derek, Nutmeg, astronaut, and coffee snapshots from the same Project 2
website and verifies their original SHA-256 values before saving them. Upstream
source credits remain in the manifest. No checksum checks are relaxed.

## Open and learn

- `Project2.ipynb` is an executable, output-free walkthrough of every core part.
- `filters.py` implements the numerical operations.
- `main.py` runs the experiments and creates `outputs/report.json`, figures,
  and `outputs/metrics.json` with measured errors, times, filter settings,
  alignment landmarks, and masks.
- `web/index.html` is the standalone report. Images and scripts are local.
- `web/sources.html` contains image credits and source links.
- `tests/` checks convolution sign and boundaries, DoG agreement, unsharp
  equivalence, reconstruction, mask identity, angular accuracy, and alignment.

To regenerate and execute the notebook checks:

```powershell
python make_notebook.py --check
```

The notebook builder records its execution result in
`artifacts/notebook-checks.json`, while keeping the saved notebook free of outputs.

## What the experiments show

| Part | Experiment |
| --- | --- |
| 1.1 | Four-loop and two-loop NumPy convolution, zero-filled same padding, flipped kernels; selfie box/Dx/Dy results and SciPy timing/error comparison |
| 1.2 | Cameraman partial derivatives, magnitude, and threshold sweep |
| 1.3 | OpenCV Gaussian kernels, DoG filters, sequential/direct comparison, explicit border discrepancy |
| Extra | Gradient HSV using a range-reduced arctangent series; no built-in angle function |
| 2.1 | Taj Mahal and campus sharpening, three amounts, single-kernel equivalence, blur-and-resharpen evaluation |
| 2.2 | Derek/Nutmeg, selfie/Nutmeg, orange/Moon; landmarks, cutoff sweep, spectra, near/far and color comparisons |
| 2.3 | Full-resolution six-level Gaussian/Laplacian image and mask stacks; reconstruction checks and Figure 3.42 (a)–(l) Oraple decomposition |
| 2.4 | Oraple blending comparisons, elliptical space-selfie mask, circular campus-Moon mask; hard cuts, feathering, and custom masked-band decomposition |

The custom examples are newly selected combinations. Some use my own Project 0
photos, and others use credited reference images. You can replace source images
and tune the explicit landmarks/masks in `main.py` for different examples.

Dx/Dy are shown as signed grayscale images with neutral gray at zero, alongside
absolute derivative views with black at zero. Each pair shares the 99th percentile
of its combined interior absolute values as its display limit, excluding the
artificial top/left padding boundary. Values outside that range saturate only in
the visualization; derivative arrays, gradient magnitudes, and thresholds use
the original floating-point values. This avoids the washed-out appearance of
the earlier white-centered color map.

All filtering uses floating point; clipping occurs only for display. Part 1.1
uses black/zero boundaries to match SciPy. Other applications generally use
symmetric boundaries. The DoG equivalence experiment uses a common zero-boundary
rule and reports interior and full-frame errors separately because intermediate
same-size cropping loses boundary samples. No built-in pyramid functions are used.

The six Gaussian levels retain their original dimensions. Incremental blur widths
double; variances accumulate. Laplacian bands are consecutive differences and
the final residual, so their sum reconstructs the original. RGB detail-band
visualizations map zero to neutral gray. Individual stack bands use independent
contrast; in each decomposition row, the two masked bands and their sum share
one labeled symmetric range. Rows use separate ranges to show fine detail.
All reconstruction images use the original intensity scale.

## Combined website preview

Run from the original workspace, with Project 0 beside Project 2:

```powershell
python build_site.py
python -m http.server 8002 --bind 127.0.0.1 --directory artifacts/site-update
```

Open `http://127.0.0.1:8002/project2/`. The staged site includes Project 0 at `/`,
Project 1 at `/project1/`, and Project 2 at `/project2/`, with navigation between
them. The builder stages changes without editing the earlier project folders.
`existing-site-update.zip` contains the complete public site update, not private
solution code.

Run the automatic browser check (installed Chrome required):

```powershell
python -m pip install playwright
python verify_web.py
```

The checker starts its own temporary local server, checks desktop/mobile
rendering and links, and exports `artifacts/report-preview.pdf` with a truthful
local-preview footer. It records screenshots and `artifacts/web-checks.json`.
This workspace reuses the Playwright dependency from Project 1 when present.

## Submission preparation

The [course instructions](https://cal-cs180.github.io/fa26/hw/submitting.html)
require one ZIP under 100 MB with at most 256 files. It contains private code
under `code/` and the printed webpage under `web/page.pdf`. Input images are
excluded. Starting with Project 2, also upload the PDF to the separate
**website pdf ONLY** Gradescope assignment and tag its sections. Submit the
public webpage URL to the class gallery as directed by the assignment.

Build the local review archive:

```powershell
python package_submission.py --preview
```

This creates `submission_preview.zip`. Its PDF is visibly marked LOCAL PREVIEW;
it is not the final public-URL submission.

For future updates, update the **existing** Netlify site using the complete
`artifacts/site-update/` directory generated by this project's `build_site.py`.
Use this combined builder to preserve all three projects. The published Project 2
URL is `https://musical-scone-86c87c.netlify.app/project2/`. After each live update:

```powershell
python verify_web.py --public-url https://musical-scone-86c87c.netlify.app/project2/
python package_submission.py
```

The package builder requires the verification record for the actual public page
and checks the PDF hash. It does not relabel a local PDF as a published report.
The reproducibility and package scripts do not publish, submit to Gradescope,
or send the gallery form. Deployment was performed separately using the existing
authenticated Netlify site; `artifacts/live-deployment.json` records its ID.

## Acknowledgments

Implementation, debugging, experiment generation, documentation, and report
drafting received assistance from OpenAI Codex. Images and their source-specific
credits are documented in `sources.json` and the report. The original website
theme uses Start Bootstrap Grayscale and Bootstrap under their retained MIT
licenses. Those software licenses do not change the rights of source photographs.
