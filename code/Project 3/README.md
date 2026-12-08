# CS180 Project 3: Fun with Flow Models

Author: Ang Cheng Jun, Lucas. Existing website:
https://musical-scone-86c87c.netlify.app/ — Project 3 goes at `/project3/`.

This folder contains implemented Part A and Part B notebooks, numerical tests,
resumable full-MNIST training, a report generated from actual result files, and a
deployment script that preserves the files already on the existing Netlify site.
`completion.json` is the authoritative list of outstanding deliverables. The
report is deliberately labeled incomplete until all required outputs exist and
the two drawing inputs have personal freehand provenance.

## Final artifacts

All three Part A GPU groups have been imported: `core-20261017-044120-ac101e`,
`editing-20261019-223725-384b05`, and `illusions-20261019-233643-244fbc`.
All five Part B training runs are complete. The report presents the required
figures and describes limitations of the drawings and optical illusions.
Run `verify_project.py --require-complete` after rebuilding to check the final
artifact inventory. Gradescope uploads and the gallery form remain manual.

## Local environment and training

The project-local `.venv` reuses the installed CUDA PyTorch pair and installs a
PyPI NumPy wheel to avoid the base Conda environment's duplicate OpenMP runtimes.
No global environment packages are modified. On another machine, install a
compatible CUDA torch/torchvision pair and the packages in `requirements.txt`.

From this folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe test_numerics.py
.\.venv\Scripts\python.exe prepare_baselines.py
.\.venv\Scripts\python.exe train_partb.py --group all --amp --denoise-batch 64
```

The local RTX 3050 Laptop GPU has 4 GB VRAM. Denoising uses D=128, batch 64,
Adam 1e-4 for 5 epochs. Batch 256 is the assignment's recommendation; the smaller
local batch and AMP float16 are recorded in each run configuration. All flow
experiments use D=64 and batch 64 for 10 epochs. The scheduled models start at
1e-2 with gamma=0.1**(1/10); the independent no-scheduler comparison uses constant
1e-3. All 60,000 training images are used every epoch. The test split is never
used to train or select checkpoints. Sampling seeds remain fixed across epochs.

The checkpoint `results/partb/<experiment>/latest.pt` includes optimizer,
scheduler, scaler, and RNG states. Rerun the same command to resume completed
epochs. Epochs 1, 5, and 10 are retained separately as applicable. Changing the
batch size or precision requires a separate run directory. Do not run two
trainers against the same output directory.

## Part A GPU run

Open `Project3_PartA.ipynb` in Colab or Kaggle with at least 16 GB VRAM and run
the notebook. Its supplied float32 image model alone occupies 4.36 GiB, exceeding
this laptop's GPU memory before the Qwen3 text encoder and activations. The
notebook bundles support code and inputs, and downloads pinned public weights.
It implements every core CS180 exercise with the specified prompts, times,
guidance weights, and sample counts. CS280A-only extensions are outside this
CS180 project's scope.

`FLOW_GROUP` can be `all`, `core`, `editing`, or `illusions`. Download the results
ZIP after each run; input images and seed 180 are shared across groups. Then:

```powershell
.\.venv\Scripts\python.exe import_results.py path-to-results.zip --part a --run-name colab-core
.\.venv\Scripts\python.exe finish_report.py --publish
```

All personal photographs were reused from Project 0. The two freehand drawings
were drawn on paper, photographed, uploaded in Colab, and imported with the completed
editing run. Input provenance retains the original uploaded filenames. Drawing 1
is the flower and drawing 2 is the sailboat; the internal PNG filenames are legacy
slots and do not determine the subjects. The notebook also supports drawing
straight into two Colab canvases, or uploading two images with arbitrary filenames.
Saved personal drawings survive rerunning setup. Kaggle accepts two input paths.
The results archive carries those drawings and their source metadata;
`import_results.py` imports them alongside the executed figures.
No model result is copied from the staff examples. Numerical checks alone do
not certify the perceptual success of an illusion: inspect the actual results.

## Rebuild, validate, and publish

```powershell
.\.venv\Scripts\python.exe make_notebooks.py
.\.venv\Scripts\python.exe finish_report.py
.\.venv\Scripts\python.exe verify_project.py --require-complete
.\.venv\Scripts\python.exe deploy_site.py
.\.venv\Scripts\python.exe finish_report.py --publish
```

The normal validator checks correctness of available artifacts and reports all
missing work. `--require-complete` exits unsuccessfully until everything is
present; a normal validation pass does not mean the project is finished.

The deployment script reads the existing Netlify CLI credentials in memory,
checks the site identity, inherits every live file digest, and changes only
Project 3 plus navigation links. The default invocation is read-only; `--publish`
deploys the reviewed local report. It does not create another hosting site or
change the existing domain. It saves nonsecret plans and receipts in `artifacts/`.

`watch_training.py` monitors completed epochs, refreshes the local report and
PDF, and publishes updated results once all five Part B experiments finish.
Its state is in `background-state.json`; logs are `watcher.stdout.log` and
`watcher.stderr.log`. The trainer logs to `training.stdout.log` and
`training.stderr.log`. A successful Part B run does not mark the entire project
complete while Part A outputs and personal freehand inputs are outstanding.
The freehand canvas in `draw_inputs.html` can create the two required PNGs.

## Colab / Kaggle quick start

1. Open the local `Project3_PartA.ipynb`, or extract it from the private
   `artifacts/project3-code.zip` archive.
2. Import it into Colab using **File > Upload notebook**, or import it into
   Kaggle. Select a GPU in the 16 GB memory class or larger; enable Internet on
   Kaggle. The notebook checks available GPU memory before loading PixNerd.
3. Leave **Experiment group** set to `core` for the first run, then run all
   cells. Save the notebook with outputs and download its result ZIP.
4. Repeat with `editing` and `illusions`, keeping one result archive per group.
   The notebook saves a recoverable ZIP after every figure; if a runtime stops,
   recover that archive from the notebook's files browser. Partial archives do
   not certify that the group finished.
5. Return the three result archives for integration, or import them locally
   using the command above with distinct run names, then publish the report.

Part B is also portable in the local `Project3_PartB.ipynb` notebook.
Its five local training experiments have finished; use this notebook if you prefer to run
the training in a separate hosted runtime. Do not import hosted Part B outputs
over a conflicting local run. Export and preserve checkpoints before disconnecting
if you want to resume after the hosted runtime is deleted.

Colab usage limits and GPU availability vary. See the official
[Colab FAQ](https://research.google.com/colaboratory/faq.html) and
[Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks).

## Deliverables

- `Project3_PartA.ipynb`, `Project3_PartB.ipynb`: portable implemented notebooks.
- `web/`: public report, result figures and report PDF; assignment code stays private.
- `artifacts/project3-code.zip`: private code, inputs, and compact result figures and
  metrics. Dataset caches and pretrained weights/checkpoints are excluded.
- `completion.json`, `verification.json`: outstanding work and validation.
- `artifacts/Project3-report.pdf`: a paginated PDF of the same report content,
  with the intended public URL in every page header. It is regenerated by
  `finish_report.py`; a PDF produced while the report is incomplete remains a
  draft. Gradescope uploads and the final gallery form are left to the student.

Assignment: https://cal-cs180.github.io/fa26/hw/proj3-flow/index.html
