"""Add an automatic drawing step without discarding saved notebook results."""
import argparse
from pathlib import Path
import re

import nbformat as nbf


DRAWING_UI = r"""(async () => {
  const host = document.createElement('div');
  host.style.cssText = 'font:16px system-ui;padding:12px;color:#172c32;background:#f5f3ed';
  host.innerHTML = `<h2>Draw your two images here</h2>
    <p>Draw any two subjects with your mouse, pen, or finger. Then press <b>Use these drawings and continue</b>.</p>
    <label>Ink <input type="color" value="#172c32"></label>
    <label>Brush width <input type="range" min="2" max="35" value="8"></label>
    <div class="drawings" style="display:flex;gap:20px;flex-wrap:wrap"></div>
    <button class="continue" disabled style="padding:12px;margin-top:12px">Use these drawings and continue</button>
    <p class="status">Add a drawing to both canvases to continue.</p>`;
  document.body.appendChild(host);
  const submit = host.querySelector('.continue');
  const status = host.querySelector('.status');
  const ink = host.querySelector('input[type=color]');
  const width = host.querySelector('input[type=range]');
  const states = [];
  const refresh = () => { submit.disabled = !states.every(s => s.drawn); };
  for (let i = 0; i < 2; i++) {
    const section = document.createElement('section');
    const title = document.createElement('h3'); title.textContent = 'Drawing ' + (i+1);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 512;
    canvas.style.cssText = 'width:360px;max-width:100%;height:auto;border:1px solid #8da79a;touch-action:none';
    canvas.setAttribute('aria-label', title.textContent);
    const ctx = canvas.getContext('2d');
    const state = {canvas, drawn:false}; states.push(state);
    let down = false;
    const clear = () => { ctx.fillStyle='white'; ctx.fillRect(0,0,512,512); state.drawn=false; refresh(); };
    const xy = e => { const r=canvas.getBoundingClientRect(); return [(e.clientX-r.left)*512/r.width,(e.clientY-r.top)*512/r.height]; };
    canvas.onpointerdown = e => {
      e.preventDefault(); down=true; canvas.setPointerCapture(e.pointerId);
      const [x,y]=xy(e); ctx.fillStyle=ink.value; ctx.beginPath();
      ctx.arc(x,y,Number(width.value)/2,0,2*Math.PI); ctx.fill();
      ctx.beginPath(); ctx.moveTo(x,y); state.drawn=true; refresh();
    };
    canvas.onpointermove = e => {
      if (!down) return;
      e.preventDefault(); ctx.strokeStyle=ink.value; ctx.lineWidth=Number(width.value);
      ctx.lineCap='round'; ctx.lineJoin='round'; ctx.lineTo(...xy(e)); ctx.stroke();
    };
    canvas.onpointerup = canvas.onpointercancel = () => { down=false; };
    const reset = document.createElement('button'); reset.textContent='Clear this drawing'; reset.onclick=clear;
    section.append(title,canvas,document.createElement('br'),reset);
    host.querySelector('.drawings').appendChild(section); clear();
  }
  refresh();
  if (globalThis.google?.colab?.output?.setIframeHeight) {
    requestAnimationFrame(() => google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true));
  }
  return await new Promise(resolve => {
    submit.onclick = () => {
      if (!states.every(s => s.drawn)) return;
      submit.disabled=true;
      const images=states.map((s,i) => ({filename:'colab-drawing-'+(i+1)+'.png',data_url:s.canvas.toDataURL('image/png')}));
      host.querySelectorAll('canvas').forEach(c => { c.style.pointerEvents='none'; });
      host.querySelectorAll('button,input').forEach(c => { c.disabled=true; });
      status.textContent='Drawings submitted. Saving them and continuing the notebook...';
      resolve(images);
    };
  });
})()"""

DRAWING_SOURCE = '''#@title Draw your two images here (automatic for editing)
DRAWING_METHOD = "Draw here" #@param ["Draw here", "Upload two images"]
KAGGLE_DRAWING_1_PATH = "" #@param {type:"string"}
KAGGLE_DRAWING_2_PATH = "" #@param {type:"string"}
import base64, io, json
from pathlib import Path
from PIL import Image, ImageOps

_drawing_names = ["drawing-sailboat.png", "drawing-flower.png"]
_sources_path = _work / "inputs/sources.json"
_sources = json.loads(_sources_path.read_text())
_have_drawings = all(
    _sources.get(name, {}).get("kind") == "personal freehand drawing"
    and (_work / "inputs" / name).is_file() for name in _drawing_names
)
if os.environ.get("FLOW_GROUP", "core") not in ("editing", "all"):
    print("Drawings are only needed for the editing group; continuing.")
elif _have_drawings:
    print("Reusing your two saved freehand drawings.")
else:
    print("DRAWING STEP: complete the two canvases below, or choose Upload two images above.", flush=True)
    if IN_COLAB:
        if DRAWING_METHOD == "Draw here":
            from google.colab.output import eval_js
            _drawn = eval_js(__DRAWING_UI__)
            _uploads = [(item["filename"], base64.b64decode(item["data_url"].split(",", 1)[1])) for item in _drawn]
        else:
            from google.colab import files
            print("Select both of your own drawing images together. Any filenames are accepted.", flush=True)
            _uploads = sorted(files.upload().items())
    else:
        if not KAGGLE_DRAWING_1_PATH or not KAGGLE_DRAWING_2_PATH:
            raise ValueError("Set both Kaggle drawing paths above, or run this notebook in Colab to draw directly.")
        _uploads = [(Path(p).name, Path(p).read_bytes()) for p in [KAGGLE_DRAWING_1_PATH, KAGGLE_DRAWING_2_PATH]]
    if len(_uploads) != 2:
        raise ValueError("Two drawings are required. Rerun this cell and provide both.")
    # Decode both images before changing any inputs or their provenance.
    _prepared = []
    for _filename, _data in _uploads:
        with Image.open(io.BytesIO(_data)) as _im:
            _im = ImageOps.exif_transpose(_im).convert("RGBA")
            _background = Image.new("RGBA", _im.size, "white")
            _background.alpha_composite(_im)
            _prepared.append(ImageOps.pad(_background.convert("RGB"), (512, 512), color="white"))
    for _name, (_filename, _), _im in zip(_drawing_names, _uploads, _prepared):
        _im.save(_work / "inputs" / _name)
        _sources[_name] = {"kind": "personal freehand drawing", "source": _filename}
        print("Saved", _filename, "as", _name)
    _sources_path.write_text(json.dumps(_sources, indent=2))
    print("Both drawings saved. The model will now load and run the editing experiments.")
'''.replace('__DRAWING_UI__', repr(DRAWING_UI))

# Setup extracts the bundled inputs again on every Run all. Keep user drawings.
PRESERVE_SOURCE = '''# Preserve existing personal drawings when rerunning setup.
import json as _drawing_json
_saved_drawings = {}
_saved_sources_path = _work / 'inputs/sources.json'
if _saved_sources_path.is_file():
    _saved_sources = _drawing_json.loads(_saved_sources_path.read_text())
    for _name in ['drawing-sailboat.png', 'drawing-flower.png']:
        _path = _work / 'inputs' / _name
        if _saved_sources.get(_name, {}).get('kind') == 'personal freehand drawing' and _path.is_file():
            _saved_drawings[_name] = (_path.read_bytes(), _saved_sources[_name])
'''

RESTORE_SOURCE = '''# Restore drawings after extracting the bundled example inputs.
if _saved_drawings:
    _restored_sources = _drawing_json.loads(_saved_sources_path.read_text())
    for _name, (_data, _entry) in _saved_drawings.items():
        (_work / 'inputs' / _name).write_bytes(_data)
        _restored_sources[_name] = _entry
    _saved_sources_path.write_text(_drawing_json.dumps(_restored_sources, indent=2))
'''

HEADING = '''## Draw your two images here

For **editing**, running all cells automatically pauses here, before loading the model.
Draw any two subjects in the canvases, then click **Use these drawings and continue**.
No filenames or code edits are needed. If you already have drawings, change
**DRAWING_METHOD** to **Upload two images** instead. Existing saved personal drawings
are reused when rerunning in the same runtime. The `core` and `illusions` groups skip this step.
'''


def repair(nb, default_group=None):
    """Mutate only setup/settings and drawing cells; retain experiment outputs."""
    setup = next(c for c in nb.cells if c.cell_type == 'code' and '_support = base64.b64decode(' in c.source)
    if '# Preserve existing personal drawings' not in setup.source:
        marker = 'with zipfile.ZipFile(io.BytesIO(_support)) as _archive:'
        if marker not in setup.source:
            raise ValueError('Unrecognized Part A setup; no changes written.')
        setup.source = setup.source.replace(marker, PRESERVE_SOURCE + '\n' + marker, 1)
        setup.source = setup.source.replace('os.chdir(_work)', RESTORE_SOURCE + '\nos.chdir(_work)', 1)
    settings = next(c for c in nb.cells if c.cell_type == 'code' and '#@title Experiment settings' in c.source)
    if default_group is not None:
        if default_group not in ('core', 'editing', 'illusions', 'all'):
            raise ValueError('Invalid experiment group')
        settings.source = re.sub(r'EXPERIMENT_GROUP\s*=\s*"[^"]+"', f'EXPERIMENT_GROUP = "{default_group}"', settings.source, count=1)
    settings.metadata['cellView'] = 'form'
    setup.metadata['cellView'] = 'form'
    nb.cells = [c for c in nb.cells if not (
        c.get('id') in ('personal-drawings-heading', 'personal-drawings-input')
        or (c.cell_type == 'code' and '#@title Optional: use my personal freehand drawings' in c.source)
    )]
    index = nb.cells.index(settings) + 1
    heading = nbf.v4.new_markdown_cell(HEADING, id='personal-drawings-heading')
    drawing = nbf.v4.new_code_cell(DRAWING_SOURCE, id='personal-drawings-input', metadata={'cellView':'form'})
    nb.cells[index:index] = [heading, drawing]
    for c in nb.cells:
        if c.cell_type == 'markdown':
            c.source = c.source.replace('The included sailboat and flower are programmatic drawings; replace them with two freehand drawings to meet the assignment\'s hand-drawn requirement strictly.', 'The editing group automatically asks you to draw two original images directly in Colab, or upload your own drawings, before loading the model. The bundled programmatic sketches are replaced at that step.')
            if default_group == 'editing' and c.source.startswith('## Start here'):
                c.source = '''## Start here: repaired editing run

This copy is already set to **editing**. Choose a GPU runtime and **Runtime > Run all**.
After setup, the notebook pauses at **Draw your two images here**. Draw on both
canvases and click **Use these drawings and continue**. The editing experiments
then run automatically; the last cell downloads your results ZIP.

Your previous saved outputs are retained. Running the notebook creates a new
results folder. After this editing run, select **illusions** in Experiment settings
and run all again for the remaining anagrams and hybrids; no drawings are required
for that group. Keep both results ZIPs.
'''
    nbf.validate(nb)
    return nb


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', choices=['core','editing','illusions','all'], default='editing')
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Choose a different output path to retain the original notebook.')
    nb = repair(nbf.read(args.input, as_version=4), args.group)
    nbf.write(nb, args.output)
    print('Saved repaired notebook:', args.output)
