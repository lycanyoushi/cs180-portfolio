"""Exercise the drawing handoff without loading weights or opening Colab."""
import ast
import base64
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import nbformat
from PIL import Image

from repair_parta_notebook import DRAWING_SOURCE, PRESERVE_SOURCE, RESTORE_SOURCE, repair


class Drawings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        (self.work/'inputs').mkdir()
        self.sources_path = self.work/'inputs/sources.json'
        self.sources_path.write_text('{}')
        self.names = ['drawing-sailboat.png','drawing-flower.png']
        self.image = io.BytesIO()
        Image.new('RGB',(16,32),'red').save(self.image,format='PNG')

    def run_cell(self, group, uploads=None, drawn=None):
        files = types.ModuleType('google.colab.files')
        files.upload = lambda: uploads
        output = types.ModuleType('google.colab.output')
        output.eval_js = lambda js: drawn
        modules = {'google':types.ModuleType('google'), 'google.colab':types.ModuleType('google.colab'),
                   'google.colab.files':files, 'google.colab.output':output}
        source = DRAWING_SOURCE
        if uploads is not None:
            source = source.replace('DRAWING_METHOD = "Draw here"', 'DRAWING_METHOD = "Upload two images"')
        with patch.dict(sys.modules,modules), patch.dict(os.environ,{'FLOW_GROUP':group}):
            exec(compile(source,'drawing-cell','exec'),{'_work':self.work,'os':os,'IN_COLAB':True})

    def test_draw_here_saves_both_and_provenance(self):
        url = 'data:image/png;base64,'+base64.b64encode(self.image.getvalue()).decode()
        self.run_cell('editing',drawn=[{'filename':f'colab-drawing-{i}.png','data_url':url} for i in [1,2]])
        sources = json.loads(self.sources_path.read_text())
        for name in self.names:
            self.assertEqual(sources[name]['kind'],'personal freehand drawing')
            with Image.open(self.work/'inputs'/name) as image:
                self.assertEqual(image.size,(512,512))
        # Re-running should reuse drawings without opening another dialog.
        self.run_cell('editing')

    def test_upload_any_names_and_validation_before_writing(self):
        self.run_cell('editing',uploads={'my cat (1).png':self.image.getvalue(),'rocket.png':self.image.getvalue()})
        original = {p:p.read_bytes() for p in (self.work/'inputs').iterdir()}
        self.sources_path.write_text('{}')
        with self.assertRaises(Exception):
            self.run_cell('editing',uploads={'a.png':self.image.getvalue(),'b.png':b'broken image'})
        self.assertEqual(self.sources_path.read_text(),'{}')
        for name in self.names:
            p=self.work/'inputs'/name
            self.assertEqual(p.read_bytes(),original[p])

    def test_one_or_no_uploads_stop_before_model(self):
        for uploads in [{},{'one.png':self.image.getvalue()}]:
            with self.assertRaises(ValueError):
                self.run_cell('editing',uploads=uploads)
        self.assertEqual(json.loads(self.sources_path.read_text()),{})
        self.assertFalse(any((self.work/'inputs'/n).exists() for n in self.names))

    def test_other_groups_skip_drawings(self):
        self.run_cell('core')
        self.run_cell('illusions')
        self.assertEqual(self.sources_path.read_text(),'{}')

    def test_rerun_setup_retains_personal_drawings_only(self):
        self.sources_path.write_text(json.dumps({self.names[0]:{'kind':'personal freehand drawing'},self.names[1]:{'kind':'programmatic drawing'}}))
        for name in self.names:
            (self.work/'inputs'/name).write_bytes(self.image.getvalue())
        namespace={'_work':self.work}
        exec(PRESERVE_SOURCE,namespace)
        # Simulate the bundle overwriting the input files and source metadata.
        self.sources_path.write_text('{}')
        for name in self.names:
            (self.work/'inputs'/name).write_bytes(b'bundled')
        exec(RESTORE_SOURCE,namespace)
        self.assertEqual((self.work/'inputs'/self.names[0]).read_bytes(),self.image.getvalue())
        self.assertEqual((self.work/'inputs'/self.names[1]).read_bytes(),b'bundled')
        self.assertNotIn(self.names[1],json.loads(self.sources_path.read_text()))

    def test_repair_idempotent_preserves_experiment_outputs(self):
        nb=nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_code_cell("_support = base64.b64decode('')\nwith zipfile.ZipFile(io.BytesIO(_support)) as _archive:\n    _archive.extractall(_work)\nos.chdir(_work)"),
            nbformat.v4.new_code_cell('#@title Experiment settings\nEXPERIMENT_GROUP = "core"'),
            nbformat.v4.new_code_cell('model = load_model()', outputs=[nbformat.v4.new_output('stream',text='Saved result\n')],execution_count=3),
        ])
        original=copy.deepcopy(nb.cells[-1])
        repair(nb,'editing'); repair(nb,'editing')
        self.assertEqual(nb.cells[-1],original)
        self.assertEqual(len([c for c in nb.cells if c.id=='personal-drawings-input']),1)
        self.assertIn('EXPERIMENT_GROUP = "editing"',nb.cells[1].source)
        self.assertEqual(nb.cells[3].id,'personal-drawings-input')
        for c in nb.cells:
            if c.cell_type=='code': ast.parse(c.source)
        nbformat.validate(nb)


if __name__=='__main__':
    unittest.main(verbosity=2)
