"""Check portable bundles and result recovery without loading GPU model weights."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
import zipfile
import nbformat
from PIL import Image
import import_results
ROOT=Path(__file__).resolve().parent


class PortableNotebooks(unittest.TestCase):
    def setUp(self):
        (ROOT/'artifacts').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix='cloud-test-',dir=ROOT/'artifacts')
        self.work=Path(self.tmp.name).resolve()
        self.assertTrue(self.work.is_relative_to((ROOT/'artifacts').resolve()))
        self.old_root=import_results.ROOT

    def tearDown(self):
        import_results.ROOT=self.old_root
        self.assertTrue(self.work.is_relative_to((ROOT/'artifacts').resolve()))
        self.tmp.cleanup()

    def bundle(self,name):
        nb=nbformat.read(ROOT/name,as_version=4)
        for c in nb.cells:
            if c.cell_type=='code':ast.parse(c.source)
        source=next(c.source for c in nb.cells if c.cell_type=='code' and '_support = base64.b64decode(' in c.source)
        encoded=re.search(r"_support = base64.b64decode\('([^']+)'\)",source)[1]
        raw=base64.b64decode(encoded)
        expected=re.search(r"hashlib.sha256\(_support\).hexdigest\(\) == '([^']+)'",source)[1]
        self.assertEqual(hashlib.sha256(raw).hexdigest(),expected)
        archive=zipfile.ZipFile(io.BytesIO(raw))
        for p in archive.namelist():
            self.assertTrue((self.work/p).resolve().is_relative_to(self.work))
        return nb,archive

    def test_part_a_bundle_and_recovery_archive(self):
        nb,z=self.bundle('Project3_PartA.ipynb')
        self.assertEqual(z.read('flow_ops.py'),(ROOT/'flow_ops.py').read_bytes())
        self.assertEqual(z.read('experiment_prompts.json'),(ROOT/'experiment_prompts.json').read_bytes())
        for name in ['flow_model.py','colab_setup.py','inputs/architecture.jpg','inputs/portrait.jpg','inputs/drawing-sailboat.png','inputs/drawing-flower.png']:
            self.assertIn(name,z.namelist())
        z.extractall(self.work)
        model_source=next(c.source for c in nb.cells if c.cell_type=='code' and 'def checkpoint_results(' in c.source)
        node=next(n for n in ast.parse(model_source).body if isinstance(n,ast.FunctionDef) and n.name=='checkpoint_results')
        out=self.work/'results/test-run';out.mkdir(parents=True)
        Image.new('RGB',(4,4),'blue').save(out/'test-fixture.png')
        namespace={'ROOT':self.work,'OUT':out,'RUN_NAME':'core-test','GROUP':'core','metrics':{'seed':180},'json':json}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook-checkpoint','exec'),namespace)
        path=namespace['checkpoint_results']()
        with zipfile.ZipFile(path) as exported:
            self.assertIn('test-fixture.png',exported.namelist())
            self.assertIn('inputs/sources.json',exported.namelist())
            self.assertFalse(json.loads(exported.read('metrics.json'))['run_completed'])
        namespace['checkpoint_results'](completed=True)
        with zipfile.ZipFile(path) as exported:self.assertTrue(json.loads(exported.read('metrics.json'))['run_completed'])

    def test_part_b_bundle_matches_training_code(self):
        nb,z=self.bundle('Project3_PartB.ipynb')
        for name in ['models.py','train_partb.py','test_numerics.py','flow_ops.py']:
            self.assertEqual(z.read(name),(ROOT/name).read_bytes())
        self.assertIn('colab_setup.py',z.namelist())
        setup=next(c.source for c in nb.cells if c.cell_type=='code' and '_support =' in c.source)
        self.assertIn("Path('/kaggle/working')",setup)

    def test_import_rejects_traversal_without_writes(self):
        import_results.ROOT=self.work
        path=self.work/'unsafe.zip'
        with zipfile.ZipFile(path,'w') as z:z.writestr('../escape.json','{}')
        with self.assertRaises(ValueError):import_results.import_archive(path,'a','test-run')
        self.assertFalse((self.work/'results').exists())

    def test_import_conflict_does_not_partially_write(self):
        import_results.ROOT=self.work
        dest=self.work/'results/parta_updated/test-run';dest.mkdir(parents=True)
        (dest/'b.json').write_text('old')
        path=self.work/'conflict.zip'
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('a.json','{}');z.writestr('b.json','new')
        with self.assertRaises(FileExistsError):import_results.import_archive(path,'a','test-run')
        self.assertFalse((dest/'a.json').exists())

    def test_import_freehand_fixture_provenance(self):
        import_results.ROOT=self.work
        (self.work/'inputs').mkdir()
        (self.work/'inputs/sources.json').write_text('{}')
        data=io.BytesIO();Image.new('RGB',(4,4),'red').save(data,format='PNG')
        path=self.work/'drawing-fixture.zip'
        sources={n:{'kind':'personal freehand drawing','source':'TEST FIXTURE ONLY'} for n in ['drawing-sailboat.png','drawing-flower.png']}
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('inputs/sources.json',json.dumps(sources))
            for n in sources:z.writestr('inputs/'+n,data.getvalue())
            z.writestr('metrics.json',json.dumps({'group':'editing'}))
        import_results.import_archive(path,'a','test-run')
        self.assertEqual(json.loads((self.work/'inputs/sources.json').read_text()),sources)
        self.assertEqual((self.work/'inputs/drawing-sailboat.png').read_bytes(),data.getvalue())


if __name__=='__main__':unittest.main(verbosity=2)
