"""Check notebook syntax, report links, artifact sizes, and honest completion status."""
import argparse
import ast
import json
from pathlib import Path
from urllib.parse import urlsplit,unquote
from html.parser import HTMLParser
import nbformat
from PIL import Image
ROOT=Path(__file__).resolve().parent


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set();self.alts=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs)
        if d.get('id'):self.ids.add(d['id'])
        for key in ['href','src']:
            if d.get(key):self.links.append(d[key])
        if tag=='img':self.alts.append(d.get('alt',''))


def verify(require_complete=False):
    checks=[]
    for name in ['Project3_PartA.ipynb','Project3_PartB.ipynb']:
        nb=nbformat.read(ROOT/name,as_version=4);nbformat.validate(nb)
        for i,cell in enumerate(nb.cells):
            if cell.cell_type=='code':
                ast.parse(cell.source,filename=f'{name}:cell{i}')
                if 'raise NotImplementedError' in cell.source:raise AssertionError('Unimplemented notebook cell')
        checks.append(name+' schema, syntax, and implemented cells passed')
    page=ROOT/'web/index.html';parser=Links();parser.feed(page.read_text(encoding='utf-8'))
    for ref in parser.links:
        u=urlsplit(ref)
        if u.scheme or u.netloc:continue
        if not u.path:
            if u.fragment and u.fragment not in parser.ids:raise AssertionError('Missing anchor: '+ref)
            continue
        # Older-project navigation is resolved by the merged hosted site.
        if u.path in ('../','../project1/','../project2/','../project4/'):continue
        target=(page.parent/unquote(u.path)).resolve()
        if not target.is_relative_to((ROOT/'web').resolve()) or not target.is_file():raise AssertionError('Missing local asset: '+ref)
    if not all(parser.alts):raise AssertionError('Image without alternative text')
    if any(p.is_file() and p.suffix.lower() in ('.py','.ipynb','.zip') for p in (ROOT/'web').rglob('*')):
        raise AssertionError('Assignment code must remain outside the public web directory')
    for path in (ROOT/'web/assets').glob('*'):
        with Image.open(path) as im:im.verify()
    checks.append('Report local links, anchors, image decoding, and alternative text passed')
    completion=json.loads((ROOT/'completion.json').read_text())
    for group_dir in (ROOT/'results/partb').iterdir():
        path=group_dir/'metrics.json'
        if not path.exists():continue
        m=json.loads(path.read_text());cfg=m['config']
        assert cfg['train_examples']==60000 and cfg['test_examples']==10000
        assert all(r['examples']==60000 for r in m['epochs'])
        assert all(r['mean_mse']>=0 for r in m['epochs'])
        assert len(m['epochs'])<=cfg['epochs']
    checks.append('Recorded MNIST split sizes and completed epoch example counts passed')
    result={'checks':checks,'completion':completion}
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if require_complete and not completion['complete']:raise SystemExit('Project is not complete; see completion.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');verify(p.parse_args().require_complete)
