"""Build and audit the course-prescribed private code/ + web/page.pdf ZIP."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from bs4 import BeautifulSoup
from geometry import computeH, project
from point_provenance import manual_click_status, rectification_click_status

ROOT = Path(__file__).resolve().parent


def package():
    checks = json.loads((ROOT/'artifacts/web-checks.json').read_text())
    pdf = ROOT/'artifacts/Project4-report.pdf'
    assert checks['passed']
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == checks['pdf_sha256'], 'PDF changed after browser QA'
    assert hashlib.sha256((ROOT/'web/index.html').read_bytes()).hexdigest() == checks['html_sha256'], 'HTML changed after browser QA'
    metrics = json.loads((ROOT/'results/metrics.json').read_text())
    cfg = json.loads((ROOT/'data/dataset.json').read_text())
    assert manual_click_status(ROOT,cfg), 'Finish the interactive correspondence collection before packaging.'
    assert rectification_click_status(ROOT,cfg), 'Finish the interactive rectification corner collection before packaging.'
    assert {r['id']: r['corners'] for r in metrics['rectifications']} == {r['id']: r['corners'] for r in cfg['rectifications']}, 'Rectification results are stale.'
    assert cfg.get('refine_manual_landmarks') is False, 'Current submission must use the raw user clicks.'
    soup = BeautifulSoup((ROOT/'web/index.html').read_text(encoding='utf-8'), 'html.parser')
    displayed = [np.array([float(x) for x in tag.get_text().replace('[','').replace(']','').split()]).reshape(3,3) for tag in soup.select('pre.matrix')]
    expected = [np.array(s['H_manual']) for s in metrics['scenes'].values()]+[np.array(s['H_auto']) for s in metrics['scenes'].values()]
    assert len(displayed) == len(expected) == 6
    for a, b in zip(displayed, expected):
        np.testing.assert_allclose(a, b, rtol=0, atol=5.1e-7)
    for name, scene in metrics['scenes'].items():
        data = np.load(ROOT/'results'/f'{name}-audit.npz')
        error = np.linalg.norm(project(data['H_auto'], data['matched_source'])-data['matched_target'], axis=1)
        np.testing.assert_array_equal(data['inliers'], error < scene['ransac']['threshold_px'])
        np.testing.assert_allclose(computeH(data['manual_source'],data['manual_target']), data['H_manual'], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(data['manual_target'],data['manual_target_raw'])
        assert data['inliers'].sum() == scene['ransac']['inliers'] >= 12
        assert np.isfinite(data['source_descriptors']).all()
        np.testing.assert_allclose(data['source_descriptors'].mean(1), 0, atol=1e-10)
        np.testing.assert_allclose(data['source_descriptors'].std(1), 1, atol=1e-10)
    for file, record in metrics['inputs'].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == record['sha256'], 'Input changed: '+file
    assert metrics.get('rectification_point_origin') == 'user_clicks'
    for item in metrics['rectifications']:
        height, width = item['output_shape']
        destination = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=float)
        corners = np.asarray(item['corners'], dtype=float)
        np.testing.assert_allclose(computeH(corners, destination), item['H'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(project(item['H'], corners), destination, rtol=0, atol=1e-7)
    source = sorted(ROOT.glob('*.py')) + [ROOT/p for p in ['README.md','requirements.txt','environment.json','completion.json']]
    input_paths = {p for scene in cfg['scenes'] for p in scene['images']} | {r['image'] for r in cfg['rectifications']}
    source += [ROOT/p for p in sorted(input_paths)]
    source += sorted((ROOT/'data/personal').glob('*.jpg'))
    source += [ROOT/'data/dataset.json', ROOT/'data/sources.json', ROOT/cfg['manual_points']]
    if (ROOT/'data/manual_clicks.json').is_file(): source.append(ROOT/'data/manual_clicks.json')
    source += [ROOT/'data/rectification_points.clicked.json', ROOT/'data/rectification_clicks.json']
    source += [f for f in (ROOT/'theme').rglob('*') if f.is_file()]
    source += [ROOT/'results/metrics.json']+[ROOT/'results'/f'{name}-audit.npz' for name in metrics['scenes']]
    # Include final HTML for reference; the grader can regenerate figures with main.py.
    source += [ROOT/'web/index.html',ROOT/'web/css/project4.css']
    source = list(dict.fromkeys(source))
    target = ROOT/'submission.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for file in source:
            z.write(file, 'code/'+file.relative_to(ROOT).as_posix())
        z.write(pdf, 'web/page.pdf')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert len(names) <= 256 and len(names) == len(set(names))
        assert target.stat().st_size < 100_000_000
        assert set(n.split('/')[0] for n in names) == {'code','web'}
        assert [n for n in names if n.startswith('web/')] == ['web/page.pdf']
        for required in ['code/main.py','code/README.md','code/geometry.py','code/features.py','code/data/dataset.json','code/'+cfg['manual_points'],'web/page.pdf']:
            assert required in names
        assert hashlib.sha256(z.read('web/page.pdf')).hexdigest() == checks['pdf_sha256']
        assert all(z.read('code/'+p) == (ROOT/p).read_bytes() for p in metrics['inputs'])
    personal = all(s.get('personal_capture') is True for s in cfg['scenes'])
    report = {'archive':str(target),'files':len(names),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'pdf_pages':checks['pdf_pages'],'structure_verified':True,'numerical_audit_verified':True,'personal_panorama_capture_complete':personal,'manual_correspondences_user_clicked':manual_click_status(ROOT,cfg),'rectification_corners_user_clicked':rectification_click_status(ROOT,cfg),'technical_deliverables_complete':json.loads((ROOT/'completion.json').read_text())['complete'],'policy_compliance_certified':False,'reason':'Technical and source-capture checks do not establish compliance with course policy.'}
    (ROOT/'artifacts/package-checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    package()
