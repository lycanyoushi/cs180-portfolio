"""Package private code and a verified printed report; never publish anything."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
import zipfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true', help='Allow the explicitly marked local-preview PDF')
    args = parser.parse_args()
    checks_path = ROOT / 'artifacts' / 'web-checks.json'
    if not checks_path.is_file():
        raise SystemExit('Run verify_web.py first to produce the PDF and verification record.')
    checks = json.loads(checks_path.read_text(encoding='utf-8'))
    public = checks.get('public', False)
    pdf = Path(checks.get('pdf_path', ROOT / 'artifacts' / ('page.pdf' if public else 'report-preview.pdf')))
    if not args.preview:
        url = urlparse(checks.get('loaded_url', ''))
        if not public or url.scheme != 'https' or url.hostname in {None, 'localhost', '127.0.0.1', '::1'}:
            raise SystemExit('Final packaging requires verify_web.py --public-url for the actual published report. Use --preview for a local draft.')
    if not checks.get('verification_passed') or checks.get('errors'):
        raise SystemExit('Resolve the errors in web-checks.json before packaging.')
    if not pdf.is_file() or hashlib.sha256(pdf.read_bytes()).hexdigest() != checks.get('pdf_sha256'):
        raise SystemExit('PDF missing or changed since browser verification. Run verify_web.py again.')
    # An explicit allowlist excludes all source photographs, notebooks outputs,
    # generated images, downloaded references, credentials, and environment files.
    names = ['main.py', 'filters.py', 'fetch_data.py', 'build_report.py', 'build_site.py',
             'verify_web.py', 'package_submission.py', 'make_notebook.py', 'Project2.ipynb',
             'README.md', 'requirements.txt', 'sources.json']
    sources = [ROOT / name for name in names]
    sources += sorted((ROOT / 'tests').glob('test_*.py'))
    sources += sorted(path for path in (ROOT / 'report_assets').rglob('*')
                      if path.is_file() and path.suffix.lower() in {'.html', '.css', '.js', '.txt', '.ico'})
    for path in sources:
        if not path.is_file():
            raise SystemExit(f'Missing code file: {path}')
    notebook = json.loads((ROOT / 'Project2.ipynb').read_text(encoding='utf-8'))
    if any(cell.get('outputs') or cell.get('execution_count') is not None
           for cell in notebook['cells'] if cell['cell_type'] == 'code'):
        raise SystemExit('Clear notebook outputs before packaging.')
    if len(sources) + 1 > 256:
        raise SystemExit('Submission would exceed 256 files.')
    target = ROOT / ('submission_preview.zip' if args.preview else 'submission.zip')
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, 'code/' + path.relative_to(ROOT).as_posix())
        archive.write(pdf, 'web/page.pdf')
    if target.stat().st_size > 100_000_000:
        target.unlink()
        raise SystemExit('Submission exceeded 100 MB.')
    print(f'{target.name}: {len(sources)+1} files, {target.stat().st_size / 1_000_000:.2f} MB')
    print('LOCAL REVIEW DRAFT' if args.preview else f'Public report: {checks["loaded_url"]}')


if __name__ == '__main__':
    main()
