"""Create the code + webpage PDF ZIP required by CS180, excluding image files."""
import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import zipfile

ROOT=Path(__file__).resolve().parent
CODE_FILES=['alignment.py','main.py','fetch_extra.py','build_report.py','build_site.py','make_notebook.py',
            'verify_web.py','package_submission.py','README.md','WALKTHROUGH.md','requirements.txt',
            'sources.json','reviews.json','tests/test_alignment.py',
            'tests/test_submission.py','tests/test_runner.py',
            'report_assets/template.html','report_assets/styles.css','report_assets/script.js']


def normalized_url(value):
    """Compare ordinary webpage URLs without fragments or default-port differences."""
    parsed = urlsplit(value)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('Website URL must be an HTTP(S) URL')
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('Website URL must not contain login credentials')
    host = parsed.hostname.lower()
    netloc = f'[{host}]' if ':' in host else host
    if parsed.port is not None and (parsed.scheme, parsed.port) not in {('http', 80), ('https', 443)}:
        netloc += f':{parsed.port}'
    return urlunsplit((parsed.scheme, netloc, parsed.path or '/', parsed.query, ''))


def require_public_url(value):
    url = normalized_url(value)
    host = urlsplit(url).hostname.rstrip('.')
    if host == 'localhost' or host.endswith(('.localhost', '.local', '.example', '.test', '.invalid')):
        raise ValueError('A final submission needs the published webpage URL, not a local or example URL')
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if '.' not in host:
            raise ValueError('A final submission needs a public hostname')
    else:
        if not address.is_global:
            raise ValueError('A final submission needs a publicly accessible webpage URL')
    return url


def pdf_manifest_path(pdf):
    return Path(str(pdf) + '.verification.json')


def validate_printed_report(pdf, website_url, *, preview=False):
    """Require evidence from the successful browser run that produced this PDF."""
    pdf = Path(pdf)
    expected_url = normalized_url(website_url) if preview else require_public_url(website_url)
    if not pdf.is_file() or pdf.read_bytes()[:5] != b'%PDF-':
        raise ValueError('A valid printed webpage PDF is required')
    manifest_path = pdf_manifest_path(pdf)
    if not manifest_path.is_file():
        raise ValueError('PDF verification is missing; generate this PDF with verify_web.py first')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1 or manifest.get('verification_passed') is not True:
        raise ValueError('PDF does not have a successful browser verification record')
    if manifest.get('pdf_sha256') != hashlib.sha256(pdf.read_bytes()).hexdigest():
        raise ValueError('PDF changed after verification; regenerate it with verify_web.py')
    if (normalized_url(manifest.get('footer_url', '')) != expected_url
            or normalized_url(manifest.get('verified_url', '')) != expected_url):
        raise ValueError('PDF footer and verified webpage must match --website-url')
    if not preview:
        if manifest.get('public_pdf') is not True:
            raise ValueError('A local preview PDF cannot be used for the final submission')
        require_public_url(manifest.get('loaded_url', ''))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',type=Path,required=True)
    parser.add_argument('--website-url',required=True)
    parser.add_argument('--preview',action='store_true',help='Make a clearly labeled local draft, not a final submission')
    args=parser.parse_args()
    try:
        validate_printed_report(args.pdf, args.website_url, preview=args.preview)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    name='submission_preview.zip' if args.preview else 'submission.zip'
    target=ROOT/name
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as package:
        for relative in CODE_FILES:
            package.write(ROOT/relative,'code/'+relative)
        for source in sorted((ROOT/'report_assets'/'theme').rglob('*')):
            if source.is_file() and source.suffix in {'.css','.js','.txt'}:
                package.write(source,'code/'+source.relative_to(ROOT).as_posix())
        notebook=json.loads((ROOT/'Project1.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                cell['outputs']=[]
                cell['execution_count']=None
        package.writestr('code/Project1.ipynb',json.dumps(notebook,ensure_ascii=False,indent=1))
        package.write(ROOT/'outputs'/'results.json','code/recorded_results.json')
        package.write(ROOT/'data'/'extra'/'provenance.json','code/source_provenance.json')
        package.writestr('code/WEBSITE_URL.txt',args.website_url+'\n')
        package.write(args.pdf,'web/page.pdf')
        package.write(pdf_manifest_path(args.pdf),'code/pdf-verification.json')
        if args.preview:
            package.writestr('code/PREVIEW_NOTICE.txt','LOCAL DRAFT: publish the website, reprint with the public URL, then rebuild without --preview before submitting.\n')
    with zipfile.ZipFile(target) as package:
        entries=package.namelist()
        assert len(entries)<=256
        assert all(Path(n).suffix.lower() not in {'.jpg','.jpeg','.png','.tif','.tiff','.gif'} for n in entries)
        assert 'code/main.py' in entries and 'web/page.pdf' in entries
        assert package.testzip() is None
    assert target.stat().st_size < 100_000_000
    print(f'{target.name}: {len(entries)} files, {target.stat().st_size/1_000_000:.2f} MB; no standalone image files.')


if __name__=='__main__':
    main()
