"""Render the report at desktop/mobile sizes and print the actual webpage."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from pathlib import Path
import hashlib
import html
import json
import fitz
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
PUBLIC = 'https://musical-scone-86c87c.netlify.app/project4/'


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def verify(public=False):
    artifacts = ROOT/'artifacts'
    artifacts.mkdir(exist_ok=True)
    soup = BeautifulSoup((ROOT/'web/index.html').read_text(encoding='utf-8'), 'html.parser')
    ids = [t['id'] for t in soup.select('[id]')]
    assert len(ids) == len(set(ids)), 'Duplicate anchor IDs'
    for tag in soup.select('[href], [src]'):
        ref = tag.get('href', tag.get('src', ''))
        if ref.startswith('#'):
            assert ref[1:] in ids, ref
        elif not ref.startswith(('https:', 'http:', '../')):
            if ref.endswith('.pdf'):
                continue
            assert (ROOT/'web'/ref).is_file(), ref
    assert not list((ROOT/'web').rglob('*.zip')), 'Code archives must stay private'
    assert not list((ROOT/'web').rglob('*.py')), 'Assignment code must stay private'
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory=str(ROOT/'web')))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    target = PUBLIC if public else f'http://127.0.0.1:{server.server_port}/'
    errors, responses = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
            page.on('pageerror', lambda err: errors.append(str(err)))
            page.on('response', lambda r: responses.append(r.url) if r.status >= 400 else None)
            page.goto(target, wait_until='networkidle', timeout=60000)
            page.evaluate('document.querySelectorAll("img").forEach(i => i.loading="eager")')
            page.evaluate('Promise.all(Array.from(document.images).map(i => i.decode()))')
            page.evaluate('document.fonts.ready')
            assert page.locator('main section').count() == 13
            assert page.locator('img').evaluate_all('imgs => imgs.every(i => i.complete && i.naturalWidth > 0)')
            complete = json.loads((ROOT/'completion.json').read_text())['complete']
            if complete:
                assert page.locator('.status').count() == 0
                assert 'six of my own photographs' in page.locator('main').inner_text()
            else:
                assert page.locator('.status').count() == 1
            assert not page.evaluate('document.documentElement.scrollWidth > innerWidth+1'), 'Desktop overflow'
            desktop = artifacts/('live-desktop.png' if public else 'desktop.png')
            page.screenshot(path=str(desktop))
            page.locator('#b-corners').scroll_into_view_if_needed()
            page.screenshot(path=str(artifacts/'features-desktop.png'))
            page.set_viewport_size({'width': 390, 'height': 844})
            page.goto(target, wait_until='networkidle')
            assert not page.evaluate('document.documentElement.scrollWidth > innerWidth+1'), 'Mobile overflow'
            page.locator('.navbar-toggler').click()
            page.wait_for_timeout(350)
            assert page.locator('#navbarResponsive').is_visible()
            nav = page.locator('#navbarResponsive a').all_text_contents()
            assert nav == ['Project 0','Project 1','Project 2','Project 3','Project 4','A','B','Downloads'], nav
            page.locator('.navbar-toggler').click()
            page.wait_for_timeout(350)
            page.screenshot(path=str(artifacts/('live-mobile.png' if public else 'mobile.png')))
            if not public:
                page.set_viewport_size({'width': 1440, 'height': 1000})
                page.evaluate('document.querySelectorAll("img").forEach(i => i.loading="eager");document.querySelectorAll("details").forEach(d => d.open=true)')
                page.evaluate('Promise.all(Array.from(document.images).map(i => i.decode()))')
                header = '<div style="width:100%;font-size:8px;text-align:center;color:#555">'+html.escape(PUBLIC)+'</div>'
                footer = '<div style="width:100%;font-size:8px;text-align:center;color:#555"><span class="pageNumber"></span> / <span class="totalPages"></span></div>'
                pdf = artifacts/'Project4-report.pdf'
                page.pdf(path=str(pdf), format='A4', print_background=True, display_header_footer=True, header_template=header, footer_template=footer, margin={'top':'15mm','bottom':'15mm','left':'9mm','right':'9mm'})
                doc = fitz.open(pdf)
                text = '\n'.join(p.get_text() for p in doc)
                for needle in ['A.1','A.2','A.3','A.4','B.1','B.2','B.3','B.4','six of my own photographs','Recognize unordered','Decorative ceiling bay']:
                    assert needle in text, 'PDF missing '+needle
                if complete:
                    assert 'Reference-data draft' not in text
                for i in [0, min(4, len(doc)-1), len(doc)-1]:
                    doc[i].get_pixmap(matrix=fitz.Matrix(1, 1)).save(artifacts/f'pdf-page-{i+1}.png')
                pdf_pages = len(doc)
                doc.close()
                (ROOT/'web/downloads/Project4-report.pdf').write_bytes(pdf.read_bytes())
            else:
                pdf = ROOT/'artifacts/Project4-report.pdf'
                pdf_pages = len(fitz.open(pdf))
            browser.close()
        assert not errors, errors
        assert not responses, responses
        checks = {'verified_url': target, 'public_url': PUBLIC, 'desktop': [1440,1000], 'mobile':[390,844], 'image_count': len(soup.select('img')), 'sections': 13, 'pdf_pages': pdf_pages, 'pdf_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(), 'html_sha256': hashlib.sha256((ROOT/'web/index.html').read_bytes()).hexdigest(), 'javascript_errors': errors, 'http_errors': responses, 'passed': True}
        (artifacts/('live-checks.json' if public else 'web-checks.json')).write_text(json.dumps(checks, indent=2), encoding='utf-8')
        print(json.dumps(checks, indent=2))
        return checks
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', action='store_true')
    verify(parser.parse_args().public)
