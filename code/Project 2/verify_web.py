"""Verify the rendered report and export a browser-rendered PDF.

By default this starts a temporary localhost server for artifacts/site-update
and labels the PDF LOCAL PREVIEW. --public-url verifies a future published page
and prints its actual URL instead. This script never publishes a website.

Requires Playwright and installed Chrome; the sibling Project 1 browser_tools
directory is reused when available.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
from html import escape
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import sys
from threading import Thread
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
REMOVED_REPORT_SENTENCE = (
    'Implementation, debugging, experiment generation, and report drafting '
    'received assistance from OpenAI Codex.'
)
for directory in (ROOT / 'artifacts/browser_tools', ROOT.parent / 'Project 1/artifacts/browser_tools'):
    if directory.is_dir():
        sys.path.insert(0, str(directory))
        break


def public_url(value):
    parsed = urlsplit(value)
    hostname = parsed.hostname or ''
    if parsed.scheme not in {'https', 'http'} or not hostname or parsed.username or parsed.password:
        raise ValueError('The public report URL must be a complete HTTP(S) URL without credentials.')
    if hostname.lower() == 'localhost' or hostname.lower().endswith(('.localhost', '.local')):
        raise ValueError('A localhost address cannot be used as a public report URL.')
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not address.is_global:
            raise ValueError('A private or loopback address cannot be used as a public report URL.')
    return value


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def report_server(site):
    if not (site / 'project2/index.html').is_file():
        raise FileNotFoundError(f'No staged report in {site}. Run python build_site.py first.')
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(site)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/project2/'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(target, args, checks, errors):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise RuntimeError('Playwright is unavailable. Install it with python -m pip install playwright.') from error
    manifest = json.loads((ROOT / 'outputs/report.json').read_text(encoding='utf-8'))
    artifacts = ROOT / 'artifacts'
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome, headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('response', lambda response: errors.append(f'HTTP {response.status}: {response.url}') if response.status >= 400 else None)
        page.goto(target, wait_until='networkidle', timeout=60000)
        loaded = page.url
        if args.public_url:
            public_url(loaded)
        checks.update(verified_url=target, loaded_url=loaded, local_url=loaded if not args.public_url else None)
        page.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
        page.evaluate("""async () => {
          const images = [...document.images];
          images.forEach(image => image.loading = 'eager');
          await Promise.all(images.map(image => image.decode().catch(() => null)));
        }""")
        broken = page.evaluate('[...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src)')
        check(not broken, f'Broken report images: {broken}')
        checks['image_count'] = checks['images_loaded'] = page.locator('img').count()
        check(page.locator('.report-section').count() == len(manifest['sections']), 'A report section is missing.')
        checks['section_count'] = len(manifest['sections'])
        check(page.locator('#mainNav').evaluate("el => getComputedStyle(el).position") == 'fixed', 'Shared navigation is not fixed.')
        check(page.locator('.masthead .hero-grid').count() == 1, 'Shared theme masthead is missing.')
        check(page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Desktop page overflows horizontally.')
        checks['desktop_width_1440'] = 'passed'
        broken_anchors = page.evaluate("""[...document.querySelectorAll('a[href^="#"]')].map(a => a.getAttribute('href')).filter(href => href.length > 1 && !document.getElementById(decodeURIComponent(href.slice(1))))""")
        check(not broken_anchors, f'Broken report anchors: {broken_anchors}')
        checks['section_anchors'] = 'passed'
        report_text = ' '.join(page.locator('body').inner_text().split())
        check(REMOVED_REPORT_SENTENCE not in report_text,
              'The requested sentence remains in the rendered report.')
        checks['requested_sentence_absent_from_report'] = True
        process_image = 'img[src$="/oraple-process.jpg"]'
        check(page.locator(process_image).count() == 1,
              'The Figure 3.42 decomposition must appear exactly once.')
        check(page.locator('#stacks').locator(process_image).count() == 1,
              'The Figure 3.42 decomposition is missing from Part 2.3.')
        check(page.locator('#blending').locator(process_image).count() == 0,
              'The Figure 3.42 decomposition is still placed in Part 2.4.')
        check('part 2.3' in page.locator('#stacks .report-section-heading').inner_text().lower(),
              'The stacks section is not labeled Part 2.3.')
        checks['figure_3_42_placement'] = 'Exactly once in Part 2.3; absent from Part 2.4.'
        for section_id in ('convolution', 'finite-differences'):
            captions = ' '.join(page.locator(f'#{section_id} figcaption').all_text_contents()).lower()
            check('signed' in captions and ('grayscale' in captions or 'gray-scale' in captions),
                  f'{section_id} captions must explain the signed grayscale display.')
            check('absolute' in captions or ('|dx|' in captions and '|dy|' in captions),
                  f'{section_id} captions must identify the absolute derivative display.')
        checks['derivative_display_captions'] = 'Signed grayscale and absolute derivative views documented in Parts 1.1 and 1.2.'
        excerpts = [section['code'] for section in manifest['sections'] if section.get('code')]
        rendered = page.locator('.code-panel pre code').all_text_contents()
        check(bool(excerpts) and rendered == excerpts, 'Required code snippets are missing or changed in the rendered report.')
        check(page.locator('.code-panel pre').first.is_visible(), 'Required code snippet is hidden.')
        checks['visible_code_excerpts'] = len(rendered)
        range_ = page.locator('#hybrid-width')
        if range_.count():
            range_.focus()
            previous = int(range_.input_value())
            range_.press('ArrowRight')
            check(int(range_.input_value()) == previous + 1, 'Hybrid slider does not respond to the keyboard.')
            check(page.locator('#hybrid-width-value').inner_text() == f'{previous + 1} px', 'Hybrid width output did not update.')
            width = page.locator('.hybrid-canvas img').evaluate('el => el.getBoundingClientRect().width')
            check(abs(width - previous - 1) < 1, 'Hybrid image width did not update.')
            range_.fill('320')
            checks['hybrid_viewing_size_control'] = 'keyboard input, label, and displayed width passed'
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.wait_for_function("!document.querySelector('#mainNav').classList.contains('navbar-shrink')")
        page.screenshot(path=str(artifacts / 'website-desktop.png'), full_page=True)
        page.screenshot(path=str(artifacts / 'website-hero.png'))
        example = page.locator('#blending') if page.locator('#blending').count() else page.locator('.report-section').first
        example.screenshot(path=str(artifacts / 'website-section.png'), style='#mainNav, .skip-link { visibility: hidden !important; }')
        for section_id, filename in (('finite-differences', 'website-finite-differences.png'),
                                     ('stacks', 'website-stacks.png')):
            page.locator(f'#{section_id}').screenshot(
                path=str(artifacts / filename),
                style='#mainNav, .skip-link { visibility: hidden !important; }')
        checks['screenshots'] = ['website-desktop.png', 'website-hero.png', 'website-section.png',
                                 'website-finite-differences.png', 'website-stacks.png', 'website-mobile.png']

        page.set_viewport_size({'width': 390, 'height': 844})
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        check(page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Mobile page overflows horizontally.')
        menu = page.get_by_role('button', name='Open navigation', exact=True)
        menu.click()
        page.wait_for_function("document.querySelector('#navbarResponsive').classList.contains('show')")
        check(menu.get_attribute('aria-expanded') == 'true', 'Mobile menu did not announce its open state.')
        page.locator('#navbarResponsive').get_by_role('link', name='Experiments', exact=True).click()
        page.wait_for_function("!document.querySelector('#navbarResponsive').classList.contains('show') && !document.querySelector('#navbarResponsive').classList.contains('collapsing')")
        check(menu.get_attribute('aria-expanded') == 'false', 'Mobile menu did not close after navigation.')
        check(urlsplit(page.url).fragment == manifest['sections'][0]['id'], 'Mobile menu did not reach the first experiment.')
        checks['mobile_navigation'] = 'opens, follows experiment anchor, closes; aria-expanded updates'
        checks['mobile_width_390'] = 'passed'
        page.evaluate("window.scrollTo({top: 0, behavior: 'instant'})")
        page.screenshot(path=str(artifacts / 'website-mobile.png'))
        page.set_viewport_size({'width': 320, 'height': 720})
        check(page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Small mobile page overflows horizontally.')
        checks['mobile_width_320'] = 'passed'
        process_link = page.locator('#stacks a.figure-link[href$="/oraple-process.jpg"]')
        check(process_link.count() == 1, 'The decomposition needs a link to its full-size image.')
        process_link.scroll_into_view_if_needed()
        check(process_link.is_visible(), 'The full-size decomposition link is hidden on mobile.')
        process_link.click()
        page.wait_for_load_state('load')
        check(urlsplit(page.url).path.endswith('/oraple-process.jpg'),
              'The mobile decomposition link did not open the full-size image.')
        page.wait_for_function('document.images.length === 1 && document.images[0].complete && document.images[0].naturalWidth > 0')
        check(page.locator('img').evaluate('el => el.naturalWidth') >= 1000,
              'The linked decomposition is not the original full-size figure.')
        checks['mobile_full_size_decomposition'] = 'Full-size Figure 3.42 image opens from Part 2.3 at 320 px viewport width.'

        page.set_viewport_size({'width': 1440, 'height': 1000})
        page.goto(loaded, wait_until='networkidle')
        page.locator('#mainNav').get_by_role('link', name='Project 1', exact=True).click()
        page.wait_for_load_state('networkidle')
        check('/project1/' in page.url, 'Project 1 navigation failed.')
        page.locator('#mainNav').get_by_role('link', name='Project 2', exact=True).click()
        page.wait_for_load_state('networkidle')
        page.locator('#mainNav').get_by_role('link', name='Project 0', exact=True).click()
        page.wait_for_load_state('networkidle')
        page.locator('#mainNav').get_by_role('link', name='Project 2', exact=True).click()
        page.wait_for_load_state('networkidle')
        checks['project_navigation'] = 'Project 2 → Project 1 → Project 2 → Project 0 → Project 2 passed'
        page.get_by_role('link', name='Image credits and source links', exact=True).click()
        page.wait_for_load_state('networkidle')
        source_count = len(json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))['sources'])
        check(page.locator('.credit-card').count() == source_count, 'Image credits page is missing sources.')
        check(page.get_by_role('heading', name='Every image has a source.').count() == 1, 'Image credits heading is missing.')
        checks['source_credits'] = source_count
        page.goto(loaded, wait_until='networkidle')
        page.evaluate("""async () => {
          [...document.images].forEach(image => image.loading = 'eager');
          await Promise.all([...document.images].map(image => image.decode().catch(() => null)));
        }""")
        page.emulate_media(media='print')
        check(not page.locator('#mainNav').is_visible(), 'Navigation should be hidden in print.')
        if page.locator('.hybrid-controls').count():
            check(not page.locator('.hybrid-controls').is_visible(), 'Interactive slider controls should be hidden in print.')
        check(not errors, f'Browser errors: {errors}')
        label = '' if args.public_url else 'LOCAL PREVIEW · '
        footer = (f'<div style="font-size:8px;width:100%;padding:0 12mm;color:#666;display:flex;justify-content:space-between">'
                  f'<span>{escape(label + loaded)}</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')
        page.pdf(path=str(args.pdf), format='A4', print_background=True, prefer_css_page_size=True,
                 margin={'top': '13mm', 'bottom': '20mm', 'left': '10mm', 'right': '10mm'},
                 display_header_footer=True, header_template='<span></span>', footer_template=footer)
        try:
            import pymupdf
        except ImportError:
            checks['pdf_text_audit'] = 'Optional PyMuPDF is unavailable; browser print checks completed.'
        else:
            with pymupdf.open(args.pdf) as document:
                normalized = ' '.join(' '.join(page_.get_text() for page_ in document).split())
                check(REMOVED_REPORT_SENTENCE not in normalized,
                      'The requested sentence remains in the exported PDF.')
                checks['requested_sentence_absent_from_pdf'] = True
                missing = [section['title'] for section in manifest['sections']
                           if ' '.join(section['title'].split()) not in normalized]
                check(not missing, f'Section headings missing from PDF text: {missing}')
                check('Image credits & provenance' in normalized, 'Print image credits are missing.')
                check(('LOCAL PREVIEW' in normalized) == (not bool(args.public_url)), 'PDF preview/public label does not match the verification mode.')
                empty = [i + 1 for i, page_ in enumerate(document)
                         if len(page_.get_text().strip()) < 100 and not page_.get_images()]
                check(not empty, f'Unexpected empty PDF pages: {empty}')
                checks.update(pdf_page_count=len(document), pdf_empty_pages=empty,
                              pdf_text_audit='All section headings, image credits, and expected preview/public label found; requested sentence absent.')
        checks.update(pdf_path=str(args.pdf.resolve()), pdf=str(args.pdf.resolve()), footer_url=loaded,
                      pdf_url=loaded, pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                      public=bool(args.public_url), public_pdf=bool(args.public_url), verification_passed=True)
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=ROOT / 'artifacts/site-update')
    parser.add_argument('--public-url', help='Verify an already published report and label the PDF with its public URL')
    parser.add_argument('--pdf', type=Path)
    parser.add_argument('--chrome', default=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    args = parser.parse_args()
    if args.public_url:
        try:
            public_url(args.public_url)
        except ValueError as error:
            parser.error(str(error))
    artifacts = ROOT / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    args.pdf = args.pdf or artifacts / ('page.pdf' if args.public_url else 'report-preview.pdf')
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    checks = {'schema_version': 1, 'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'verification_passed': False,
              'public': bool(args.public_url), 'public_pdf': bool(args.public_url)}
    errors = []
    try:
        if args.public_url:
            verify(args.public_url, args, checks, errors)
        else:
            with report_server(args.site.resolve()) as target:
                verify(target, args, checks, errors)
    except Exception as error:
        errors.append(f'{type(error).__name__}: {error}')
        checks['verification_passed'] = False
    finally:
        checks['browser_errors'] = checks['errors'] = errors
        (artifacts / 'web-checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
