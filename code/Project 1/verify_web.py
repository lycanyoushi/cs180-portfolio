"""Check the rendered report and export its printable version with a URL footer.

Optional tooling: pip install playwright (the installed Chrome browser is reused).
The original workspace stores this dependency only in artifacts/browser_tools.
"""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import sys
from package_submission import normalized_url, pdf_manifest_path, require_public_url

ROOT = Path(__file__).resolve().parent
local_tools = ROOT / 'artifacts' / 'browser_tools'
if local_tools.exists():
    sys.path.insert(0, str(local_tools))
from playwright.sync_api import sync_playwright


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8001/project1/')
    parser.add_argument('--public-url', help='Load and check this public webpage, then print its URL in the PDF footer')
    parser.add_argument('--pdf', type=Path, default=ROOT/'artifacts'/'report-preview.pdf')
    parser.add_argument('--chrome', default=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    args=parser.parse_args()
    try:
        target_url = require_public_url(args.public_url) if args.public_url else normalized_url(args.url)
    except ValueError as error:
        parser.error(str(error))
    artifacts=ROOT/'artifacts'; artifacts.mkdir(exist_ok=True)
    args.pdf.parent.mkdir(parents=True,exist_ok=True)
    errors=[]
    checks={}
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=args.chrome,headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
        page.on('pageerror',lambda error: errors.append(str(error)))
        page.on('response',lambda response: errors.append(f'HTTP {response.status}: {response.url}') if response.status>=400 else None)
        page.goto(target_url,wait_until='networkidle',timeout=60000)
        loaded_url = page.url
        if args.public_url:
            require_public_url(loaded_url)
        page.evaluate("""async () => {
            const images = [...document.images];
            images.forEach(img => img.loading = 'eager');
            await Promise.all(images.map(img => img.decode().catch(() => null)));
        }""")
        broken=page.evaluate("[...document.images].filter(i=>!i.complete||i.naturalWidth===0).map(i=>i.src)")
        assert not broken, f'Broken images: {broken}'
        assert page.locator('.result-card').count()==17
        checks['images_loaded']=page.locator('img').count()
        assert page.locator('#mainNav').evaluate("el => getComputedStyle(el).position") == 'fixed'
        assert page.locator('.masthead .hero-grid').count() == 1
        assert page.locator('.overview-card').count() == 3
        checks['project0_theme_structure']='fixed navigation, original masthead, three overview cards'
        page.get_by_role('button',name='Provided 14',exact=True).click()
        assert page.locator('.result-card:visible').count()==14
        page.get_by_role('button',name='Selected 3',exact=True).click()
        assert page.locator('.result-card:visible').count()==3
        page.get_by_role('button',name='All 17',exact=True).click()
        assert page.locator('.result-card:visible').count()==17
        checks['gallery_filters']='17 / 14 / 3 passed'
        slider=page.locator('.hero input[type=range]')
        slider.focus()
        slider.press('ArrowRight')
        assert slider.input_value()=='51'
        position=page.locator('.hero .comparison').evaluate("el=>el.style.getPropertyValue('--position')")
        assert position=='51%'
        slider.evaluate("el => { el.value = '50'; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        checks['keyboard_slider']='passed'
        page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
        page.wait_for_function("!document.querySelector('#mainNav').classList.contains('navbar-shrink')")
        page.screenshot(path=str(artifacts/'website-desktop.png'),full_page=True)
        page.screenshot(path=str(artifacts/'website-hero.png'))
        page.set_viewport_size({'width':390,'height':844})
        page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Mobile page overflows horizontally'
        menu=page.get_by_role('button',name='Open navigation')
        menu.click()
        page.wait_for_function("document.querySelector('#navbarResponsive').classList.contains('show')")
        assert menu.get_attribute('aria-expanded')=='true'
        page.locator('#navbarResponsive').get_by_role('link',name='Results',exact=True).click()
        page.wait_for_function("!document.querySelector('#navbarResponsive').classList.contains('show') && !document.querySelector('#navbarResponsive').classList.contains('collapsing')")
        assert menu.get_attribute('aria-expanded')=='false'
        checks['mobile_navigation']='opens, follows section link, closes'
        page.get_by_role('button',name='Selected 3',exact=True).click()
        assert page.locator('.result-card:visible').count()==3
        page.get_by_role('button',name='All 17',exact=True).click()
        page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
        page.screenshot(path=str(artifacts/'website-mobile.png'))
        checks['mobile_width_390']='passed'
        page.set_viewport_size({'width':1440,'height':1000})
        page.emulate_media(media='print')
        assert page.locator('.result-card:visible').count()==17
        assert page.locator('.print-pair:visible').count()==1
        assert not errors, errors
        url=target_url
        label='' if args.public_url else 'LOCAL PREVIEW · '
        footer=f'<div style="font-size:8px;width:100%;padding:0 12mm;color:#666;display:flex;justify-content:space-between"><span>{escape(label+url)}</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>'
        page.pdf(path=str(args.pdf),format='A4',print_background=True,prefer_css_page_size=True,
                 display_header_footer=True,header_template='<span></span>',footer_template=footer)
        checks['pdf']=str(args.pdf)
        checks['pdf_url']=url
        checks['public_pdf']=bool(args.public_url)
        checks.update(schema_version=1, verification_passed=True,
                      verified_url=target_url, loaded_url=loaded_url, footer_url=url,
                      pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest())
        browser.close()
    assert not errors, errors
    pdf_manifest_path(args.pdf).write_text(json.dumps(checks,indent=2),encoding='utf-8')
    checks['browser_errors']=errors
    (artifacts/'web-checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
