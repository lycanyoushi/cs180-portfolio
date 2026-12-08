"""Build the public Project 2 report from outputs/report.json and its figures.

Only referenced images and the bundled presentation theme enter the public site.
Paragraphs in the locally generated manifest are trusted HTML; all other text,
including the required convolution code excerpt, is escaped.
"""
from __future__ import annotations

import argparse
from html import escape
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
THEME_SUFFIXES = {'.css', '.js', '.ico', '.txt'}
PREPARED_INPUT_NAMES = {'derek.jpg', 'nutmeg.jpg', 'astronaut.jpg', 'coffee.jpg'}


def text(value):
    return escape(str(value), quote=True)


def figure_path(value, results):
    """Resolve a manifest image inside results, rejecting accidental code copies."""
    relative = PurePosixPath(str(value).replace('\\', '/'))
    if relative.is_absolute() or '..' in relative.parts or ':' in str(relative):
        raise ValueError(f'Figure must be relative to the outputs directory: {value}')
    source = (results / Path(*relative.parts)).resolve()
    if not source.is_relative_to(results.resolve()) or source.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f'Expected a raster image inside outputs: {value}')
    if not source.is_file():
        raise FileNotFoundError(f'Missing report figure: {source}. Run the experiments first.')
    return source, relative.as_posix()


def render_figure(figure, results, files, *, hero=False):
    source, relative = figure_path(figure['src'], results)
    files[relative] = source
    url = 'assets/' + quote(relative, safe='/')
    alt = figure.get('alt') or figure.get('caption') or source.stem.replace('_', ' ')
    caption = figure.get('caption', '')
    wide = ' figure-wide' if figure.get('wide') else ''
    dimensions = ''
    try:
        from PIL import Image
        with Image.open(source) as image:
            dimensions = f' width="{image.width}" height="{image.height}"'
    except ImportError:
        pass
    return f'''<figure class="report-figure{wide}{' hero-figure' if hero else ''}">
  <a class="figure-link" href="{url}" aria-label="{text('Open full-size image: ' + str(alt))}">
    <img src="{url}" alt="{text(alt)}"{dimensions} loading="{'eager' if hero else 'lazy'}" decoding="async"{' fetchpriority="high"' if hero else ''}>
    <span class="image-hint" aria-hidden="true">View full size ↗</span>
  </a>
  <figcaption>{text(caption)}</figcaption>
</figure>'''


def render_table(table):
    headers = ''.join(f'<th scope="col">{text(h)}</th>' for h in table['headers'])
    rows = ''.join('<tr>' + ''.join(f'<td>{text(cell)}</td>' for cell in row) + '</tr>'
                   for row in table['rows'])
    return (f'<div class="table-scroll" role="region" aria-label="Experiment measurements" tabindex="0">'
            f'<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>')


def render_sources(report):
    """Publish readable provenance, keeping raw hashes and archives private."""
    manifest = ROOT / 'sources.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'No image credits at {manifest}. Run python fetch_data.py first.')
    sources = json.loads(manifest.read_text(encoding='utf-8'))
    entries = []
    for source in sources.get('sources', []):
        url = source.get('source_url')
        link = ''
        if url:
            if urlsplit(url).scheme not in {'http', 'https'}:
                raise ValueError(f'Expected an HTTP(S) image credit: {url}')
            link = f'<a href="{text(url)}">Original source ↗</a>'
        elif 'Project 0' in source.get('credit', '') or 'Project 0' in source.get('title', ''):
            link = '<a href="../">Project 0 photographs ↗</a>'
        entries.append(f'''<article class="credit-card">
  <p class="eyebrow">{text(Path(source['file']).name)}</p>
  <h2>{text(source['title'])}</h2>
  <p>{text(source.get('credit', ''))}</p>
  <p class="credit-processing">{text(source.get('processing', ''))}</p>
  {link}
</article>''')
    notes = ''.join(f'<p>{text(sources[key])}</p>' for key in ('provenance_note', 'fallback_note') if sources.get(key))
    template = (ROOT / 'report_assets' / 'sources.html').read_text(encoding='utf-8')
    for key, value in {'AUTHOR': text(report.get('author', 'Ang Cheng Jun, Lucas')),
                       'NOTES': notes, 'CREDITS': '\n'.join(entries)}.items():
        template = template.replace('@@' + key + '@@', value)
    return template


def render_print_credits():
    manifest = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
    entries = []
    for source in manifest['sources']:
        title = text(source['title'])
        if source.get('source_url'):
            title = f'<a href="{text(source["source_url"])}">{title}</a>'
        entries.append(f'<dt>{text(Path(source["file"]).name)} · {title}</dt><dd>{text(source.get("credit", ""))}</dd>')
    notes = ''.join(f'<p>{text(manifest[key])}</p>' for key in ('provenance_note', 'fallback_note') if manifest.get(key))
    return '<section class="print-credits"><h2>Image credits &amp; provenance</h2>' + notes + '<dl>' + ''.join(entries) + '</dl></section>'


def build(output=None, results_dir=None):
    """Build and return the report directory; default destination is Project 2/web."""
    output = Path(output).resolve() if output is not None else ROOT / 'web'
    results = Path(results_dir).resolve() if results_dir is not None else ROOT / 'outputs'
    manifest = results / 'report.json'
    if not manifest.is_file():
        raise FileNotFoundError(
            f'No report manifest at {manifest}. Run python main.py first, '
            'then run python build_report.py again.')
    report = json.loads(manifest.read_text(encoding='utf-8'))
    sections = report.get('sections', [])
    if not sections:
        raise ValueError('The report manifest contains no sections. Run the experiments first.')
    ids = [section['id'] for section in sections]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r'[a-z][a-z0-9-]*', id_) for id_ in ids):
        raise ValueError('Each report section needs a unique lowercase HTML id.')
    if set(ids) & {'page-top', 'overview', 'main-content', 'sources', 'navbarResponsive', 'mainNav'}:
        raise ValueError('Report section id conflicts with a reserved page id.')
    files = {}
    hybrid_demo = ''
    if report.get('hybrid_demo'):
        demo = report['hybrid_demo']
        source, relative = figure_path(demo['src'], results)
        files[relative] = source
        url = 'assets/' + quote(relative, safe='/')
        hybrid_demo = f'''<div class="hybrid-demo">
  <p class="eyebrow text-accent">One image, two viewing scales</p>
  <p class="hybrid-instructions">Reduce the display size to emphasize low frequencies, then enlarge it to inspect the fine detail. Select the image to open the standalone hybrid.</p>
  <div class="hybrid-controls"><label for="hybrid-width">Display width</label><input id="hybrid-width" type="range" min="80" max="480" value="320" step="1" aria-describedby="hybrid-width-value"><output for="hybrid-width" id="hybrid-width-value">320 px</output></div>
  <div class="hybrid-canvas"><a href="{url}" aria-label="Open standalone hybrid at full size"><img src="{url}" alt="{text(demo.get('alt', 'Hybrid image at adjustable viewing size'))}" loading="lazy" decoding="async"></a></div>
</div>'''
    rendered = []
    contents = []
    for index, section in enumerate(sections, 1):
        title = text(section['title'])
        id_ = section['id']
        kicker = text(section.get('kicker', f'{index:02d}'))
        paragraphs = '\n'.join(f'<p>{paragraph}</p>' for paragraph in section.get('paragraphs', []))
        figures = '\n'.join(render_figure(figure, results, files) for figure in section.get('figures', []))
        code = (f'<div class="code-panel"><p class="eyebrow">Implementation excerpt</p>'
                f'<pre tabindex="0"><code>{text(section["code"])}</code></pre></div>'
                if section.get('code') else '')
        table = render_table(section['table']) if section.get('table') else ''
        rendered.append(f'''<section class="project-section report-section{' bg-light' if index % 2 else ''}" id="{id_}" aria-labelledby="{id_}-title">
  <div class="container px-4 px-lg-5">
    <div class="report-section-heading"><p class="eyebrow text-accent">{kicker}</p><h2 class="section-title" id="{id_}-title">{title}</h2></div>
    <div class="report-copy">{paragraphs}</div>
    {code}{table}
    {hybrid_demo if id_ == 'hybrids' else ''}
    {'<div class="figure-grid">' + figures + '</div>' if figures else ''}
  </div>
</section>''')
        contents.append(f'<a href="#{id_}" class="contents-link"><span>{index:02d}</span><span>{title}</span><span aria-hidden="true">↗</span></a>')

    hero = report.get('hero') or next((f for s in sections for f in s.get('figures', [])), None)
    hero_html = render_figure(hero, results, files, hero=True) if hero else ''
    stats = ''.join(f'<div class="metric"><strong>{text(stat["value"])}</strong><span>{text(stat["label"])}</span></div>'
                    for stat in report.get('stats', []))
    sources = []
    for source in report.get('sources', []):
        url = source['url']
        if urlsplit(url).scheme not in {'https', 'http'} and url != 'sources.html':
            raise ValueError(f'Expected an HTTP(S) source link or sources.html: {url}')
        sources.append(f'<li><a href="{text(url)}">{text(source["title"])}</a></li>')
    source_page = render_sources(report) if any(source['url'] == 'sources.html' for source in report.get('sources', [])) else None
    template = (ROOT / 'report_assets' / 'template.html').read_text(encoding='utf-8')
    replacements = {
        'TITLE': text(report.get('title', 'Fun with Filters and Frequencies!')),
        'SUBTITLE': text(report.get('subtitle', 'CS180 Project 2')),
        'AUTHOR': text(report.get('author', 'Ang Cheng Jun, Lucas')),
        'HERO': hero_html, 'STATS': stats, 'CONTENTS': '\n'.join(contents),
        'SECTIONS': '\n'.join(rendered), 'SOURCES': '\n'.join(sources),
        'PRINT_CREDITS': render_print_credits() if source_page is not None else '',
        'FIRST_SECTION': ids[0],
    }
    for key, value in replacements.items():
        template = template.replace('@@' + key + '@@', value)
    if re.search(r'@@[A-Z_]+@@', template):
        raise ValueError('An unfilled report template placeholder remains.')

    # Assemble into a fresh directory so stale images/source files cannot leak
    # into a rebuilt public report. Replace only this builder's named output.
    if output in {ROOT, ROOT.parent, results} or output.is_relative_to(results) or results.is_relative_to(output):
        raise ValueError('The public report destination must be separate from the project source and outputs.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.project2-report-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'report'
        staging.mkdir()
        for relative, source in files.items():
            destination = staging / 'assets' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        # Different JPEG codecs produce different bytes for the same quality.
        # Serve the four exact prepared input snapshots so the private package
        # can restore the published experiment inputs without re-encoding them.
        provenance = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
        for item in provenance['sources']:
            if not item.get('prepared_url'):
                continue
            filename = Path(item['file']).name
            expected_url = 'https://musical-scone-86c87c.netlify.app/project2/source-inputs/' + filename
            if (filename not in PREPARED_INPUT_NAMES or item['file'] != 'data/' + filename
                    or item['prepared_url'] != expected_url):
                raise ValueError('Unexpected prepared source image in the public snapshot list.')
            source = ROOT / 'data' / filename
            if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f'Prepared input differs from the recorded experiment: {filename}')
            destination = staging / 'source-inputs' / filename
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(source, destination)
        theme = ROOT / 'report_assets' / 'theme'
        for source in theme.rglob('*'):
            if source.is_file() and source.suffix.lower() in THEME_SUFFIXES:
                destination = staging / source.relative_to(theme)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        for filename in ('styles.css', 'script.js'):
            shutil.copy2(ROOT / 'report_assets' / filename, staging / filename)
        (staging / 'index.html').write_text(template, encoding='utf-8')
        if source_page is not None:
            (staging / 'sources.html').write_text(source_page, encoding='utf-8')
        if output.exists():
            previous = output / 'index.html'
            if not previous.is_file() or 'Project2 Report Builder' not in previous.read_text(encoding='utf-8'):
                raise ValueError(f'Refusing to replace a directory not created by this report builder: {output}')
            shutil.rmtree(output)
        shutil.move(str(staging), str(output))
    print(f'Built {output / "index.html"}: {len(sections)} sections, {len(files)} public figures.')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--results', type=Path, help='Directory containing report.json and its figures')
    args = parser.parse_args()
    try:
        build(args.output, args.results)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f'{error}\n')
