"""Stage Projects 0, 1, and 2 as one website without changing the original site.

Writes artifacts/site-update and existing-site-update.zip. This only prepares
local upload files; it does not deploy or change any hosting configuration.
"""
from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import tempfile
from urllib.parse import unquote, urlsplit
import zipfile

from build_report import build

ROOT = Path(__file__).resolve().parent
PUBLIC_TYPES = {'.html', '.css', '.js', '.jpg', '.jpeg', '.png', '.gif', '.ico', '.svg', '.webp', '.csv', '.txt'}
DIRECTORY_TYPES = {
    'assets': {'.jpg', '.jpeg', '.png', '.gif', '.ico', '.svg', '.webp'},
    'css': {'.css'}, 'js': {'.js'}, 'licenses': {'.txt'},
}


def copy_public_report(source, destination):
    """Copy only a report's explicitly recognized presentation files."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('index.html', 'sources.html', 'styles.css', 'script.js', 'offsets.csv'):
        file = source / name
        if file.is_file():
            shutil.copy2(file, destination / name)
    for directory, suffixes in DIRECTORY_TYPES.items():
        for file in (source / directory).rglob('*'):
            if file.is_file() and file.suffix.lower() in suffixes:
                target = destination / file.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, target)


def add_project2_link(index, href):
    html = index.read_text(encoding='utf-8')
    navigation = re.search(r'<nav\b[^>]*\bid="mainNav"[\s\S]*?</nav>', html)
    if navigation is None:
        raise ValueError(f'Could not find the shared navigation in {index}')
    original = navigation.group()
    if re.search(r'href=["\'][^"\']*project2/?["\']', original):
        return
    updated, count = re.subn(r'</ul>', f'<li class="nav-item"><a class="nav-link" href="{href}">Project 2</a></li>\n</ul>', original, count=1)
    if count != 1:
        raise ValueError(f'Could not find the navigation list in {index}')
    html = html[:navigation.start()] + updated + html[navigation.end():]
    index.write_text(html, encoding='utf-8')


class LocalReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.references = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.ids.add(attrs['id'])
        for attribute in ('href', 'src'):
            if attrs.get(attribute):
                self.references.append(attrs[attribute])


def validate_site(site):
    """Fail before packaging if a public page has a broken local link or image."""
    parsed = {}
    for file in site.rglob('*.html'):
        parser = LocalReferences()
        parser.feed(file.read_text(encoding='utf-8'))
        parsed[file.resolve()] = parser
    failures = []
    for file, parser in parsed.items():
        for reference in parser.references:
            url = urlsplit(reference)
            if url.scheme or url.netloc:
                continue
            if not url.path:
                target = file
            elif url.path.startswith('/'):
                target = (site / unquote(url.path).lstrip('/')).resolve()
            else:
                target = (file.parent / unquote(url.path)).resolve()
            if target.is_dir():
                target = target / 'index.html'
            if not target.is_relative_to(site.resolve()) or not target.is_file():
                failures.append(f'{file.relative_to(site)} -> {reference}')
            elif url.fragment and target in parsed and unquote(url.fragment) not in parsed[target].ids:
                failures.append(f'{file.relative_to(site)} -> missing fragment {reference}')
    if failures:
        raise ValueError('Broken local site references:\n' + '\n'.join(failures))
    return len(parsed)


def main():
    project0 = ROOT.parent / 'Project 0'
    project1 = ROOT.parent / 'Project 1' / 'web'
    if not (project0 / 'index.html').is_file():
        raise SystemExit('Place the existing Project 0 website beside Project 2 to build the site update.')
    if not (project1 / 'index.html').is_file():
        project1 = project0 / 'project1'
    if not (project1 / 'index.html').is_file():
        raise SystemExit('Project 1 has no built report. Run its build_report.py before building the combined site.')
    artifacts = ROOT / 'artifacts'
    artifacts.mkdir(exist_ok=True)
    target = (artifacts / 'site-update').resolve()
    # The only directory replaced recursively is this fixed generated artifact.
    if target.parent != artifacts.resolve() or not target.is_relative_to(ROOT):
        raise ValueError('The site output must remain inside Project 2/artifacts.')
    with tempfile.TemporaryDirectory(prefix='.site-build-', dir=artifacts) as temporary:
        staging = Path(temporary).resolve() / 'site'
        copy_public_report(project0, staging)
        copy_public_report(project1, staging / 'project1')
        build(output=staging / 'project2')
        add_project2_link(staging / 'index.html', 'project2/')
        add_project2_link(staging / 'project1' / 'index.html', '../project2/')
        # Bundle the same Bootstrap version so Project 0 navigation works offline.
        home = staging / 'index.html'
        html = home.read_text(encoding='utf-8')
        cdn = 'https://cdn.jsdelivr.net/npm/bootstrap@5.2.3/dist/js/bootstrap.bundle.min.js'
        if cdn in html:
            (staging / 'js').mkdir(exist_ok=True)
            shutil.copy2(ROOT / 'report_assets/theme/js/bootstrap.bundle.min.js', staging / 'js/bootstrap.bundle.min.js')
            home.write_text(html.replace(cdn, 'js/bootstrap.bundle.min.js'), encoding='utf-8')
        pages = validate_site(staging)
        files = sorted(file for file in staging.rglob('*') if file.is_file())
        unexpected = [file for file in files if file.suffix.lower() not in PUBLIC_TYPES]
        if unexpected:
            raise ValueError(f'Unexpected public files: {unexpected}')
        archive_path = ROOT / 'existing-site-update.zip'
        temporary_archive = Path(temporary) / archive_path.name
        with zipfile.ZipFile(temporary_archive, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for file in files:
                archive.write(file, file.relative_to(staging).as_posix())
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(staging), str(target))
        temporary_archive.replace(archive_path)
    print(f'Validated {pages} pages. Staged existing site: {target}')
    print('Project 0: /; Project 1: /project1/; Project 2: /project2/')
    print(f'{archive_path.name}: {len(files)} files, {archive_path.stat().st_size / 1_000_000:.2f} MB')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
