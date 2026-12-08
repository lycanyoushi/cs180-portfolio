"""Update the existing Project 0 website with Project 1 at /project1/.

Creates a complete upload directory and ZIP for the EXISTING site. It does not
create a hosting project or change the linked Netlify site identifier.
"""
from pathlib import Path
import shutil
import zipfile

from build_report import build

ROOT = Path(__file__).resolve().parent


def main():
    project0 = ROOT.parent / 'Project 0'
    if not (project0 / 'index.html').is_file():
        raise SystemExit('Place the existing Project 0 website beside Project 1 to build the site update.')
    # Keep the report within the existing site's source tree.
    build(output=project0 / 'project1')
    output = ROOT / 'artifacts' / 'site-update'
    output.mkdir(parents=True, exist_ok=True)
    files = [project0 / 'index.html']
    for directory in ('assets', 'css', 'js', 'licenses', 'project1'):
        files.extend(p for p in (project0 / directory).rglob('*')
                     if p.is_file() and p.suffix.lower() in
                     {'.html', '.css', '.js', '.jpg', '.jpeg', '.png', '.gif', '.ico', '.svg', '.csv', '.txt'})
    for source in files:
        target = output / source.relative_to(project0)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    # Bundle only the allowlisted public files, never input archives or code.
    target_zip = ROOT / 'existing-site-update.zip'
    with zipfile.ZipFile(target_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for source in files:
            relative = source.relative_to(project0).as_posix()
            archive.write(output / relative, relative)
    print(f'Existing site updated: {output}')
    print(f'Home: / (Project 0); new page: /project1/')
    print(f'{target_zip.name}: {len(files)} files, {target_zip.stat().st_size / 1_000_000:.2f} MB')


if __name__ == '__main__':
    main()
