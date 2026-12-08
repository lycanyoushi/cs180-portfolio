"""Build the public static report from measured results. No project source is copied."""
from __future__ import annotations
import argparse
import csv
from html import escape
import json
from pathlib import Path
import shutil
import statistics
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROVIDED = ['cathedral','monastery','tobolsk','church','emir','harvesters','icon','ilemselga',
            'melons','religous_painting','self_portrait','siren','three_generations','wharf']
TITLES = {'religous_painting':'Religious painting','self_portrait':'Self portrait',
          'three_generations':'Three generations','cotton_mill':'Cotton mill',
          'on_the_river':'On the river'}


def title(name):
    return TITLES.get(name, name.replace('_',' ').capitalize())


def pair(values):
    return '(' + ', '.join(str(v) for v in values) + ')'


def image_tag(src, alt, *, eager=False):
    return f'<img src="assets/{escape(src)}" alt="{escape(alt)}" loading="{"eager" if eager else "lazy"}" decoding="async">'


def comparison(before, after, label, *, left='Unaligned', right='Aligned', eager=False):
    loading = 'eager' if eager else 'lazy'
    return f'''<div class="comparison">
      <img class="before" src="assets/{escape(before)}" alt="{escape(label + ': ' + left)}" loading="{loading}">
      <img class="after" src="assets/{escape(after)}" alt="{escape(label + ': ' + right)}" loading="{loading}">
      <span class="compare-label left">{escape(left)}</span><span class="compare-label right">{escape(right)}</span>
      <span class="compare-handle" aria-hidden="true">↔</span>
      <input type="range" min="0" max="100" value="50" aria-label="{escape(label)}: reveal before and after images">
    </div>'''


def build(output=ROOT / 'web', results_dir=ROOT / 'outputs'):
    output, results_dir = Path(output), Path(results_dir)
    assets = output / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    source_list = json.loads((ROOT / 'sources.json').read_text(encoding='utf-8'))
    sources = {s['name']:s for s in source_list}
    names = PROVIDED + list(sources)
    reviews = json.loads((ROOT / 'reviews.json').read_text(encoding='utf-8'))
    records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(results_dir.glob('*.result.json'))]
    records = [r for r in records if r['name'] in names]
    by_key = {r['key']: r for r in records}
    baseline = [by_key[f'{name}_pyramid_ncc_intensity'] for name in names]
    if len(baseline) != 17 or len({r['name'] for r in baseline}) != 17:
        raise ValueError('The report requires all 14 supplied and exactly 3 selected scans')
    single = [by_key[f'{name}_single_{metric}_intensity'] for name in PROVIDED[:3] for metric in ('l2','ncc')]
    emir = by_key['emir_pyramid_ncc_intensity']
    edge = by_key['emir_pyramid_ncc_gradient']
    harvesters = by_key['harvesters_pyramid_ncc_intensity']
    for record in [*baseline, *single, edge]:
        for filename in record['files'].values():
            shutil.copy2(results_dir / filename, assets / filename)
    for name in ('styles.css','script.js'):
        shutil.copy2(ROOT / 'report_assets' / name, output / name)
    # Keep the same original Bootstrap/Grayscale theme as Project 0. Its source
    # assets and licenses are bundled here so rebuilding does not need Project 0.
    theme = ROOT / 'report_assets' / 'theme'
    for source in theme.rglob('*'):
        if source.is_file() and source.suffix in {'.css', '.js', '.txt'}:
            destination = output / source.relative_to(theme)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    # Emir comparisons must use the SAME spatial rectangle, even though the
    # failed and corrected shifts have different valid-overlap bounds.
    a = emir['common_bounds_y0_y1_x0_x1']
    b = edge['common_bounds_y0_y1_x0_x1']
    y0, y1, x0, x1 = max(a[0],b[0]), min(a[1],b[1]), max(a[2],b[2]), min(a[3],b[3])
    my, mx = int((y1-y0)*0.04), int((x1-x0)*0.04)
    emir_compare = []
    for record, bounds, suffix in ((emir,a,'raw'),(edge,b,'edges')):
        original = Image.open(results_dir / record['files']['full'])
        cropped = original.crop((x0-bounds[2]+mx, y0-bounds[0]+my,
                                 x1-bounds[2]-mx, y1-bounds[0]-my))
        cropped.thumbnail((1400,1400), Image.Resampling.LANCZOS)
        filename = f'emir_comparison_{suffix}.jpg'
        cropped.save(assets / filename, quality=92, subsampling=0)
        emir_compare.append(filename)

    replacements = {}
    replacements['HERO_COMPARISON'] = comparison(edge['files']['before'], edge['files']['preview'], 'Emir alignment', eager=True)
    replacements['ALIGNED_COUNT'] = str(sum(reviews[r['name']]['status']=='aligned' for r in baseline))
    replacements['MAX_TOTAL'] = f"{max(r['total_seconds'] for r in baseline):.2f}"
    replacements['MAX_ALIGN'] = f"{max(r['alignment_seconds'] for r in baseline):.2f}"
    replacements['MEDIAN_ALIGN'] = f"{statistics.median(r['alignment_seconds'] for r in baseline):.2f}"
    replacements['HARVESTERS_DYDX'] = pair(harvesters['green_dy_dx'])
    replacements['HARVESTERS_XY'] = pair(harvesters['green_xy'])
    replacements['SINGLE_IMAGES'] = ''.join(
        f'<figure><a href="assets/{r["files"]["full"]}">{image_tag(r["files"]["preview"],title(r["name"])+", single-scale L2")}</a>'
        f'<figcaption>{escape(title(r["name"]))} · single-scale L2</figcaption></figure>'
        for r in single if r['settings']['metric']=='l2')
    replacements['SINGLE_ROWS'] = ''.join(
        f'<tr><td>{escape(title(r["name"]))}</td><td>{r["settings"]["metric"].upper()}</td>'
        f'<td class="code">{pair(r["green_xy"])}</td><td class="code">{pair(r["red_xy"])}</td><td>{r["alignment_seconds"]:.2f} s</td></tr>'
        for r in single)
    replacements['PYRAMID_DIAGRAM'] = '<p class="pyramid-direction">Start small ↓ refine toward the original</p>' + ''.join(
        f'<div class="pyramid-level" style="width:{35+i*15}%">L{step["level"]} · {step["shape"][0]} × {step["shape"][1]}</div>'
        for i, step in enumerate(harvesters['green_trace']))
    replacements['TRACE_ROWS'] = ''.join(
        f'<tr><td>{s["level"]}</td><td>{s["shape"][0]} × {s["shape"][1]}</td><td class="code">{pair(s["center_dy_dx"])}</td>'
        f'<td class="code">{pair(s["correction_dy_dx"])}</td><td class="code">{pair(s["shift_dy_dx"])}</td><td>{s["candidates"]}</td></tr>'
        for s in harvesters['green_trace'])
    cards = []
    rows = []
    for record in baseline:
        name, files = record['name'], record['files']
        review = reviews[name]
        failed = review['status']=='failure'
        source = sources.get(name)
        credit = (f'<p class="source-credit"><a href="{source["item_url"]}">{escape(source["title"])}</a> · LoC {source["resource_id"]}</p>' if source else '')
        status = '<span class="status failure">Failure</span>' if failed else '<span class="status">Aligned*</span>'
        cards.append(f'''<article class="result-card" data-group="{record['input_group']}" id="photo-{name}">
          <a class="result-image" href="assets/{files['full']}" aria-label="Open full-resolution {escape(title(name))}">{image_tag(files['preview'], title(name)+', raw-pixel NCC pyramid result')}</a>
          <div class="result-head"><h3>{escape(title(name))}</h3><span>{'Selected scan' if source else 'Provided scan'}</span></div>
          <p>{escape(review['note'])}</p>{credit}
          <div class="offsets"><span>G {pair(record['green_xy'])}</span><span>R {pair(record['red_xy'])}</span><span>(x, y)</span></div>
          <div class="card-links"><a href="assets/{files['before']}">Unaligned stack</a><a href="assets/{files['detail']}">Full-size detail</a></div>
        </article>''')
        rows.append(f'<tr><td>{escape(title(name))}</td><td class="code">{pair(record["green_xy"])}</td><td class="code">{pair(record["red_xy"])}</td>'
                    f'<td>{len(record["green_trace"])}</td><td>{record["alignment_seconds"]:.2f} / {record["total_seconds"]:.2f}</td><td>{status}</td></tr>')
    replacements['GALLERY'] = ''.join(cards)
    replacements['BASELINE_ROWS'] = ''.join(rows)
    replacements['EXTENSION_COMPARISON'] = comparison(*emir_compare, 'Emir features', left='Raw NCC', right='Edge NCC')
    replacements['EMIR_ROWS'] = ''.join(f'<tr><td>{label}</td><td class="code">{pair(r["green_xy"])}</td><td class="code">{pair(r["red_xy"])}</td></tr>'
                                      for r,label in ((emir,'Raw pixels'),(edge,'Gradients')))
    replacements['PRINT_EMIR'] = ''.join(f'<figure>{image_tag(filename,"Emir: "+label)}<figcaption>{label}</figcaption></figure>'
                                        for filename,label in zip(emir_compare,('Raw-pixel NCC: failed red alignment','Gradient NCC: corrected alignment')))
    replacements['SOURCE_LINKS'] = ''.join(f'<p><a href="{s["item_url"]}">{escape(s["title"])}</a> — additional scan {s["resource_id"]}; the original 16-bit TIFF separation negative was processed.</p>' for s in source_list)
    template = (ROOT / 'report_assets' / 'template.html').read_text(encoding='utf-8')
    for key,value in replacements.items():
        template = template.replace('@@'+key+'@@',value)
    if '@@' in template:
        raise ValueError('An unfilled report placeholder remains')
    (output / 'index.html').write_text(template,encoding='utf-8')
    fields = ['image','group','method','metric','features','green_x','green_y','red_x','red_y','levels','alignment_seconds','total_seconds']
    with (output / 'offsets.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for r in records:
            writer.writerow(dict(image=r['name'],group=r['input_group'],method=r['method'],metric=r['settings']['metric'],features=r['settings']['features'],
                                 green_x=r['green_xy'][0],green_y=r['green_xy'][1],red_x=r['red_xy'][0],red_y=r['red_xy'][1],levels=len(r['green_trace']),
                                 alignment_seconds=round(r['alignment_seconds'],4),total_seconds=round(r['total_seconds'],4)))
    print(f'Built {output / "index.html"}: {len(baseline)} baseline images, {len(single)} single-scale runs, 1 extension.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'web')
    parser.add_argument('--results',type=Path,default=ROOT/'outputs')
    args=parser.parse_args()
    build(args.output,args.results)
