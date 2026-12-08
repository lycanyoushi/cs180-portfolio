"""Reproduce every figure and metric: python main.py --config data/dataset.json."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from geometry import computeH, project, warp, mosaic, cylindrical
from features import extract, match_features, ransac
from manual_refine import refine_landmarks

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'figure.facecolor': '#f3efe6', 'axes.facecolor': '#f3efe6', 'text.color': '#20251f', 'axes.titleweight': 'bold'})


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)/255


def save_image(name, image):
    Image.fromarray(np.uint8(np.clip(image, 0, 1)*255+.5)).save(OUT/name, quality=94)


def panel(name, images, titles, columns=None, points=None):
    columns = columns or len(images)
    rows = int(np.ceil(len(images)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(6*columns, 4.4*rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i >= len(images):
            continue
        ax.imshow(np.clip(images[i], 0, 1))
        ax.set_title(titles[i], pad=12)
        if points is not None:
            p = np.asarray(points[i])
            ax.scatter(p[:, 0], p[:, 1], s=24, c='#ff563d', edgecolors='white', linewidths=.4)
            for j, (x, y) in enumerate(p):
                ax.annotate(str(j+1), (x, y), xytext=(4, -5), textcoords='offset points', color='white', fontsize=9, bbox=dict(facecolor='black', alpha=.6, pad=1, edgecolor='none'))
    fig.tight_layout(pad=1.3)
    fig.savefig(OUT/name, dpi=130, bbox_inches='tight')
    plt.close(fig)


def corner_plot(name, im, feature):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, pts, title in zip(axes, [feature['candidates'], feature['points']], ['Harris local maxima', 'ANMS selection']):
        ax.imshow(im)
        ax.scatter(pts[:, 0], pts[:, 1], s=5 if len(pts)>1000 else 9, c='#f06b35', alpha=.8, linewidths=0)
        ax.set_title(f'{title} · {len(pts)} points')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=140, bbox_inches='tight')
    plt.close(fig)


def descriptor_plot(name, feature):
    count = min(12, len(feature['points']))
    ids = np.linspace(0, len(feature['points'])-1, count, dtype=int)
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.7))
    for ax, i in zip(axes.flat, ids):
        ax.imshow(feature['descriptors'][i].reshape(8, 8), cmap='gray', vmin=-2, vmax=2, interpolation='nearest')
        x, y = feature['points'][i]
        ax.set_title(f'({x:.0f}, {y:.0f})', fontsize=9)
        ax.axis('off')
    fig.suptitle('8 × 8 descriptors · zero mean / unit standard deviation · shared display range [−2, 2]')
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=130, bbox_inches='tight')
    plt.close(fig)


def match_plot(name, images, a, b, mask=None):
    h = max(im.shape[0] for im in images)
    w = sum(im.shape[1] for im in images)
    canvas = np.ones((h, w, 3), dtype=float)*.08
    canvas[:images[0].shape[0], :images[0].shape[1]] = images[0]
    canvas[:images[1].shape[0], images[0].shape[1]:] = images[1]
    fig, ax = plt.subplots(figsize=(15, 5.8))
    ax.imshow(canvas)
    ids = np.linspace(0, len(a)-1, min(100, len(a)), dtype=int)
    for i in ids:
        col = '#71f58f' if mask is None or mask[i] else '#ff634f'
        ax.plot([a[i, 0], b[i, 0]+images[0].shape[1]], [a[i, 1], b[i, 1]], color=col, alpha=.65, linewidth=.7)
        ax.scatter([a[i, 0], b[i, 0]+images[0].shape[1]], [a[i, 1], b[i, 1]], s=6, color=col)
    ax.axis('off')
    ax.set_title(f'{len(a)} ratio-test matches; '+(f'{mask.sum()} RANSAC inliers (green), {len(a)-mask.sum()} rejected (red)' if mask is not None else 'before geometric verification')+f' · showing {len(ids)} links')
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=140, bbox_inches='tight')
    plt.close(fig)


def run(config):
    OUT.mkdir(exist_ok=True)
    cfg = json.loads(config.read_text(encoding='utf-8'))
    manual = json.loads((ROOT/cfg['manual_points']).read_text(encoding='utf-8'))
    metrics = {'seed': 180, 'config': str(config.relative_to(ROOT)), 'python': platform.python_version(), 'numpy': np.__version__, 'scenes': {}, 'rectifications': [], 'inputs': {}, 'recognition': {}}
    metrics['manual_points_sha256'] = hashlib.sha256((ROOT/cfg['manual_points']).read_bytes()).hexdigest()
    metrics['manual_point_origin'] = cfg.get('manual_point_origin', 'approximate_visual_seeds')
    metrics['rectification_point_origin'] = cfg.get('rectification_point_origin', 'unrecorded')
    features, images_all = {}, {}
    for scene in cfg['scenes']:
        name = scene['id']
        print('Processing', name, flush=True)
        images = [load(ROOT/f) for f in scene['images']]
        for side, path, im in zip(['left', 'right'], scene['images'], images):
            key = f'{name}-{side}'
            images_all[key] = im
            features[key] = extract(im)
            metrics['inputs'][path] = {'sha256': hashlib.sha256((ROOT/path).read_bytes()).hexdigest(), 'shape': list(im.shape), 'provenance': scene['provenance']}
        p, q = (np.array(manual[name][s], dtype=float) for s in ['left', 'right'])
        raw_q = q.copy()
        refinement = None
        if cfg.get('refine_manual_landmarks', False):
            q, refinement = refine_landmarks(images, p, q)
        Hm = computeH(p, q)
        manual_error = np.linalg.norm(project(Hm, p)-q, axis=1)
        man, hard, mm = mosaic(images, [Hm, np.eye(3)])
        save_image(f'{name}-manual.jpg', man)
        save_image(f'{name}-hard.jpg', hard)
        panel(f'{name}-sources.jpg', images, [scene['title']+' · left', scene['title']+' · right'])
        panel(f'{name}-manual-points.jpg', images, ['Visually selected landmarks · source', 'Same landmark IDs · reference'], points=[p, q])
        a, b = features[f'{name}-left'], features[f'{name}-right']
        matches, ratios = match_features(a['descriptors'], b['descriptors'])
        src, dst = a['points'][matches[:, 0]], b['points'][matches[:, 1]]
        H, inliers, rm = ransac(src, dst)
        auto, _, am = mosaic(images, [H, np.eye(3)])
        save_image(f'{name}-auto.jpg', auto)
        manual_label = 'Manual seeds + local refinement + least squares' if refinement else 'Hand-clicked landmarks + least squares'
        panel(f'{name}-comparison.jpg', [man, auto], [manual_label, 'Harris + ANMS + descriptors + RANSAC'], columns=2)
        corner_plot(f'{name}-corners.jpg', images[0], a)
        descriptor_plot(f'{name}-descriptors.jpg', a)
        match_plot(f'{name}-matches.jpg', images, src, dst)
        match_plot(f'{name}-inliers.jpg', images, src, dst, inliers)
        np.savez_compressed(OUT/f'{name}-audit.npz', manual_source=p, manual_target=q, manual_target_raw=raw_q, matched_source=src, matched_target=dst, ratios=ratios, inliers=inliers, H_manual=Hm, H_auto=H, source_descriptors=a['descriptors'], target_descriptors=b['descriptors'])
        metrics['scenes'][name] = {'title': scene['title'], 'provenance': scene['provenance'], 'manual_count': len(p), 'manual_rmse_px': float(np.sqrt(np.mean(manual_error**2))), 'H_manual': Hm.tolist(), 'H_auto': H.tolist(), 'manual_canvas': mm, 'automatic_canvas': am, 'ransac': rm, 'candidate_counts': [len(a['candidates']), len(b['candidates'])], 'anms_counts': [len(a['points']), len(b['points'])]}
        metrics['scenes'][name]['manual_refinement'] = refinement
        print(json.dumps(metrics['scenes'][name]['ransac']), flush=True)
    for item in cfg['rectifications']:
        im = load(ROOT/item['image'])
        metrics['inputs'][item['image']] = {'sha256': hashlib.sha256((ROOT/item['image']).read_bytes()).hexdigest(), 'shape': list(im.shape), 'provenance': item['provenance']}
        src = np.array(item['corners'], dtype=float)
        h, w = item['output_shape']
        dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        H = computeH(src, dst)
        results, times = [], []
        for method in ['nearest', 'bilinear']:
            duration = []
            for _ in range(3):
                t = time.perf_counter()
                result, mask, _ = warp(im, H, method=method, shape=(h, w), origin=(0, 0))
                duration.append(time.perf_counter()-t)
            results.append(result)
            times.append(float(np.median(duration)*1000))
            save_image(f"{item['id']}-{method}.jpg", result)
        panel(f"{item['id']}-source.jpg", [im], [item.get('source_caption','My own photograph · selected rectangular object')], points=[src])
        panel(f"{item['id']}-comparison.jpg", results, ['Nearest neighbor', 'Bilinear'])
        # Same tight crop in each output makes sampling differences visible.
        panel(f"{item['id']}-detail.jpg", [r[60:200, 40:200] for r in results], ['Nearest · 160 × 140 crop', 'Bilinear · same crop'])
        metrics['rectifications'].append(dict(item, H=H.tolist(), nearest_ms=times[0], bilinear_ms=times[1], corner_error_px=float(np.max(np.linalg.norm(project(H, src)-dst, axis=1)))))
    first = images_all[cfg['scenes'][0]['id']+'-left']
    cyl, _ = cylindrical(first, 1.0*first.shape[1])
    panel('cylindrical.jpg', [first, cyl], ['Original planar photo', 'Inverse cylindrical projection · f = image width'])
    # Optional Part B extension: graph discovery from an unordered six-image pool.
    keys = list(images_all)
    np.random.default_rng(180).shuffle(keys)
    edges, evaluations = [], []
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            a, b = features[keys[i]], features[keys[j]]
            pairs, _ = match_features(a['descriptors'], b['descriptors'])
            info = {'a': keys[i], 'b': keys[j], 'matches': len(pairs), 'accepted': False}
            if len(pairs) >= 12:
                try:
                    H, mask, rm = ransac(a['points'][pairs[:, 0]], b['points'][pairs[:, 1]], max_trials=1500)
                    # Require consensus spanning meaningful areas of both images.
                    spans = [float(np.prod(np.ptp(f['points'][pairs[mask, k]], axis=0))/np.prod(images_all[key].shape[:2])) for k, (f, key) in enumerate([(a, keys[i]), (b, keys[j])])]
                    info.update(rm, coverage=spans)
                    if rm['inliers'] >= 12 and rm['inlier_fraction'] >= .35 and min(spans) > .04:
                        info['accepted'] = True
                        edges.append([keys[i], keys[j]])
                except ValueError:
                    pass
            evaluations.append(info)
    remaining, components = set(keys), []
    while remaining:
        component, queue = set(), [min(remaining)]
        while queue:
            node = queue.pop()
            if node in component:
                continue
            component.add(node)
            for a, b in edges:
                if node in (a, b):
                    queue.append(b if node == a else a)
        remaining -= component
        components.append(sorted(component))
    metrics['recognition'] = {'unordered_inputs': keys, 'edges': edges, 'components': components, 'pair_evaluations': evaluations, 'criteria': '>=12 inliers, >=35% inlier fraction, >4% bounding-box coverage in each image'}
    (OUT/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('Recognition components:', components, flush=True)
    print('Saved executed results to', OUT, flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'data/dataset.json')
    args = parser.parse_args()
    run(args.config.resolve())
