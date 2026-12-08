"""Local point picker: python select_points.py left.jpg right.jpg output.json."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
if '--project' in sys.argv or '--rectify' in sys.argv:
    import matplotlib
    matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from PIL import Image
import numpy as np
from point_provenance import top_left_corner_order


def select_rectifications(root):
    """Collect four real clicks per object without changing existing results midway."""
    config_path = root/'data/dataset.json'
    items = json.loads(config_path.read_text(encoding='utf-8'))['rectifications']
    points, events = {}, []
    state = {'index': 0, 'corners': []}
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.subplots_adjust(bottom=.13, top=.85)
    status = fig.text(.5, .97, '', ha='center', va='top', fontsize=12)
    undo = Button(fig.add_axes([.26, .025, .2, .05]), 'Undo last corner')
    save = Button(fig.add_axes([.5, .025, .25, .05]), 'Save and continue')
    labels = ['TOP LEFT', 'TOP RIGHT', 'BOTTOM RIGHT', 'BOTTOM LEFT']

    def draw(reset=False):
        limits = (ax.get_xlim(), ax.get_ylim())
        ax.clear()
        item = items[state['index']]
        ax.imshow(Image.open(root/item['image']))
        # Existing estimates are only a visual guide; every saved vertex requires a click.
        guide = np.array(item['corners'])
        ax.plot(*np.vstack([guide, guide[0]]).T, '--', color='cyan', alpha=.7)
        for i, point in enumerate(state['corners']):
            ax.plot(*point, 'o', color='#ef633d', markeredgecolor='white')
            ax.annotate(str(i+1), point, xytext=(5, 5), textcoords='offset points',
                        color='white', bbox=dict(facecolor='black', alpha=.7, pad=2))
        if reset:
            lo, hi = guide.min(axis=0), guide.max(axis=0)
            margin = np.maximum((hi-lo)*.28, 25)
            width, height = Image.open(root/item['image']).size
            ax.set_xlim(max(0, lo[0]-margin[0]), min(width-1, hi[0]+margin[0]))
            ax.set_ylim(min(height-1, hi[1]+margin[1]), max(0, lo[1]-margin[1]))
        else:
            ax.set_xlim(limits[0]); ax.set_ylim(limits[1])
        n = len(state['corners'])
        next_step = 'Click '+labels[n] if n < 4 else 'Four corners selected: press Save and continue.'
        status.set_text(f"Object {state['index']+1}/{len(items)}: {item['title']}\n{next_step}\n"
                        'Follow the real object edges. Cyan dashes are a guide, not saved points.\n'
                        'Order: top left, top right, bottom right, bottom left. Undo corrects a mistake.')
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes is not ax or event.button != 1 or fig.canvas.manager.toolbar.mode:
            return
        if len(state['corners']) >= 4 or event.xdata is None or event.ydata is None:
            return
        coordinate = [round(float(event.xdata), 4), round(float(event.ydata), 4)]
        state['corners'].append(coordinate)
        events.append({'object': items[state['index']]['id'], 'coordinate': coordinate,
                       'timestamp_utc': datetime.now(timezone.utc).isoformat()})
        draw()

    def undo_click(event):
        if state['corners']:
            state['corners'].pop()
            events.append({'object': items[state['index']]['id'], 'action': 'undo',
                           'timestamp_utc': datetime.now(timezone.utc).isoformat()})
            draw()

    def save_object(event):
        corners = np.asarray(state['corners'])
        if corners.shape != (4, 2):
            status.set_text('Select all four corners before saving.'); fig.canvas.draw_idle(); return
        edges = np.roll(corners, -1, axis=0)-corners
        cross = edges[:, 0]*np.roll(edges[:, 1], -1)-edges[:, 1]*np.roll(edges[:, 0], -1)
        if not np.all(cross > 0):
            status.set_text('Corners must go clockwise around a convex rectangle. Undo and retry.'); fig.canvas.draw_idle(); return
        points[items[state['index']]['id']] = list(state['corners'])
        state['index'] += 1
        if state['index'] < len(items):
            state['corners'] = []
            draw(reset=True)
            return
        output = root/'data/rectification_points.clicked.json'
        output.write_text(json.dumps(points, indent=2), encoding='utf-8')
        record = {'method': 'interactive_matplotlib_mouse_clicks', 'complete': True,
                  'finished_utc': datetime.now(timezone.utc).isoformat(),
                  'point_file_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                  'input_sha256': {item['image']: hashlib.sha256((root/item['image']).read_bytes()).hexdigest()
                                   for item in items}, 'events': events,
                  'corner_permutations': {name: top_left_corner_order(raw) for name, raw in points.items()},
                  'corner_ordering': 'Cyclic rotation of raw clockwise clicks to start at the top-left vertex; coordinates unchanged.'}
        (root/'data/rectification_clicks.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        current = json.loads(config_path.read_text(encoding='utf-8'))
        for item in current['rectifications']:
            raw = points[item['id']]
            item['corners'] = [raw[i] for i in record['corner_permutations'][item['id']]]
        current['rectification_point_origin'] = 'user_clicks'
        config_path.write_text(json.dumps(current, indent=2), encoding='utf-8')
        print('Saved actual corner clicks for both rectifications.', flush=True)
        plt.close(fig)

    fig.canvas.manager.set_window_title('Project 4 - Click four corners of each object')
    fig.canvas.mpl_connect('button_press_event', click)
    undo.on_clicked(undo_click)
    save.on_clicked(save_object)
    draw(reset=True)
    plt.show()


def select_project(root):
    """Record real mouse events; preserve existing data until all pairs are saved."""
    config_path = root/'data/dataset.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    scenes = config['scenes']
    points, events = {}, []
    state = {'scene': 0, 'left': [], 'right': []}
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5))
    fig.subplots_adjust(left=.03, right=.97, bottom=.13, top=.89, wspace=.04)
    undo_ax = fig.add_axes([.31, .025, .15, .05])
    save_ax = fig.add_axes([.51, .025, .2, .05])
    undo = Button(undo_ax, 'Undo last click')
    save = Button(save_ax, 'Save pair and continue')
    status = fig.text(.5, .955, '', ha='center', va='top', fontsize=12)

    def draw():
        scene = scenes[state['scene']]
        next_side = 'left' if len(state['left']) == len(state['right']) else 'right'
        for ax, side, path in zip(axes, ['left', 'right'], scene['images']):
            ax.clear()
            ax.imshow(Image.open(root/path))
            ax.set_title(side.title()+' image')
            ax.set_axis_off()
            for i, (x, y) in enumerate(state[side]):
                ax.plot(x, y, 'o', color='#ef633d', markersize=5, markeredgecolor='white')
                ax.annotate(str(i+1), (x, y), xytext=(5, 5), textcoords='offset points', color='white', bbox=dict(facecolor='black', alpha=.6, pad=1))
        count = len(state['right'])
        status.set_text(f"Pair {state['scene']+1}/{len(scenes)}: {scene['title']}\n"
                        f"Click the {next_side.upper()} image for landmark {count+1}. "
                        f"{count} complete matches. Save after 8-12 matches.\n"
                        'Choose distinctive corners spread across the overlap. Use toolbar zoom for precision.')
        fig.canvas.draw_idle()

    def click(event):
        if event.button != 1 or event.inaxes not in axes or fig.canvas.manager.toolbar.mode:
            return
        side = 'left' if event.inaxes is axes[0] else 'right'
        expected = 'left' if len(state['left']) == len(state['right']) else 'right'
        if side != expected or event.xdata is None or event.ydata is None:
            return
        coordinate = [round(float(event.xdata), 4), round(float(event.ydata), 4)]
        state[side].append(coordinate)
        events.append({'scene': scenes[state['scene']]['id'], 'side': side,
                       'coordinate': coordinate, 'timestamp_utc': datetime.now(timezone.utc).isoformat()})
        draw()

    def undo_click(event):
        side = 'right' if len(state['left']) == len(state['right']) else 'left'
        if state[side]:
            state[side].pop()
            events.append({'scene': scenes[state['scene']]['id'], 'action': 'undo', 'side': side,
                           'timestamp_utc': datetime.now(timezone.utc).isoformat()})
            draw()

    def save_pair(event):
        if len(state['left']) != len(state['right']) or len(state['right']) < 8:
            status.set_text('Finish at least eight matching LEFT/RIGHT point pairs before saving.')
            fig.canvas.draw_idle()
            return
        scene = scenes[state['scene']]
        points[scene['id']] = {side: list(state[side]) for side in ['left', 'right']}
        draft = root/'data/manual_points.clicked.draft.json'
        draft.write_text(json.dumps(points, indent=2), encoding='utf-8')
        state['scene'] += 1
        if state['scene'] < len(scenes):
            state['left'], state['right'] = [], []
            draw()
            return
        output = root/'data/manual_points.clicked.json'
        output.write_text(json.dumps(points, indent=2), encoding='utf-8')
        provenance = {'method': 'interactive_matplotlib_mouse_clicks', 'complete': True,
                      'finished_utc': datetime.now(timezone.utc).isoformat(),
                      'point_file_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                      'input_sha256': {path: hashlib.sha256((root/path).read_bytes()).hexdigest()
                                       for scene in scenes for path in scene['images']}, 'events': events}
        (root/'data/manual_clicks.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        current = json.loads(config_path.read_text(encoding='utf-8'))
        current['manual_points'] = 'data/manual_points.clicked.json'
        current['manual_point_origin'] = 'user_clicks'
        current['refine_manual_landmarks'] = False
        config_path.write_text(json.dumps(current, indent=2), encoding='utf-8')
        print('Saved actual clicks for all three pairs. Ready to rerun main.py.', flush=True)
        plt.close(fig)

    fig.canvas.manager.set_window_title('Project 4 - Click your corresponding landmarks')
    fig.canvas.mpl_connect('button_press_event', click)
    undo.on_clicked(undo_click)
    save.on_clicked(save_pair)
    draw()
    plt.show()


def select(left, right, output, count):
    points = {}
    for side, path in [('left', left), ('right', right)]:
        image = Image.open(path)
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(image)
        ax.set_title(f'{side}: select {count} corresponding landmarks in the SAME order; right-click undoes a point')
        fig.tight_layout()
        chosen = plt.ginput(count, timeout=0, show_clicks=True, mouse_add=1, mouse_pop=3, mouse_stop=2)
        plt.close(fig)
        if len(chosen) != count:
            raise ValueError('Cancelled before all points were selected; no output written')
        points[side] = [[round(x, 3), round(y, 3)] for x, y in chosen]
    output.write_text(json.dumps(points, indent=2), encoding='utf-8')
    print('Saved', output, '; insert this left/right object under the scene ID in data/manual_points.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('left', type=Path, nargs='?')
    p.add_argument('right', type=Path, nargs='?')
    p.add_argument('output', type=Path, nargs='?')
    p.add_argument('--project', action='store_true', help='Click and save all three configured panorama pairs')
    p.add_argument('--rectify', action='store_true', help='Click four corners for each configured rectification object')
    p.add_argument('--count', type=int, default=8)
    a = p.parse_args()
    if a.count < 4:
        p.error('At least four points are required; eight or more is recommended')
    if a.rectify:
        select_rectifications(Path(__file__).resolve().parent)
    elif a.project:
        select_project(Path(__file__).resolve().parent)
    elif not all([a.left, a.right, a.output]):
        p.error('Provide left, right, output, or use --project or --rectify')
    else:
        select(a.left, a.right, a.output, a.count)
