"""Check that active correspondence data matches the interactive click record."""
import hashlib
import json
import numpy as np
from PIL import Image


def top_left_corner_order(corners):
    """Cyclically rotate a clockwise polygon; never change vertex coordinates."""
    start = int(np.argmin(np.asarray(corners, dtype=float).sum(axis=1)))
    return [(start+i) % 4 for i in range(4)]


def rectification_click_status(root, cfg):
    """Verify active corners against the point file, input hashes and event replay."""
    record_path = root/'data/rectification_clicks.json'
    point_path = root/'data/rectification_points.clicked.json'
    if cfg.get('rectification_point_origin') != 'user_clicks' or not record_path.is_file() or not point_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if record.get('method') != 'interactive_matplotlib_mouse_clicks' or not record.get('complete'):
        return False
    if hashlib.sha256(point_path.read_bytes()).hexdigest() != record.get('point_file_sha256'):
        return False
    points = json.loads(point_path.read_text(encoding='utf-8'))
    for item in cfg['rectifications']:
        image_path = root/item['image']
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != record.get('input_sha256', {}).get(item['image']):
            return False
        replay = []
        for event in record.get('events', []):
            if event.get('object') != item['id']:
                continue
            if not event.get('timestamp_utc'):
                return False
            if event.get('action') == 'undo':
                if not replay:
                    return False
                replay.pop()
            else:
                replay.append(event.get('coordinate'))
        if replay != points.get(item['id']):
            return False
        order = record.get('corner_permutations', {}).get(item['id'], list(range(4)))
        if len(replay) != 4 or order != top_left_corner_order(replay):
            return False
        if [replay[i] for i in order] != item['corners']:
            return False
        corners = np.asarray(replay, dtype=float)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            return False
        with Image.open(image_path) as image:
            width, height = image.size
        if np.any(corners < 0) or np.any(corners[:, 0] > width-1) or np.any(corners[:, 1] > height-1):
            return False
        edges = np.roll(corners, -1, axis=0)-corners
        cross = edges[:, 0]*np.roll(edges[:, 1], -1)-edges[:, 1]*np.roll(edges[:, 0], -1)
        if not np.all(cross > 0):
            return False
    return True


def manual_click_status(root, cfg):
    record_path = root/'data/manual_clicks.json'
    if cfg.get('manual_point_origin') != 'user_clicks' or not record_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding='utf-8'))
    path = root/cfg['manual_points']
    if record.get('method') != 'interactive_matplotlib_mouse_clicks' or not record.get('complete'):
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() != record.get('point_file_sha256'):
        return False
    points = json.loads(path.read_text(encoding='utf-8'))
    for scene in cfg['scenes']:
        pair = points.get(scene['id'], {})
        if len(pair.get('left', [])) < 8 or len(pair.get('left', [])) != len(pair.get('right', [])):
            return False
        for image in scene['images']:
            if hashlib.sha256((root/image).read_bytes()).hexdigest() != record.get('input_sha256', {}).get(image):
                return False
        replay = {'left': [], 'right': []}
        for event in record.get('events', []):
            if event.get('scene') != scene['id']:
                continue
            side = event.get('side')
            if side not in replay:
                return False
            if event.get('action') == 'undo':
                if not replay[side]:
                    return False
                replay[side].pop()
            else:
                replay[side].append(event.get('coordinate'))
        if replay != pair:
            return False
    return True
