"""Import only safe result files from the downloadable GPU notebook archives."""
import argparse
from pathlib import Path,PurePosixPath
import zipfile
import json
ROOT=Path(__file__).resolve().parent


def import_archive(archive,part,run_name):
    destination=ROOT/'results'/('parta_updated' if part=='a' else 'partb')
    if part=='a':destination=destination/run_name
    if not run_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in run_name):
        raise ValueError('Use a simple run name containing letters, digits, hyphens or underscores')
    with zipfile.ZipFile(archive) as z:
        entries=[]
        if sum(i.file_size for i in z.infolist())>1_000_000_000:raise ValueError('Result archive too large')
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if info.is_dir():continue
            if p.is_absolute() or '..' in p.parts or '\\' in info.filename or ':' in info.filename:
                raise ValueError('Unsafe archive path')
            if p.suffix.lower() not in ('.png','.json','.pt'):continue
            target=(destination/Path(*p.parts)).resolve()
            if not target.is_relative_to(destination.resolve()):raise ValueError('Unsafe result path')
            entries.append((info,target))
        for info,target in entries:
            if target.exists() and target.read_bytes()!=z.read(info):raise FileExistsError(f'Result exists: {target}')
        drawing_updates=[]
        if part=='a' and 'inputs/sources.json' in z.namelist():
            sources=json.loads(z.read('inputs/sources.json'))
            local_path=ROOT/'inputs/sources.json'
            local=json.loads(local_path.read_text(encoding='utf-8'))
            for name in ['drawing-sailboat.png','drawing-flower.png']:
                key='inputs/'+name
                if sources.get(name,{}).get('kind')=='personal freehand drawing' and key in z.namelist():
                    from PIL import Image
                    import io
                    data=z.read(key)
                    with Image.open(io.BytesIO(data)) as im:im.verify()
                    target=ROOT/'inputs'/name
                    if local.get(name,{}).get('kind')=='personal freehand drawing' and target.read_bytes()!=data:
                        raise FileExistsError('A different personal drawing is already present: '+name)
                    drawing_updates.append((target,data))
                    local[name]=sources[name]
        for info,target in entries:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(info))
        for target,data in drawing_updates:target.write_bytes(data)
        if drawing_updates:
            local_path.write_text(json.dumps(local,indent=2),encoding='utf-8')
    print(f'Imported {len(entries)} files into {destination}')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--part',choices=['a','b'],required=True)
    p.add_argument('--run-name',default='gpu-run');a=p.parse_args();import_archive(a.archive,a.part,a.run_name)
