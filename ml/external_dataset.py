"""Import public Pascal VOC annotations as drafts, review, and build V2."""
import argparse
import csv
import hashlib
import random
import shutil
import yaml
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from math import isfinite
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets'
SOURCE = DATA / 'external/kaggle/train_zip/train'
REVIEW = DATA / 'external_review'
V2 = DATA / 'v2'
NAMES = ['apple', 'banana', 'pear', 'orange']
SOURCE_URL = 'https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection'
EXTS = {'.jpg', '.jpeg', '.png'}
PEAR_SOURCE = DATA / 'external/pears'
PEAR_URL = 'https://www.kaggle.com/datasets/projectlzp201910094/pear640'


def digest(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
        h = hashlib.sha256(f'{im.size}'.encode())
        h.update(im.tobytes())
        return h.hexdigest()


def images(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)


def voc_boxes(xml, size):
    root = ET.parse(xml).getroot()
    w, h = size
    if (int(root.findtext('size/width')), int(root.findtext('size/height'))) != size:
        raise ValueError('XML and image dimensions differ')
    rows = []
    for obj in root.findall('object'):
        name = obj.findtext('name', '').strip().lower()
        if name not in NAMES:
            raise ValueError(f'unknown class {name!r}')
        box = obj.find('bndbox')
        x1, y1, x2, y2 = (float(box.findtext(k)) for k in ('xmin','ymin','xmax','ymax'))
        if not all(isfinite(x) for x in (x1,y1,x2,y2)):
            raise ValueError('nonfinite box')
        x1, y1 = max(0, x1-1), max(0, y1-1)
        x2, y2 = min(w, x2), min(h, y2)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError('invalid box')
        rows.append(f'{NAMES.index(name)} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
    return rows


def prepare(limit):
    if not SOURCE.is_dir():
        raise SystemExit(f'Source not found: {SOURCE}')
    for folder in ('processed','labels_draft','labels_reviewed'):
        (REVIEW/folder).mkdir(parents=True, exist_ok=True)
    files = images(SOURCE)
    random.Random(42).shuffle(files)
    stats = Counter()
    seen = set()
    for path in files:
        if stats['prepared'] >= limit:
            break
        xml = path.with_suffix('.xml')
        if not xml.exists():
            print('SKIP missing XML:', path.name)
            stats['skipped'] += 1
            continue
        try:
            rel = path.relative_to(SOURCE)
            suffix = hashlib.sha256(str(rel).encode()).hexdigest()[:10]
            name = f'kaggle_{path.stem}_{suffix}'
            key = digest(path)
            if key in seen:
                stats['duplicates'] += 1
                continue
            seen.add(key)
            with Image.open(path) as im:
                rows = voc_boxes(xml, im.size)
                output = REVIEW/'processed'/f'{name}.jpg'
                if not output.exists():
                    im.convert('RGB').save(output, quality=95)
            draft = REVIEW/'labels_draft'/f'{name}.txt'
            if not draft.exists():
                draft.write_text('\n'.join(rows) + ('\n' if rows else ''))
            stats['prepared'] += 1
            for row in rows:
                stats[NAMES[int(row.split()[0])]] += 1
        except (OSError, ValueError, TypeError, AttributeError, ET.ParseError) as err:
            print('SKIP', path.name, err)
            stats['skipped'] += 1
    print('Source images:', len(files))
    print(dict(stats))
    print('Review directory:', REVIEW)
    if not stats['prepared']:
        raise SystemExit('No images imported; inspect source structure.')


def prepare_pears(limit):
    source = PEAR_SOURCE / 'images'
    labels = PEAR_SOURCE / 'labels'
    if not source.is_dir() or not labels.is_dir():
        raise SystemExit(f'Expected images/ and labels/ in {PEAR_SOURCE}. Inspect directory structure.')
    files = images(source)
    groups = defaultdict(list)
    for path in files:
        groups[path.stem.rsplit('_', 1)[0]].append(path)
    rng = random.Random(42)
    keys = sorted(groups)
    rng.shuffle(keys)
    for group in groups.values():
        rng.shuffle(group)
    ordered = []
    for i in range(max(map(len, groups.values()), default=0)):
        ordered.extend(groups[k][i] for k in keys if i < len(groups[k]))
    for folder in ('processed', 'labels_draft', 'labels_reviewed'):
        (REVIEW/folder).mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen = set()
    selected_groups = set()
    for path in ordered:
        if stats['prepared'] >= limit:
            break
        label = labels / f'{path.stem}.txt'
        try:
            key = digest(path)
            if key in seen:
                stats['duplicates'] += 1
                continue
            rows = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                c,x,y,w,h = line.split()
                if int(c) != 0:
                    raise ValueError(f'Unexpected source class {c}; expected 0 (pear)')
                x,y,w,h = map(float,(x,y,w,h))
                if (not all(isfinite(v) for v in (x,y,w,h)) or w <= 0 or h <= 0
                    or x-w/2 < -1e-6 or y-h/2 < -1e-6 or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6):
                    raise ValueError('invalid box')
                rows.append(f'2 {x:.8f} {y:.8f} {w:.8f} {h:.8f}')
            if not rows:
                stats['no_pear'] += 1
                continue
            stem = f'pear640_{path.stem}'
            output = REVIEW/'processed'/f'{stem}.jpg'
            draft = REVIEW/'labels_draft'/f'{stem}.txt'
            if not output.exists():
                with Image.open(path) as im:
                    im.convert('RGB').save(output, quality=95)
            if not draft.exists():
                draft.write_text('\n'.join(rows)+'\n')
            seen.add(key)
            selected_groups.add(path.stem.rsplit('_', 1)[0])
            stats['prepared'] += 1
            stats['pear'] += len(rows)
        except (OSError, ValueError) as err:
            print('SKIP', path.name, err)
            stats['skipped'] += 1
    print('Source images:', len(files), 'Source groups:', len(groups))
    print(dict(stats))
    print('Selected groups:', len(selected_groups))
    print('Review directory:', REVIEW)
    if not stats['prepared']:
        raise SystemExit('No pear images imported. Inspect original labels.')


def review():
    import annotation_editor as editor
    editor.IMAGES = REVIEW/'processed'
    editor.DRAFTS = REVIEW/'labels_draft'
    editor.REVIEWED = REVIEW/'labels_reviewed'
    editor.REVIEWED.mkdir(parents=True, exist_ok=True)
    editor.FILES = sorted(editor.IMAGES.glob('*.jpg'))
    if not editor.FILES:
        raise SystemExit('Run prepare first.')
    import uvicorn
    uvicorn.run(editor.app, host='127.0.0.1', port=8765)


def check_label(path):
    if not path.is_file():
        raise ValueError(f'missing label: {path}')
    counts = Counter()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c = int(c)
        x,y,w,h = map(float,(x,y,w,h))
        if (c not in range(4) or not all(isfinite(v) for v in (x,y,w,h))
            or w <= 0 or h <= 0 or x-w/2 < -1e-6 or y-h/2 < -1e-6
            or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6):
            raise ValueError(f'invalid label: {path}')
        counts[NAMES[c]] += 1
    return counts


def build():
    if V2.exists():
        raise SystemExit(f'{V2} already exists. Rename it before rebuilding; nothing overwritten.')
    train, val = images(DATA/'images/train'), images(DATA/'images/val')
    if len(train) < 150 or len(val) < 50:
        raise SystemExit('Own split missing or incomplete.')
    records, used = [], set()
    counts = Counter()
    for split, files in [('val', val), ('train', train)]:
        for path in files:
            label = DATA/'labels'/split/f'{path.stem}.txt'
            check_label(label)
            key = digest(path)
            if key in used:
                raise SystemExit(f'Exact decoded-image duplicate in own dataset: {path}')
            used.add(key)
            records.append((split,path,label,'own capture','own manual review'))
    for path in images(REVIEW/'processed'):
        label = REVIEW/'labels_reviewed'/f'{path.stem}.txt'
        if not label.is_file():
            continue
        c = check_label(label)
        key = digest(path)
        if key in used:
            print('SKIP duplicate:', path.name)
            continue
        used.add(key)
        if path.name.startswith('pear640_'):
            records.append(('train',path,label,PEAR_URL,'public Pear640 YOLO labels, manually reviewed; source crops'))
        elif path.name.startswith('pears_'):
            records.append(('train',path,label,'https://universe.roboflow.com/smart-harvesting-system/pears-dataset/dataset/1','public YOLO, manually reviewed; Smart Harvesting System'))
        elif path.name.startswith('kaggle_'):
            records.append(('train',path,label,SOURCE_URL,'public XML, manually reviewed'))
        else:
            raise SystemExit(f'Unknown source: {path.name}')
        counts.update(c)
    external = len(records)-len(train)-len(val)
    if not external:
        raise SystemExit('No reviewed external images; run review first.')
    names = [(s,p.stem) for s,p,*_ in records]
    if len(set(names)) != len(names):
        raise SystemExit('Duplicate output stems; aborting.')
    for split,path,label,source,annotation in records:
        dest = V2/'images'/split/path.name
        lab = V2/'labels'/split/label.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path,dest)
        shutil.copy2(label,lab)
    with (V2/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['split','file','source','annotation','sha256'])
        for split,path,label,source,annotation in records:
            writer.writerow([split,path.name,source,annotation,hashlib.sha256(path.read_bytes()).hexdigest()])
    config = ROOT/'configs/dataset_v2.yaml'
    config.parent.mkdir(exist_ok=True)
    config.write_text(f'path: "{V2}"\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES)))
    print('Own train:',len(train),'External train:',external,'Total train:',len(train)+external,'Own val:',len(val))
    print('External objects:',dict(counts))
    print('Config:',config)
    print('Manifest:',V2/'manifest.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','prepare-pears','review','build'])
    p.add_argument('--limit',type=int,default=150)
    a=p.parse_args()
    if a.limit < 1:
        p.error('--limit must be positive')
    if a.action=='prepare': prepare(a.limit)
    elif a.action=='prepare-pears': prepare_pears(a.limit)
    elif a.action=='review': review()
    else: build()
