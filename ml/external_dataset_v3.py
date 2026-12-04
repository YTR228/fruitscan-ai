"""Prepare Open Images pears, preserve Kaggle and own data, and build V3."""
import argparse
import csv
import hashlib
import random
import io
import requests
from concurrent.futures import ThreadPoolExecutor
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
V2 = DATA / 'v3'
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


def review():
    import annotation_editor as editor
    editor.IMAGES = REVIEW/'processed'
    editor.DRAFTS = REVIEW/'labels_draft'
    editor.REVIEWED = REVIEW/'labels_reviewed'
    editor.REVIEWED.mkdir(parents=True, exist_ok=True)
    editor.FILES = sorted(editor.IMAGES.glob('openimages_*.jpg'))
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
    own_counts = Counter()
    for split, files in [('val', val), ('train', train)]:
        for path in files:
            label = DATA/'labels'/split/f'{path.stem}.txt'
            c = check_label(label)
            if split == 'train': own_counts.update(c)
            key = digest(path)
            if key in used:
                raise SystemExit(f'Exact decoded-image duplicate in own dataset: {path}')
            used.add(key)
            records.append((split,path,label,'own capture','own manual review'))
    candidates = images(REVIEW/'processed')
    candidates = sorted(candidates, key=lambda p: (not p.name.startswith('kaggle_'), p.name))
    for path in candidates:
        if not path.name.startswith(('kaggle_', 'openimages_')):
            continue
        label = REVIEW/'labels_reviewed'/f'{path.stem}.txt'
        if not label.is_file():
            continue
        c = check_label(label)
        if path.name.startswith('openimages_'):
            if not c['pear'] or own_counts['pear'] + counts['pear'] + c['pear'] > 220:
                continue
        key = digest(path)
        if key in used:
            print('SKIP duplicate:', path.name)
            continue
        used.add(key)
        if path.name.startswith('openimages_'):
            records.append(('train',path,label,'https://storage.googleapis.com/openimages/web/download_v7.html','Open Images boxes, manually reviewed; see openimages_sources.csv'))
        elif path.name.startswith('kaggle_'):
            records.append(('train',path,label,SOURCE_URL,'public XML, manually reviewed'))
        else:
            raise SystemExit(f'Unknown source: {path.name}')
        counts.update(c)
    external = len(records)-len(train)-len(val)
    if not external:
        raise SystemExit('No reviewed external images; run review first.')
    total_counts = own_counts + counts
    if total_counts['pear'] < 100:
        raise SystemExit(f'Only {total_counts["pear"]} training pears. Review more Open Images photos before building.')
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
    source_csv = REVIEW/'openimages_sources.csv'
    if source_csv.is_file():
        selected = {p.name for split,p,*_ in records if p.name.startswith('openimages_')}
        with source_csv.open(newline='', encoding='utf-8') as inp, (V2/'openimages_sources.csv').open('w', newline='', encoding='utf-8') as out:
            reader = csv.DictReader(inp)
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(r for r in reader if r['file'] in selected)
    print('Training objects:', dict(total_counts))
    config = ROOT/'configs/dataset_v3.yaml'
    config.parent.mkdir(exist_ok=True)
    config.write_text(f'path: "{V2}"\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES)))
    print('Own train:',len(train),'External train:',external,'Total train:',len(train)+external,'Own val:',len(val))
    print('External objects:',dict(counts))
    print('Config:',config)
    print('Manifest:',V2/'manifest.csv')


OI_BASE = 'https://storage.googleapis.com/openimages'
OI_CACHE = DATA / 'external/openimages'
OI_SOURCE = REVIEW / 'openimages_sources.csv'
OI_FIELDS = ['file','image_id','split','source_url','original_url','author','license','title']


def fetch_csv(url, target):
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.part')
    print('Downloading metadata:', target.name, flush=True)
    with requests.get(url, stream=True, timeout=(20, 90)) as r:
        r.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in r.iter_content(1024*1024):
                f.write(chunk)
    tmp.replace(target)
    return target


def oi_candidates(split, classes):
    boxes_file = fetch_csv(f'{OI_BASE}/v5/{split}-annotations-bbox.csv', OI_CACHE/f'{split}-boxes.csv')
    grouped = defaultdict(list)
    invalid = set()
    with boxes_file.open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            cls = classes.get(row['LabelName'])
            if cls is None:
                continue
            image_id = row['ImageID']
            if row.get('IsGroupOf') == '1' or row.get('IsDepiction') == '1':
                invalid.add(image_id)
                continue
            x1,x2,y1,y2 = [float(row[k]) for k in ('XMin','XMax','YMin','YMax')]
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                invalid.add(image_id)
                continue
            grouped[image_id].append((cls, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1))
    selected = {}
    for image_id, rows in grouped.items():
        pears = [r for r in rows if r[0] == 2]
        if image_id not in invalid and 1 <= len(pears) <= 4 and max(r[3]*r[4] for r in pears) >= .025:
            selected[image_id] = rows
    meta_file = fetch_csv(f'{OI_BASE}/2018_04/{split}/{split}-images-with-rotation.csv', OI_CACHE/f'{split}-metadata.csv')
    with meta_file.open(newline='', encoding='utf-8-sig') as f:
        meta = {r['ImageID']:r for r in csv.DictReader(f) if r['ImageID'] in selected}
    result = []
    for image_id, rows in selected.items():
        m = meta.get(image_id, {})
        license_url = m.get('License','')
        # Only accept known attribution or public-domain licenses from the metadata.
        if not ('creativecommons.org/licenses/by/' in license_url or 'creativecommons.org/publicdomain/' in license_url):
            continue
        result.append((split, image_id, rows, m))
    random.Random(42).shuffle(result)
    return result


def prepare_openimages(limit, target):
    for folder in ('processed','labels_draft','labels_reviewed'):
        (REVIEW/folder).mkdir(parents=True, exist_ok=True)
    classes_file = fetch_csv(f'{OI_BASE}/v5/class-descriptions-boxable.csv', OI_CACHE/'classes.csv')
    with classes_file.open(newline='', encoding='utf-8-sig') as f:
        classes = {r[0]:NAMES.index(r[1].strip().lower()) for r in csv.reader(f) if len(r)>1 and r[1].strip().lower() in NAMES}
    if set(classes.values()) != set(range(4)):
        raise SystemExit(f'Expected four Open Images classes, got {classes}')
    source_rows = {}
    if OI_SOURCE.exists():
        with OI_SOURCE.open(newline='', encoding='utf-8') as f:
            source_rows = {r['file']:r for r in csv.DictReader(f)}
    stats = Counter()
    for path in (REVIEW/'processed').glob('openimages_*.jpg'):
        label = REVIEW/'labels_reviewed'/f'{path.stem}.txt'
        if not label.exists(): label = REVIEW/'labels_draft'/f'{path.stem}.txt'
        stats['prepared'] += 1
        stats['pear'] += check_label(label)['pear']
    # Download only candidates, not complete image archives. Keep all four known target classes in each scene.
    def download(item):
        split, image_id, rows, m = item
        name = f'openimages_{image_id}.jpg'
        if (REVIEW/'processed'/name).exists(): return None
        url = f'https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg'
        try:
            r = requests.get(url, timeout=(15, 45)); r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as im:
                im = im.convert('RGB')
                im.thumbnail((1280,1280))
                buf = io.BytesIO(); im.save(buf, format='JPEG', quality=95)
            return name, buf.getvalue(), rows, dict(file=name,image_id=image_id,split=split,source_url=m.get('OriginalLandingURL','') or url,original_url=m.get('OriginalURL',''),author=m.get('Author',''),license=m.get('License',''),title=m.get('Title',''))
        except (requests.RequestException, OSError, ValueError) as err:
            print('SKIP', image_id, err, flush=True)
            return None
    for split in ('validation','test'):
        if stats['prepared'] >= limit or stats['pear'] >= target: break
        candidates = oi_candidates(split, classes)
        print(split, 'eligible scenes:',len(candidates), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i in range(0,len(candidates),8):
                if stats['prepared'] >= limit or stats['pear'] >= target: break
                for result in pool.map(download, candidates[i:i+8]):
                    if result is None: continue
                    if stats['prepared'] >= limit or stats['pear'] >= target: break
                    name, content, rows, meta = result
                    (REVIEW/'processed'/name).write_bytes(content)
                    (REVIEW/'labels_draft'/Path(name).with_suffix('.txt')).write_text(''.join(f'{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n' for c,x,y,w,h in rows))
                    source_rows[name] = meta
                    stats['prepared'] += 1
                    stats['pear'] += sum(r[0]==2 for r in rows)
                    print(dict(stats), flush=True)
                    with OI_SOURCE.open('w',newline='',encoding='utf-8') as f:
                        writer = csv.DictWriter(f,fieldnames=OI_FIELDS); writer.writeheader(); writer.writerows(source_rows.values())
    print('Open Images:',dict(stats), 'Review directory:', REVIEW)
    if not stats['prepared']: raise SystemExit('No images imported; check network and metadata.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Prepare reviewed Open Images pears and build balanced V3')
    p.add_argument('action', choices=['prepare','prepare-openimages','review','build'])
    p.add_argument('--limit',type=int,default=140)
    p.add_argument('--target',type=int,default=195)
    a=p.parse_args()
    if a.limit < 1 or a.target < 1: p.error('positive limits required')
    if a.action=='prepare': prepare(a.limit)
    elif a.action=='prepare-openimages': prepare_openimages(a.limit,a.target)
    elif a.action=='review': review()
    else: build()
