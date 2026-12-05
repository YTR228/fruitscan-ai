#!/usr/bin/env python3
"""Build a separate YOLO dataset from own train, optional V3 and reviewed Roboflow train exports."""
import argparse, csv, hashlib, math, random, shutil
from collections import Counter, defaultdict, deque
from pathlib import Path
import yaml

CLASSES = ['apple', 'banana', 'pear', 'orange']
EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
ROOT = Path.cwd()

def imgs(p):
    return sorted(x for x in p.rglob('*') if x.is_file() and x.suffix.lower() in EXTS)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_labels(p, mapping):
    if not p.is_file():
        raise ValueError('missing label')
    result = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError('not YOLO detection format')
        idx = int(fields[0]); x,y,w,h = map(float,fields[1:])
        if idx not in mapping or not all(math.isfinite(v) for v in (x,y,w,h)):
            raise ValueError('invalid class or coordinates')
        if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1 and x-w/2 >= -0.002 and y-h/2 >= -0.002 and x+w/2 <= 1.002 and y+h/2 <= 1.002):
            raise ValueError('invalid box')
        if mapping[idx] is not None:
            result.append((mapping[idx], x,y,w,h))
    return result

def identity(p):
    return p.stem.split('.rf.')[0] if '.rf.' in p.stem else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', nargs='+', type=Path, required=True, help='extracted Roboflow export root(s) containing data.yaml and train/images')
    p.add_argument('--limit', type=int, default=10000)
    p.add_argument('--base', type=Path, default=Path('datasets/v3'))
    p.add_argument('--out', type=Path, default=Path('datasets/v4'))
    a=p.parse_args()
    out=a.out.resolve(); config=ROOT/'configs/dataset_v4.yaml'
    if out.exists() or config.exists():
        p.error('output or config already exists; refusing overwrite')
    if a.limit < 167: p.error('limit too small')
    own=Path('datasets'); val=imgs(own/'images/val'); train=imgs(own/'images/train')
    if len(val)!=59 or len(train)!=167: p.error(f'expected own 167 train / 59 val, got {len(train)} / {len(val)}')
    native=dict(enumerate(range(4)))
    seen={digest(x) for x in val}; seen_rf=set(); rows=[]; counts=Counter(); skips=Counter()
    for split in ['train','val']:
        for kind in ['images','labels']: (out/kind/split).mkdir(parents=True,exist_ok=True)
    def add(im, labels, source, split='train', h=None):
        h=h or digest(im)
        name=f'{source}_{h}{im.suffix.lower()}'
        shutil.copy2(im,out/'images'/split/name)
        (out/'labels'/split/Path(name).with_suffix('.txt')).write_text(''.join(f'{c} {x:.8f} {y:.8f} {w:.8f} {z:.8f}\n' for c,x,y,w,z in labels))
        rows.append([split,source,str(im.resolve()),name,h,len(labels)])
        if split=='train': counts.update(c for c,*_ in labels)
        seen.add(h)
    def own_items(root,split):
        idir=root/'images'/split; ldir=root/'labels'/split
        for im in imgs(idir):
            yield im,read_labels(ldir/im.relative_to(idir).with_suffix('.txt'),native)
    for im,labels in own_items(own,'val'): add(im,labels,'own','val')
    for im,labels in own_items(own,'train'):
        h=digest(im)
        if h in seen: skips['base exact duplicate']+=1; continue
        add(im,labels,'own',h=h)
    if a.base.resolve()!=own.resolve():
        for im,labels in own_items(a.base,'train'):
            if len(rows)-len(val)>=a.limit: break
            h=digest(im)
            if h in seen: skips['base exact duplicate']+=1; continue
            add(im,labels,'v3',h=h)
    candidates=[]; rng=random.Random(42)
    for j,src in enumerate(a.source):
        src=src.resolve(); data=yaml.safe_load((src/'data.yaml').read_text()); names=data['names']
        items=names.items() if isinstance(names,dict) else enumerate(names)
        mapping={}
        for i,n in items:
            n=str(n).strip().lower().replace('_',' ').replace('-',' ')
            n={'green apple':'apple','red apple':'apple'}.get(n,n)
            mapping[int(i)]=CLASSES.index(n) if n in CLASSES else None
        print(src, 'classes:', names, flush=True)
        if set(v for v in mapping.values() if v is not None)!=set(range(4)):
            raise ValueError(f'not all four required classes in {src}')
        idir=src/'train/images'; ldir=src/'train/labels'
        if not idir.is_dir(): raise ValueError(f'missing {idir}')
        for im in imgs(idir):
            try: labels=read_labels(ldir/im.relative_to(idir).with_suffix('.txt'),mapping)
            except (ValueError,OSError): skips['invalid/missing label']+=1; continue
            if not labels: skips['no target boxes']+=1; continue
            candidates.append((im,labels,f'public{j+1}'))
    # Prefer samples containing currently underrepresented classes; this balances
    # image selection approximately, not exact instance counts.
    rng.shuffle(candidates)
    freq=Counter(c for _,labels,_ in candidates for c in {x[0] for x in labels})
    groups=defaultdict(deque)
    for rec in candidates:
        c=min({x[0] for x in rec[1]},key=lambda x:(freq[x],x))
        groups[c].append(rec)
    while groups and len(rows)-len(val)<a.limit:
        c=min(groups,key=lambda x:(counts[x],x)); im,labels,source=groups[c].popleft()
        if not groups[c]: del groups[c]
        h=digest(im); orig=identity(im)
        if h in seen or (orig is not None and (source,orig) in seen_rf):
            skips['exact/filename duplicate']+=1; continue
        add(im,labels,source,h=h)
        if orig is not None: seen_rf.add((source,orig))
    with (out/'manifest.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['split','source_group','original_path','export_name','sha256','boxes']); w.writerows(rows)
    config.parent.mkdir(exist_ok=True)
    config.write_text(yaml.safe_dump({'path':str(out),'train':'images/train','val':'images/val','names':dict(enumerate(CLASSES))},sort_keys=False))
    print('TRAIN:',len(rows)-len(val),'VAL:',len(val))
    print('TRAIN by source:',dict(Counter(r[1] for r in rows if r[0]=='train')))
    print('TRAIN boxes:',{name:counts[i] for i,name in enumerate(CLASSES)})
    print('Skipped:',dict(skips)); print('Config:',config)
    print('Review public samples and near-duplicates before training; manifest records paths, not licenses.')
if __name__=='__main__': main()
