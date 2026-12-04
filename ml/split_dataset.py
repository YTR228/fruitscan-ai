"""Build contact sheets and split reviewed photos by manually chosen whole series."""
import argparse
from collections import Counter
from pathlib import Path
from shutil import copy2
import tempfile

from PIL import Image, ImageDraw, ImageOps
from dataset_check import inspect, minimum, CLASSES

ROOT = Path(__file__).resolve().parents[1] / 'datasets'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--sheet', action='store_true')
    p.add_argument('--val', nargs='+', default=[], metavar='START:END',
                   help='Inclusive filename/stem ranges, or single stems, for whole independent series')
    args = p.parse_args()
    root = args.root
    photos = sorted(f for f in (root/'processed').glob('*') if f.is_file() and f.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not photos:
        p.error('No processed photos found')
    labels = root/'labels_reviewed'
    if args.sheet:
        out = root/'contact_sheets'
        out.mkdir(exist_ok=True)
        for start in range(0, len(photos), 30):
            sheet = Image.new('RGB', (1100, 960), '#eeeeee')
            draw = ImageDraw.Draw(sheet)
            for i, photo in enumerate(photos[start:start+30]):
                x, y = (i%5)*220, (i//5)*160
                with Image.open(photo) as im:
                    im = ImageOps.contain(im.convert('RGB'), (212, 130))
                    sheet.paste(im, (x+(220-im.width)//2, y))
                label = labels/(photo.stem+'.txt')
                rows = [s for s in label.read_text().splitlines() if s.strip()] if label.is_file() else []
                draw.text((x+4, y+132), photo.stem, fill='black')
                if label.is_file():
                    c = Counter(int(s.split()[0]) for s in rows)
                    draw.text((x+4, y+145), 'A:%d B:%d P:%d O:%d' % tuple(c[k] for k in range(4)), fill='black')
                else:
                    draw.text((x+4, y+145), 'NOT REVIEWED', fill='red')
            sheet.save(out/f'sheet_{start//30+1:02}.jpg', quality=92)
        print(f'Contact sheets: {out}')
        if not args.val:
            return 0
    if not args.val:
        p.error('Use --sheet first or provide --val ranges')
    stems = {f.stem:i for i,f in enumerate(photos)}
    if len(stems) != len(photos):
        p.error('Duplicate image stems')
    indices = set()
    for spec in args.val:
        parts = spec.split(':')
        if len(parts) == 1:
            parts *= 2
        if len(parts) != 2 or any(Path(x).stem not in stems for x in parts):
            p.error(f'Unknown range: {spec}')
        a,b = (stems[Path(x).stem] for x in parts)
        if a > b:
            p.error(f'Reversed range: {spec}')
        indices.update(range(a,b+1))
    groups = {'train': [f for i,f in enumerate(photos) if i not in indices],
              'val': [f for i,f in enumerate(photos) if i in indices]}
    errors,seen = [],{}
    # Validate in temporary folders first; do not touch the actual split on failure.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stats = {}
        for name,group in groups.items():
            images, anns = tmp/'images'/name,tmp/'labels'/name
            images.mkdir(parents=True); anns.mkdir(parents=True)
            for f in group:
                (images/f.name).symlink_to(f.resolve())
                ann = labels/(f.stem+'.txt')
                if ann.is_file():
                    (anns/ann.name).symlink_to(ann.resolve())
            stats[name] = inspect(images,anns,name.upper(),seen,errors)
        minimum(stats['train'],'TRAIN',{'photos':150,'negative':30,**dict.fromkeys(CLASSES,40)},errors)
        minimum(stats['val'],'VAL',{'photos':50,'negative':10,**dict.fromkeys(CLASSES,15)},errors)
        minimum(stats['train']+stats['val'],'TOTAL',{'photos':200,'positive':160,'negative':40,**dict.fromkeys(CLASSES,60)},errors)
        if errors:
            for err in errors: print('FAIL:',err)
            print('No files copied. Adjust whole-series selection and try again.')
            return 1
    targets = [root/k/s for k in ('images','labels') for s in ('train','val')]
    if any(t.exists() and any(t.iterdir()) for t in targets):
        p.error('Train/val folders are not empty. Refusing to overwrite an existing split.')
    for t in targets: t.mkdir(parents=True,exist_ok=True)
    for name,group in groups.items():
        for f in group:
            copy2(f,root/'images'/name/f.name)
            ann = labels/(f.stem+'.txt')
            copy2(ann,root/'labels'/name/ann.name)
        (root/f'{name}_files.txt').write_text('\n'.join(f.name for f in group)+'\n')
    print('OK: split copied; originals preserved. Verify series independence manually.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
