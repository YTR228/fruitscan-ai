"""Check reviewed photos or the final own train/val YOLO dataset."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

CLASSES = ('apple', 'banana', 'pear', 'orange')
ROOT = Path(__file__).resolve().parents[1] / 'datasets'


def inspect(images, labels, name, seen, errors):
    stats = Counter()
    photos = sorted(p for p in images.glob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    stems = Counter(p.stem for p in photos)
    for stem, count in stems.items():
        if count > 1:
            errors.append(f'{name}: repeated image stem {stem}')
    for p in sorted(labels.glob('*.txt')):
        if p.stem not in stems:
            errors.append(f'{name}: orphan label {p.name}')
    for photo in photos:
        label = labels / (photo.stem + '.txt')
        if not label.is_file():
            errors.append(f'{name}: missing reviewed label {photo.name}')
            continue
        try:
            digest = sha256(photo.read_bytes()).hexdigest()
            if digest in seen:
                errors.append(f'exact duplicate: {photo} = {seen[digest]}')
                continue
            seen[digest] = photo
            rows = [line.split() for line in label.read_text(encoding='utf-8').splitlines() if line.strip()]
            objects = Counter()
            for i, row in enumerate(rows, 1):
                if len(row) != 5:
                    raise ValueError(f'line {i}: expected five fields')
                cls = int(row[0]); x, y, w, h = map(float, row[1:])
                if cls not in range(4) or not all(isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0 or x-w/2 < -1e-6 or y-h/2 < -1e-6 or x+w/2 > 1+1e-6 or y+h/2 > 1+1e-6:
                    raise ValueError(f'line {i}: invalid class or box')
                objects[CLASSES[cls]] += 1
            stats.update(objects)
            stats['photos'] += 1
            stats['positive' if rows else 'negative'] += 1
        except (ValueError, OSError) as exc:
            errors.append(f'{name}: {label.name}: {exc}')
    print(f'\n=== {name} ===')
    print(f'Image files: {len(photos)}')
    for key in ('photos', 'positive', 'negative', *CLASSES):
        print(f'{key}: {stats[key]}')
    return stats


def minimum(stats, name, limits, errors):
    for key, limit in limits.items():
        if stats[key] < limit:
            errors.append(f'{name}: {key} {stats[key]}/{limit} (need {limit-stats[key]} more)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--split', action='store_true', help='Check final train/val folders; own photos only')
    args = parser.parse_args()
    root = args.root
    errors, seen = [], {}
    if args.split:
        train = inspect(root/'images/train', root/'labels/train', 'TRAIN', seen, errors)
        val = inspect(root/'images/val', root/'labels/val', 'VAL', seen, errors)
        minimum(train, 'TRAIN', {'photos':150,'negative':30, **dict.fromkeys(CLASSES,40)}, errors)
        minimum(val, 'VAL', {'photos':50,'negative':10, **dict.fromkeys(CLASSES,15)}, errors)
        total = train + val
        print('\n=== TOTAL ===')
        for key in ('photos','positive','negative',*CLASSES):
            print(f'{key}: {total[key]}')
    else:
        total = inspect(root/'processed', root/'labels_reviewed', 'REVIEWED', seen, errors)
    minimum(total, 'TOTAL', {'photos':200,'positive':160,'negative':40, **dict.fromkeys(CLASSES,60)}, errors)
    print('\n=== CHECK ===')
    if errors:
        for error in errors:
            print('FAIL:', error)
    else:
        print('OK: numeric requirements and label checks passed' + ('' if args.split else ' for the unsplit set'))
    print('Manual check required: photo provenance, near-duplicates and capture-series separation.')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
