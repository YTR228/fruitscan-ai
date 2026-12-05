"""Freeze FruitScan inference settings and run an unlabelled image set locally.
Run from the repository with python ml/batch_predict.py --help.
Export is a documented intermediate format, not an assumed organizer format.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOCK = ROOT / 'reports/validation/final_model.json'
COMPARISON = ROOT / 'reports/validation/model_comparison/comparison.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def snapshot():
    from app.config import Settings, CLASSES
    import ultralytics
    import torch
    s = Settings.load(ROOT)
    files = ['configs/inference.yaml', 'app/config.py', 'app/services/detector.py',
             'app/services/image_processing.py', 'ml/batch_predict.py']
    return dict(weights=str(s.weights.relative_to(ROOT)), weights_sha256=sha(s.weights),
                confidence=s.confidence, imgsz=s.imgsz, nms_iou=s.nms_iou, max_det=s.max_det,
                classes=list(CLASSES), device='cpu',
                python=platform.python_version(), ultralytics=ultralytics.__version__, torch=str(torch.__version__),
                files_sha256={name: sha(ROOT/name) for name in files})


def freeze():
    if LOCK.exists():
        raise SystemExit(f'Already frozen: {LOCK}. Refusing to overwrite.')
    report = json.loads(COMPARISON.read_text())
    chosen = report['selected']
    current = snapshot()
    for key in ('weights_sha256', 'confidence', 'imgsz', 'nms_iou'):
        if current[key] != chosen[key]:
            raise SystemExit(f'Selected {key} mismatch: {current[key]} != {chosen[key]}')
    if current['max_det'] != report['max_det']:
        raise SystemExit('max_det mismatch')
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    dump(LOCK, dict(inference=current, comparison_sha256=sha(COMPARISON),
                    selected_model=chosen['model'], match_iou=0.5,
                    note='Selection on own validation only; freeze before organizer set opens.'))
    print('Frozen:', LOCK)
    print('Weights SHA256:', current['weights_sha256'])


def verify():
    if not LOCK.is_file():
        raise SystemExit('Run --freeze before processing images.')
    lock = json.loads(LOCK.read_text())
    current = snapshot()
    expected = lock['inference']
    if current != expected:
        keys = sorted(k for k in current if current[k] != expected.get(k))
        raise SystemExit('Frozen configuration mismatch: '+', '.join(keys))
    return lock


def run_batch(source, out, detector, decode, classes, lock, expected_count=None):
    source, out = source.resolve(), out.resolve()
    if not source.is_dir():
        raise SystemExit(f'Not a directory: {source}')
    if out == source or source in out.parents:
        raise SystemExit('Output directory must be outside input directory.')
    paths = sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not paths or (expected_count is not None and len(paths) != expected_count):
        raise SystemExit(f'Found {len(paths)} supported images; expected {expected_count or "at least one"}.')
    if out.exists():
        raise SystemExit(f'Output already exists: {out}. Choose a new directory.')
    rows = []
    start = time.perf_counter()
    for i, p in enumerate(paths, 1):
        raw = p.read_bytes()
        image = decode(raw)
        result = detector.predict(image)
        if result['model_version'] != lock['inference']['weights_sha256']:
            raise RuntimeError('Detector weights hash mismatch')
        counts = Counter(d['class_name'] for d in result['detections'])
        boxes = [dict(class_id=d['class_id']+1, class_name=d['class_name'],
                      confidence=d['confidence'], bbox_xyxy=d['bbox']) for d in result['detections']]
        rows.append(dict(image=p.relative_to(source).as_posix(), image_sha256=hashlib.sha256(raw).hexdigest(),
                         width=image.width, height=image.height,
                         counts={c:counts[c] for c in classes}, total=len(boxes),
                         inference_ms=result['inference_ms'], detections=boxes))
        print(f'[{i}/{len(paths)}] {rows[-1]["image"]}: {len(boxes)}', flush=True)
    elapsed = time.perf_counter()-start
    out.mkdir(parents=True, exist_ok=False)
    dump(out/'predictions.json', dict(format='FruitScan intermediate v1',
         bbox_format='xyxy pixels after EXIF transpose', class_ids='1=apple, 2=banana, 3=pear, 4=orange', images=rows))
    with (out/'counts.csv').open('w', newline='', encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['image',*classes,'total','inference_ms'])
        for r in rows:
            w.writerow([r['image'],*(r['counts'][c] for c in classes),r['total'],r['inference_ms']])
    dump(out/'run.json', dict(frozen=lock, images=len(rows), images_without_predictions=sum(r['total']==0 for r in rows),
         predicted_objects=sum(r['total'] for r in rows), inference_ms_mean=mean(r['inference_ms'] for r in rows),
         processing_seconds=elapsed, platform=platform.platform(), cpu=platform.processor()))
    print('Saved:', out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--source', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--expected-count', type=int)
    args=p.parse_args()
    if args.freeze:
        if args.source or args.out or args.expected_count is not None:
            p.error('--freeze is a separate operation')
        freeze(); return
    if not args.source or not args.out:
        p.error('--source and --out are required for prediction')
    lock=verify()
    from app.config import Settings, CLASSES
    from app.services.detector import Detector
    from app.services.image_processing import decode_image
    run_batch(args.source,args.out,Detector(Settings.load(ROOT)),decode_image,CLASSES,lock,args.expected_count)

if __name__=='__main__':
    main()
