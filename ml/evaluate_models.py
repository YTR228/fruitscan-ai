"""Compare FruitScan models on the OWN validation set only; does not change weights/config."""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
# Also works when inspecting/testing this file outside the repository.
sys.path.insert(0, str(ROOT))
CLASSES = ('apple', 'banana', 'pear', 'orange')
MATCH_IOU = 0.50
CONFIDENCES = (0.20, 0.30, 0.40, 0.50, 0.60)
NMS_VALUES = (0.50, 0.60, 0.70)
SIZES = (416, 640)


def iou(a, b):
    ax, ay, bx, by = a
    cx, cy, dx, dy = b
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx-ax)*(by-ay) + (dx-cx)*(dy-cy) - intersection
    return intersection / union if union > 0 else 0.0


def ground_truth(path, width, height):
    objects = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f'{path}:{number}: expected 5 YOLO fields')
        c = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        if not (0 <= c < len(CLASSES) and 0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f'{path}:{number}: invalid YOLO values')
        objects.append({'class_id': c, 'bbox': [max(0., (x-w/2)*width), max(0., (y-h/2)*height), min(width, (x+w/2)*width), min(height, (y+h/2)*height)]})
    return objects


def score(truths, predictions, confidence):
    if not truths or len(truths) != len(predictions):
        raise ValueError('Nonempty aligned image lists required')
    totals = [[0, 0, 0] for _ in CLASSES]  # TP, FP, FN
    errors = [0 for _ in CLASSES]
    total_error = 0
    for truth, preds in zip(truths, predictions):
        preds = [p for p in preds if p['confidence'] >= confidence]
        total_error += abs(len(preds)-len(truth))
        for c in range(len(CLASSES)):
            gt = [t['bbox'] for t in truth if t['class_id'] == c]
            pp = sorted((p for p in preds if p['class_id'] == c), key=lambda p: -p['confidence'])
            errors[c] += abs(len(pp)-len(gt))
            used = set()
            for p in pp:
                match = max(((iou(p['bbox'], b), j) for j, b in enumerate(gt) if j not in used), default=(0., -1))
                if match[0] >= MATCH_IOU:
                    used.add(match[1])
                    totals[c][0] += 1
                else:
                    totals[c][1] += 1
            totals[c][2] += len(gt)-len(used)
    per_class = {}
    for c, name in enumerate(CLASSES):
        tp, fp, fn = totals[c]
        per_class[name] = dict(tp=tp, fp=fp, fn=fn,
            precision=tp/(tp+fp) if tp+fp else 0.,
            recall=tp/(tp+fn) if tp+fn else 0.,
            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            count_mae=errors[c]/len(truths))
    return dict(macro_f1=mean(v['f1'] for v in per_class.values()),
        count_mae=total_error/len(truths),
        macro_class_count_mae=mean(errors)/len(truths),
        sum_class_count_mae=sum(errors)/len(truths), per_class=per_class)


def rank(row):
    return (row['macro_f1'], -row['sum_class_count_mae'], -row['count_mae'], -row['imgsz'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='reports/validation/model_comparison')
    args = parser.parse_args()
    from app.config import Settings, CLASSES as APP_CLASSES
    from app.services.detector import Detector
    from app.services.image_processing import decode_image
    import yaml
    import ultralytics
    import torch
    if tuple(APP_CLASSES) != CLASSES:
        raise RuntimeError('Application class mapping differs')
    base = Settings.load(ROOT)
    val_dir = ROOT / 'datasets/images/val'
    labels = ROOT / 'datasets/labels/val'
    paths = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if len(paths) < 50:
        raise RuntimeError(f'Expected >=50 own validation images, found {len(paths)}')
    if len({p.stem for p in paths}) != len(paths):
        raise RuntimeError('Duplicate validation image stems')
    images = [decode_image(p.read_bytes()) for p in paths]
    truths = [ground_truth(labels / (p.stem+'.txt'), *im.size) for p, im in zip(paths, images)]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    # Explicit absolute path, no modifications to dataset.yaml or training data.
    val_yaml = out / 'validation_data.yaml'
    val_yaml.write_text(yaml.safe_dump(dict(path=str(ROOT/'datasets'), train='images/train', val='images/val', names=dict(enumerate(CLASSES))), sort_keys=False))
    print(f'Own validation: {len(images)} images, {sum(map(len, truths))} objects, {sum(not x for x in truths)} backgrounds', flush=True)
    all_rows, finalists = [], []
    for version in ('v1', 'v2', 'v3', 'v4'):
        weight = ROOT / 'models' / f'fruitscan_{version}.pt'
        if not weight.is_file():
            raise FileNotFoundError(weight)
        det = Detector(replace(base, weights=weight))
        model_rows = []
        for size in SIZES:
            for nms in NMS_VALUES:
                # One forward pass per image at the lowest grid confidence.
                # Greedy NMS is score-ordered; higher thresholds can then be evaluated by filtering.
                det.settings = replace(base, weights=weight, imgsz=size, nms_iou=nms, confidence=min(CONFIDENCES))
                preds = [det.predict(im)['detections'] for im in images]
                for conf in CONFIDENCES:
                    row = dict(model=version, imgsz=size, nms_iou=nms, confidence=conf, **score(truths, preds, conf))
                    model_rows.append(row)
                    all_rows.append(row)
                print(f'{version} size={size} NMS={nms:.2f} finished', flush=True)
        chosen = max(model_rows, key=rank)
        # Verify the selected point with the real detector at that exact confidence.
        det.settings = replace(base, weights=weight, imgsz=chosen['imgsz'], nms_iou=chosen['nms_iou'], confidence=chosen['confidence'])
        exact = [det.predict(im) for im in images]
        chosen.update(score(truths, [x['detections'] for x in exact], chosen['confidence']))
        chosen['inference_ms_mean'] = mean(x['inference_ms'] for x in exact)
        chosen['weights_sha256'] = hashlib.sha256(weight.read_bytes()).hexdigest()
        # AP uses a low confidence to retain the ranked predictions; fixed-point metrics above use the app.
        # Standard Ultralytics validation can use different batching/letterboxing than single-image predict.
        ap = det.model.val(data=str(val_yaml), imgsz=chosen['imgsz'], device='cpu', workers=0,
            batch=8, conf=0.001, iou=chosen['nms_iou'], agnostic_nms=True, max_det=base.max_det,
            plots=False, verbose=False, project=str(out/'ap'), name=version, exist_ok=True)
        chosen['map50'] = float(ap.box.map50)
        chosen['map50_95'] = float(ap.box.map)
        finalists.append(chosen)
        print(f"BEST {version}: F1={chosen['macro_f1']:.4f} MAE={chosen['count_mae']:.4f} mAP50={chosen['map50']:.4f}", flush=True)
    winner = max(finalists, key=rank)
    fields = ['model','imgsz','nms_iou','confidence','macro_f1','count_mae','macro_class_count_mae','sum_class_count_mae']
    with (out/'grid.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(all_rows)
    report = dict(validation_images=len(images), validation_objects=sum(map(len, truths)), validation_backgrounds=sum(not t for t in truths), match_iou=MATCH_IOU, max_det=base.max_det, ultralytics=ultralytics.__version__, torch=torch.__version__, selection='macro F1, then sum of per-class MAEs, then total-count MAE, then smaller image size', ap_protocol='Ultralytics val, conf=0.001, requested class-agnostic NMS; standard validation batching', finalists=finalists, selected=winner)
    (out/'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print('\n=== FINALISTS (own validation; tuned on this set) ===')
    for r in finalists:
        print(f"{r['model']}: size={r['imgsz']} conf={r['confidence']:.2f} NMS={r['nms_iou']:.2f} Macro F1={r['macro_f1']:.4f} MAE(total)={r['count_mae']:.4f} MAE(sum classes)={r['sum_class_count_mae']:.4f} mAP50={r['map50']:.4f} mAP50-95={r['map50_95']:.4f}")
    print(f"\nSELECTED: {winner['model']}, size={winner['imgsz']}, conf={winner['confidence']}, NMS={winner['nms_iou']}")
    for name, row in winner['per_class'].items():
        print(f"{name}: P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} TP={row['tp']} FP={row['fp']} FN={row['fn']} MAE={row['count_mae']:.4f}")
    print('Saved:', out/'comparison.json')
    print('No application settings or weights modified.')


if __name__ == '__main__':
    main()
