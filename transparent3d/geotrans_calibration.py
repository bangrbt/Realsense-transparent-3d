"""Validation-only temperature fitting and explicit calibration provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def probability(logits, temperature=1.):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature phải dương và hữu hạn.')
    if not np.isfinite(logits).all():
        raise ValueError('Logits không hữu hạn.')
    return expit(np.asarray(logits, np.float32)/temperature).astype(np.float32)


def calibration_metrics(logits, labels, temperature=1., bins=15):
    p = probability(logits, temperature).ravel()
    y = np.asarray(labels).ravel()
    if len(p) != len(y) or not len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError('Nhãn calibration phải nhị phân, không trống và cùng kích thước logits.')
    ece = 0.
    for lo, hi in zip(np.linspace(0, 1, bins+1)[:-1], np.linspace(0, 1, bins+1)[1:]):
        selected = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if selected.any():
            ece += selected.mean()*abs(p[selected].mean()-y[selected].mean())
    z = np.asarray(logits).ravel()/temperature
    return {'foreground_ece': float(ece), 'brier': float(np.mean((p-y)**2)),
            'nll': float(np.mean(np.logaddexp(0, z)-y*z)), 'pixels': len(p), 'bins': bins}


def fit_temperature(logits, labels, *, model_signature, validation_object_ids, excluded_object_ids):
    validation = set(validation_object_ids)
    excluded = set(excluded_object_ids)
    if not validation or validation & excluded or not model_signature:
        raise ValueError('Calibration cần object validation riêng, không trùng train/test và chữ ký model.')
    before = calibration_metrics(logits, labels)
    result = minimize_scalar(lambda t: calibration_metrics(logits, labels, np.exp(t))['nll'],
                             bounds=(np.log(.05), np.log(20)), method='bounded')
    temperature = float(np.exp(result.x))
    after = calibration_metrics(logits, labels, temperature)
    if not result.success or after['nll'] > before['nll']:
        temperature, after = 1., before
    return {'format': 'transparent3d-geotrans-calibration-v1', 'temperature': temperature,
            'model_signature': model_signature, 'validation_object_ids': sorted(validation),
            'excluded_object_ids': sorted(excluded), 'objective': 'binary_NLL',
            'before': before, 'after': after, 'scope': 'declared_validation_objects_only'}


def load_temperature(path, model_signature):
    if path is None:
        return 1., {'calibrated': False, 'reason': 'no_validation_fit'}
    path = Path(path)
    raw = path.read_bytes()
    record = json.loads(raw)
    if record.get('format') != 'transparent3d-geotrans-calibration-v1' or record.get('model_signature') != model_signature:
        raise ValueError('Calibration không khớp model/revision/options hiện hành.')
    t = float(record['temperature'])
    probability(np.zeros(1), t)
    return t, {'calibrated': True, 'sha256': hashlib.sha256(raw).hexdigest(), 'record': record}
