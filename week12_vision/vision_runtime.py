"""Shared camera and SSD helpers. Python 3.6; no robot/arm imports."""
import os
import subprocess
from pathlib import Path
from common import CLASSES, sha256


def load_detector(model, labels, confidence):
    from jetson_inference import detectNet
    if not 0.0 < confidence <= 1.0:
        raise ValueError('confidence must be in (0, 1]')
    model, labels = Path(model).resolve(), Path(labels).resolve()
    if labels.read_text().splitlines() != ['BACKGROUND'] + CLASSES:
        raise ValueError('Model labels must be BACKGROUND + the seven kit labels in order.')
    if not model.is_file():
        raise ValueError('Missing ONNX: ' + str(model))
    # Nonempty argv ignores the threshold keyword in this installed binding.
    net = detectNet(model=str(model), labels=str(labels), threshold=confidence,
                    input_blob='input_0', output_cvg='scores', output_bbox='boxes')
    actual = float(net.GetConfidenceThreshold())
    if abs(actual - confidence) > 1e-6:
        raise RuntimeError('Requested threshold {}, actual {}'.format(confidence, actual))
    if net.GetNumClasses() != 8:
        raise RuntimeError('Expected BACKGROUND plus seven classes')
    for i, name in enumerate(CLASSES, 1):
        if net.GetClassDesc(i) != name:
            raise RuntimeError('Class mapping mismatch at ' + str(i))
    return net, {
        'model': str(model), 'model_sha256': sha256(model),
        'labels': str(labels), 'labels_sha256': sha256(labels),
        'confidence_requested': confidence, 'confidence_actual': actual,
        'runtime_classes': ['BACKGROUND'] + CLASSES,
        'engine_files': [{'path': str(p), 'sha256': sha256(p)}
                         for p in sorted(model.parent.glob(model.name + '.*.engine'))],
        'precision_note': 'Installed detectNet selects FASTEST. Verify FP16 engine loading in startup log; binding dtype is not layer precision.',
    }


def require_free_camera(value):
    device = '/dev/video' + str(value) if str(value).isdigit() else str(value)
    if not Path(device).exists():
        raise RuntimeError('No camera device: ' + device)
    proc = subprocess.run(['fuser', device], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, universal_newlines=True)
    pids = [p for p in proc.stdout.split() if p.isdigit() and int(p) != os.getpid()]
    if pids:
        detail = subprocess.run(['ps', '-p', ','.join(pids), '-o', 'pid=,comm='],
                                stdout=subprocess.PIPE, universal_newlines=True)
        raise RuntimeError('Camera busy; no process terminated:\n' + detail.stdout)
    if proc.returncode not in (0, 1):
        raise RuntimeError('Cannot check camera ownership: ' + proc.stderr)
    return device


def require_new_paths(*values):
    for value in values:
        if value and Path(value).exists():
            raise ValueError('Refusing to overwrite output: ' + str(value))


def validate_display(headless):
    if not headless and not os.environ.get('DISPLAY'):
        raise RuntimeError('No DISPLAY. Use --headless, or run in the Jetson desktop terminal.')
