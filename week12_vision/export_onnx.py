#!/usr/bin/env python3
"""Export a chosen mb1-ssd checkpoint, static 1x3x300x300, opset 11.
Run with the Colab training venv, not Jetson Python.
"""
import argparse
import inspect
import json
import re
import sys
from pathlib import Path
from common import CLASSES, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default='/content/pytorch-ssd')
    p.add_argument('--model-dir', required=True)
    p.add_argument('--checkpoint')
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import torch
    import onnx
    from vision.ssd.mobilenetv1_ssd import create_mobilenetv1_ssd
    model_dir = Path(args.model_dir)
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
    else:
        candidates = []
        for path in model_dir.glob('mb1-ssd-Epoch-*-Loss-*.pth'):
            m = re.search(r'-Loss-(.+)\.pth$', path.name)
            if m:
                candidates.append((float(m.group(1)), str(path)))
        if not candidates:
            raise ValueError('No trained checkpoint found in ' + str(model_dir))
        checkpoint = Path(min(candidates)[1])
    labels = (model_dir / 'labels.txt').read_text().splitlines()
    if labels != ['BACKGROUND'] + CLASSES:
        raise ValueError('Expected eight model labels including BACKGROUND.')
    device = torch.device('cpu')
    net = create_mobilenetv1_ssd(len(labels), is_test=True, device=device)
    net.load(str(checkpoint))
    net.to(device).eval()
    sample = torch.randn(1, 3, 300, 300, device=device)
    dest = model_dir / 'ssd-mobilenet.onnx'
    if dest.exists() or (model_dir/'export_info.json').exists():
        raise ValueError('Use a new experiment directory; do not overwrite a previous ONNX/export record.')
    options = {'opset_version': 11, 'input_names': ['input_0'],
               'output_names': ['scores', 'boxes'], 'do_constant_folding': True}
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
        options['dynamo'] = False
    with torch.no_grad():
        torch.onnx.export(net, sample, str(dest), **options)
    graph = onnx.load(str(dest))
    onnx.checker.check_model(graph)
    meta = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'labels': labels, 'labels_sha256': sha256(model_dir/'labels.txt'),
            'selection': 'explicit' if args.checkpoint else 'minimum validation loss',
            'input': 'input_0', 'outputs': ['scores', 'boxes'], 'input_shape': [1, 3, 300, 300],
            'opset': 11, 'torch': torch.__version__, 'onnx': onnx.__version__}
    (model_dir / 'export_info.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print('EXPORTED', dest)


if __name__ == '__main__':
    main()
