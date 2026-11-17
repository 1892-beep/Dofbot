"""Behavioral checks. Full data/Colab-cell execution requires existing Pillow."""
import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import public_workflow as p
import merge_public as merger
HAS_IMAGES = all(importlib.util.find_spec(n) is not None for n in ('cv2', 'numpy'))


class Contracts(unittest.TestCase):
    def test_notebook_and_upload_manifest(self):
        notebook = p.read(ROOT / 'DOFBOT_PublicData_DRAFT.ipynb')
        code = [c for c in notebook['cells'] if c['cell_type'] == 'code']
        self.assertEqual(len(code), 8)
        for index, cell in enumerate(code):
            self.assertIsNone(cell['execution_count'])
            self.assertEqual(cell['outputs'], [])
            ast.parse(''.join(cell['source']), filename='cell_{}'.format(index))
        digest = p.sha(ROOT / 'DOFBOT_PublicData_Colab_Package.zip')
        self.assertIn(digest, ''.join(code[0]['source']))
        with zipfile.ZipFile(str(ROOT / 'DOFBOT_PublicData_Colab_Package.zip')) as z:
            self.assertIsNone(z.testzip())
            for name, expected in json.loads(z.read('manifest.json'))['files'].items():
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), expected)

    def test_source_annotations_not_dropped(self):
        result = p.source_coverage(ROOT / 'DOFBOT_PublicData_Kit')
        self.assertEqual(result['images_checked'], 1145)
        self.assertTrue(result['provider_target_class_counts_preserved'])
        self.assertFalse(result['human_review_completed'])

    def test_real_loader_reads_validation(self):
        package = ROOT.parent / 'add206_uniform_20261117/DOFBOT_Add206_Uniform_Package.zip'
        with zipfile.ZipFile(str(package)) as outer:
            with zipfile.ZipFile(io.BytesIO(outer.read('DOFBOT_Pilot50.zip'))) as inner:
                loader = inner.read('pytorch-ssd/vision/datasets/voc_dataset.py')
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as actual:
            bundle = Path(actual)
            (bundle / 'vision/datasets').mkdir(parents=True)
            (bundle / 'vision/datasets/voc_dataset.py').write_bytes(loader)
            self.assertEqual(p.loader_contract(bundle)['is_test_true_reads'], 'val.txt')
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as tmp:
            tmp = Path(tmp)
            (tmp / 'vision/datasets').mkdir(parents=True)
            (tmp / 'vision/datasets/voc_dataset.py').write_text("if is_test:\n    path='ImageSets/Main/test.txt'\nelse:\n    path='ImageSets/Main/train.txt'\n")
            with self.assertRaisesRegex(ValueError, 'val.txt'):
                p.loader_contract(tmp)

    def test_zip_traversal_symlink_and_case_collision_refused(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as tmp:
            tmp = Path(tmp)
            for index, entries in enumerate([['../escape'], ['A.txt', 'a.txt'], ['C:/escape'], ['link']]):
                archive = tmp / ('bad{}.zip'.format(index))
                with zipfile.ZipFile(str(archive), 'w') as z:
                    for name in entries:
                        info = zipfile.ZipInfo(name)
                        if name == 'link':
                            info.external_attr = 0o120777 << 16
                        z.writestr(info, 'bad')
                with self.assertRaises(ValueError):
                    p.extract(archive, tmp / ('out' + str(index)))
                self.assertFalse((tmp / ('out' + str(index))).exists())

    def test_defect_subtype_is_retained_in_xml(self):
        rec = {'id': 'public_cup', 'width': 100, 'height': 80}
        objects = [{'class_name': 'defect', 'subtype': 'cup_crushed', 'bbox': [1.2, 2.4, 60.5, 70.1]}]
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as tmp:
            path = Path(tmp) / 'label.xml'
            merger.write_xml(path, rec, objects, 'publisher_labels_adapted_not_human_reviewed')
            root = ET.parse(str(path)).getroot()
            self.assertEqual(root.findtext('object/name'), 'defect')
            self.assertEqual(root.findtext('object/subtype'), 'cup_crushed')
            self.assertEqual([int(root.findtext('object/bndbox/' + x)) for x in ('xmin', 'ymin', 'xmax', 'ymax')], [2, 3, 61, 71])

    def test_draft_does_not_bypass_box_or_class_checks(self):
        rec = {'id': 'x', 'width': 100, 'height': 100}
        for name, bbox in [('plasticcup', [0, 0, 50, 50]), ('battery', [0, 0, 101, 50]),
                           ('defect', [0, float('nan'), 50, 50]), ('battery', [True, 0, 50, 50])]:
            with self.assertRaises(ValueError):
                merger.objects_valid([{'class_name': name, 'bbox': bbox}], rec)

    def test_changed_heldout_bytes_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as tmp:
            tmp = Path(tmp)
            base = tmp / 'base'
            (base / 'ImageSets/Main').mkdir(parents=True)
            for name, content in [('train', 'a\n'), ('val', 'v\n'), ('test', '')]:
                (base / 'ImageSets/Main' / (name + '.txt')).write_text(content)
            merged = tmp / 'merged'
            shutil.copytree(str(base), str(merged))
            p.check_preserved(base, merged)
            (merged / 'ImageSets/Main/val.txt').write_text('v\r\n')
            with self.assertRaisesRegex(ValueError, 'Original changed'):
                p.check_preserved(base, merged)


@unittest.skipUnless(HAS_IMAGES, 'Existing OpenCV/numpy unavailable; full pipeline requires Jetson/Colab image runtime')
class ActualPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='actual_cells_', dir=str(ROOT / 'checks'))
        cls.root = Path(cls.temp.name).resolve()
        cls.old_cwd = Path.cwd()
        notebook = p.read(ROOT / 'DOFBOT_PublicData_DRAFT.ipynb')
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        google = types.ModuleType('google')
        colab = types.ModuleType('google.colab')
        files = types.ModuleType('google.colab.files')
        def upload():
            name = 'DOFBOT_PublicData_Colab_Package.zip'
            shutil.copy2(str(ROOT / name), str(Path.cwd() / name))
            return {name: b'UI mocked; real archive copied'}
        files.upload = upload
        colab.files = files
        google.colab = colab
        original_mkdtemp = tempfile.mkdtemp
        def mkdtemp(*args, **kwargs):
            if kwargs.get('dir') == '/content':
                kwargs['dir'] = str(cls.root)
            return original_mkdtemp(*args, **kwargs)
        cls.state = {'__name__': '__main__'}
        try:
            with mock.patch.dict(sys.modules, {'google': google, 'google.colab': colab, 'google.colab.files': files}):
                with mock.patch('tempfile.mkdtemp', side_effect=mkdtemp):
                    exec(compile(code[0], 'actual_upload_cell', 'exec'), cls.state)
                    exec(compile(code[1], 'actual_prepare_cell', 'exec'), cls.state)
            cls.work = cls.state['WORK']
            # Keep a compact, reviewable evidence copy after temp cleanup.
            shutil.copy2(str(cls.work / 'preparation_summary.json'), str(ROOT / 'checks/actual_preparation_summary.json'))
            cls.evidence = ROOT / 'checks/actual_audit'
            if not cls.evidence.exists():
                shutil.copytree(str(cls.work / 'public/audit'), str(cls.evidence))
        finally:
            os.chdir(str(cls.old_cwd))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_actual_counts_preservation_and_uniform(self):
        report = p.read(self.work / 'preparation_summary.json')
        self.assertEqual(report['baseline_train_images'], 244)
        self.assertEqual(report['public_added_images'], 1145)
        self.assertEqual(report['public_added_boxes'], 1613)
        self.assertEqual(report['counts'], {'train': 1389, 'val': 10, 'test': 0, 'background_diagnostic': 2})
        public = self.work / 'public'
        plan = p.read(public / 'sampling/sampling_plan.json')
        self.assertEqual(plan['effective_mode'], 'uniform')
        self.assertFalse(plan['replacement'])
        self.assertEqual(plan['draws_per_epoch'], 1389)
        self.assertEqual(sum(e['is_addition'] for e in plan['entries']), 1351)
        self.assertTrue(all(e['weight'] == 1.0 for e in plan['entries']))
        self.assertFalse(p.read(public / 'data_preparation.json')['human_review_completed'])
        self.assertEqual(p.validation_digest(self.work / 'baseline/dataset'), p.validation_digest(public / 'dataset'))

    def test_pixel_duplicate_removed_without_touching_heldout(self):
        kit = self.work / 'public_source/DOFBOT_PublicData_Kit'
        with tempfile.TemporaryDirectory(dir=str(ROOT / 'checks')) as tmp:
            tmp = Path(tmp)
            base = tmp / 'base'
            for folder in ('JPEGImages', 'Annotations', 'ImageSets/Main'):
                (base / folder).mkdir(parents=True, exist_ok=True)
            rows = p.read(kit / 'inventory.json')['images'][:2]
            for i, r in enumerate(rows):
                # Appended metadata changes file hash without changing decoded RGB pixels.
                (base / 'JPEGImages' / ('own{}.jpg'.format(i))).write_bytes((kit / r['image']).read_bytes() + b'\nmetadata')
                shutil.copy2(str(kit / 'Annotations' / (r['id'] + '.xml')), str(base / 'Annotations' / ('own{}.xml'.format(i))))
            for split, content in [('train', 'own0\n'), ('val', 'own1\n'), ('test', '')]:
                (base / 'ImageSets/Main' / (split + '.txt')).write_text(content)
            before = p.snapshot(base)
            result = merger.build(argparse.Namespace(kit=str(kit), base=str(base), out=str(tmp / 'merged'), review=None, allow_draft=True))
            self.assertEqual(result['added_training_images'], 1143)
            self.assertEqual(p.snapshot(base), before)
            self.assertEqual((base / 'ImageSets/Main/val.txt').read_bytes(), (tmp / 'merged/ImageSets/Main/val.txt').read_bytes())

    def test_repeat_prepare_refuses_overwrite_and_no_review_required(self):
        with self.assertRaisesRegex(ValueError, 'new work path'):
            p.prepare(self.state['PACKAGE'], self.work)
        self.assertFalse((self.work / 'pilot50_review.json').exists())
        self.assertFalse((self.work / 'DOFBOT_Add206_review.json').exists())

    def test_comparison_refuses_absent_gpu_results(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            p.compare(self.work)
        self.assertFalse((self.work / 'public_comparison.json').exists())

    def test_export_before_training_keeps_viewable_audit_and_licenses(self):
        archive = p.export(self.work)
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            self.assertEqual(len(names), len(set(names)))
            self.assertIn('public/audit/ANNOTATION_REVIEW.html', names)
            self.assertTrue(any(n.startswith('public/dataset/JPEGImages/') for n in names))
            self.assertTrue(any(n.endswith('ATTRIBUTION.txt') for n in names))
            self.assertFalse(any(n.endswith('.pth') for n in names))
        with self.assertRaisesRegex(ValueError, 'exists'):
            p.export(self.work)


if __name__ == '__main__':
    unittest.main(verbosity=2)
