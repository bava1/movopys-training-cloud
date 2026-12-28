"""Offline regression checks for the active Colab entry points."""
import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.runtime.colab import gpu_profile


NOTEBOOKS = Path(__file__).resolve().parents[1] / 'notebooks'


def sources(path):
    cells = json.loads(path.read_text(encoding='utf-8'))['cells']
    return [''.join(cell['source']) for cell in cells if cell['cell_type'] == 'code']


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.cells = sources(NOTEBOOKS / 'Movopys-Training-Cloud.ipynb')

    def test_device_selection(self):
        for capability, bf16, precision in [((8, 9), True, 'bfloat16'),
                                             ((7, 5), True, 'float16'),
                                             ((8, 0), True, 'bfloat16')]:
            cuda = Mock()
            cuda.device_count.return_value = 1
            cuda.get_device_capability.return_value = capability
            cuda.is_bf16_supported.return_value = bf16
            self.assertEqual(gpu_profile(cuda)['compute_dtype'], precision)

    def test_all_notebooks_mount_before_drive_operations(self):
        for path in NOTEBOOKS.glob('Movopys*.ipynb'):
            cells = sources(path)
            for cell in cells:
                compile(cell, path.name, 'exec')
            calls = [ast.unparse(node.func) for cell in cells
                     for node in sorted(ast.walk(ast.parse(cell)), key=lambda n: getattr(n, 'lineno', 0))
                     if isinstance(node, ast.Call)]
            self.assertIn('drive.mount', calls, path.name)
            for operation in ('experiment.run', 'snapshot_download', 'HfApi', 'drive.mount'):
                if operation in calls:
                    self.assertLessEqual(calls.index('drive.mount'), calls.index(operation))

    def test_missing_manifest_stops_after_mount_before_fetch(self):
        with tempfile.TemporaryDirectory() as root:
            drive = Mock()
            colab = SimpleNamespace(drive=drive)
            modules = {'google': SimpleNamespace(colab=colab), 'google.colab': colab}
            context = dict(Path=Path, os=os, STORAGE_ROOT=root, EXPERIMENT='MOV-001',
                           CONFIG={'model': {'path': 'model'}, 'dataset': {'path': 'data'}})
            for name in ('model', 'data'):
                (Path(root) / name).mkdir()
            guard = next(i for i, cell in enumerate(self.cells) if 'drive.mount(' in cell)
            fetch = next(i for i, cell in enumerate(self.cells) if 'fetch_source()' in cell)
            self.assertLess(guard, fetch)
            with patch.dict(sys.modules, modules), self.assertRaisesRegex(RuntimeError, 'missing'):
                exec(self.cells[guard], context)
            drive.mount.assert_called_once_with('/content/drive')

    def test_training_inputs_stay_offline(self):
        combined = '\n'.join(self.cells)
        tree = ast.parse(combined)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for node in calls:
            name = ast.unparse(node.func)
            self.assertNotIn(name.split('.')[-1], {'load_dataset', 'snapshot_download',
                                                    'hf_hub_download', 'dataset_info'})
            if name.endswith('.from_pretrained'):
                self.assertTrue(any(kw.arg == 'local_files_only' and ast.literal_eval(kw.value)
                                    for kw in node.keywords))
        self.assertIn("os.environ['HF_HUB_OFFLINE'] = '1'", combined)

    def test_preflight_cannot_construct_runner(self):
        mode = next(n for n in ast.parse(self.cells[0]).body if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == 'RUN_MODE')
        self.assertEqual(ast.literal_eval(mode.value), 'preflight')
        cell = ast.parse(self.cells[-1])
        branch = next(n for n in cell.body if isinstance(n, ast.If) and 'RUN_MODE' in ast.unparse(n.test))
        runner = Mock()
        exec(compile(ast.Module(body=[branch], type_ignores=[]), 'launch', 'exec'),
             dict(RUN_MODE='preflight', MovopysExperiment=runner, print=Mock()))
        runner.assert_not_called()
        for earlier in self.cells[:-1]:
            self.assertNotIn('experiment.run(', earlier)
