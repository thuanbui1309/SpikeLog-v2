"""72-job matrix, source provenance, safe queue and read-only result scopes."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_results as report, run_depth4_controls as launcher, run_variant as runner
from scripts.monitor_runs import snapshot
from src.data.logadempirical import digest
from src.utils.control_campaign import campaign_id, campaign_plan, preflight_sources
from src.utils.depth4_controls import control_id, configure_depth_control
from src.utils.normalization_controls import (configure_normalization, normalization_id,
                                               normalization_plan, source_checkpoint)
from src.utils.registry import mark_completed
from src.utils.run_lock import file_lock
from tests.test_depth4_controls import ROOT, source_config


def sources(root, smoke=False):
    (root / 'configs').symlink_to(ROOT / 'configs', target_is_directory=True)
    for ds in ('spirit', 'bgl', 'thunderbird', 'hdfs'):
        for seed in (42, 1234, 2026):
            cfg = configure_depth_control(source_config(ds, 's1_spikelog_sdsa'), seed,
                                          'layernorm', smoke=smoke, depth=4)
            data = root / cfg['data']['output_dir'] / ds
            data.mkdir(parents=True, exist_ok=True)
            hashes = {}
            for name in ('train_normal.pkl', 'train_anomaly.pkl', 'test.pkl', 'event_vectors.npy'):
                p = data / name
                p.write_bytes(b'fixture data')
                hashes[name] = {'sha256': digest(p)}
            vid = cfg['variant']['id']
            folder = root / 'results' / ds / vid
            folder.mkdir(parents=True)
            (folder / 'manifest.json').write_text(json.dumps(dict(config=cfg, data_files=hashes)))
            (folder / 'best_model.pth').write_bytes(b'fixture checkpoint')
            mark_completed(str(root), ds, vid, {})


class AdditionalControlsTests(unittest.TestCase):
    def test_exact_matrix_and_original_recipes(self):
        jobs = campaign_plan(depth=6, campaign='additional72')
        self.assertEqual(len(jobs), 72)
        self.assertEqual(len({(ds, campaign_id(ds, seed, strategy, depth=depth))
                              for ds, _, seed, strategy, depth in jobs}), 72)
        self.assertEqual([j[0] for j in jobs],
                         [ds for ds in ('spirit', 'bgl', 'thunderbird', 'hdfs') for _ in range(18)])
        for ds, source, seed, strategy in normalization_plan():
            base = source_config(ds, source)
            before = copy.deepcopy(base)
            cfg = configure_normalization(base, seed, strategy, ROOT, resolve_source=False)
            self.assertEqual(base, before)
            self.assertEqual(cfg['model'], dict(base['model'], layers=4))
            self.assertEqual(cfg['training'], dict(base['training'], seed=seed, batch_size=64))
            for key in ('data', 'detection', 'dataset'):
                self.assertEqual(cfg[key], base[key])
            key, field = ('distillation', 'teacher_variant') if strategy == 'distill' else ('conversion', 'source_variant')
            self.assertEqual(cfg[key], dict(base[key], **{field: control_id(ds, seed, 'layernorm')}))
            self.assertEqual(cfg['variant']['id'], normalization_id(seed, strategy))
            smoke = configure_normalization(base, seed, strategy, ROOT, smoke=True, resolve_source=False)
            self.assertTrue(smoke[key][field].startswith('smoke_ctrl_n4_s1_'))
            self.assertEqual(smoke['training']['max_batches'], 2)
        with self.assertRaises(ValueError):
            configure_normalization(source_config('spirit', 's2_spikelog_bspn'), 42, 'distill', ROOT)

    def test_source_hash_model_seed_data_completion_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            dep = source_checkpoint(root, 'spirit', 42)
            folder = root / 'results/spirit' / dep['variant_id']
            self.assertEqual(dep['sha256'], digest(folder / 'best_model.pth'))
            manifest_path = folder / 'manifest.json'
            original = manifest_path.read_text()
            for key, field, value in [('model', 'layers', 2), ('training', 'seed', 2026), ('model', 'norm', 'bspn')]:
                manifest = json.loads(original)
                manifest['config'][key][field] = value
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    source_checkpoint(root, 'spirit', 42)
            manifest_path.write_text(original)
            with file_lock(folder / '.run.lock'):
                with self.assertRaisesRegex(ValueError, 'completed and unlocked'):
                    source_checkpoint(root, 'spirit', 42)
            data = root / dep['config']['data']['output_dir'] / 'spirit/test.pkl'
            data.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'data hash mismatch'):
                source_checkpoint(root, 'spirit', 42)

    def test_queue_72_skip_barrier_and_overlap_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            first = campaign_id('spirit', 42, 'none', depth=6)
            mark_completed(tmp, 'spirit', first, {})
            batches = []
            def queue(jobs, workers):
                batches.append((jobs, workers))
                for name, command, _ in jobs:
                    self.assertEqual(command[command.index('--campaign') + 1], 'additional72')
                    self.assertEqual(command[command.index('--depth') + 1], '6')
                    ds, vid = name.split('/')
                    if vid != 'prepare':
                        mark_completed(tmp, ds, vid, {})
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'run_jobs', queue), \
                    patch.object(launcher, 'archive_superseded', side_effect=AssertionError('no archive')), \
                    patch.object(sys, 'argv', ['run', '--campaign', 'additional72', '--workers', '2']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
                launcher.main()
                with file_lock(root / 'results/.normalization-n4.lock'):
                    with self.assertRaises((BlockingIOError, RuntimeError)):
                        launcher.main()
            self.assertEqual(len(batches), 8)
            self.assertEqual([len(jobs) for jobs, _ in batches[1::2]], [17, 18, 18, 18])
            self.assertTrue(all(w == 2 for _, w in batches[1::2]))
            self.assertEqual([jobs[0][0].split('/')[0] for jobs, _ in batches[1::2]],
                             ['spirit', 'bgl', 'thunderbird', 'hdfs'])

    def test_missing_source_blocks_before_any_dispatch_and_skip_has_no_dependency(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launcher, 'ROOT', Path(tmp)), \
                patch.object(launcher, 'run_jobs', side_effect=AssertionError('must not dispatch')), \
                patch.object(sys, 'argv', ['run', '--campaign', 'additional72']), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'Source S1'):
                launcher.main()
            for ds, _, seed, strategy in normalization_plan():
                mark_completed(tmp, ds, normalization_id(seed, strategy), {})
            self.assertEqual(preflight_sources(tmp, campaign_plan(campaign="normalization")), set())
            with patch.object(runner, 'PROJECT_ROOT', Path(tmp)), \
                    patch.object(runner, 'ensure_data', side_effect=AssertionError('skip before data')):
                runner.run_variant('abl_kd_bspn', 'spirit', ROOT / 'configs/datasets/spirit.yaml',
                                   normalization_control=(42, 'distill'))

    def test_report_monitor_count_reused_s2_separately_and_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = dict(precision=.8, recall=.7, specificity=.9, f1=.75)
            for seed in (42, 1234, 2026):
                mark_completed(tmp, 'spirit', control_id('spirit', seed, 'none'), metrics)
                mark_completed(tmp, 'spirit', normalization_id(seed, 'distill'), metrics)
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            out = io.StringIO()
            with patch.object(sys, 'argv', ['report', '--scope', 'additional72', '--dataset', 'spirit', '--root', tmp]), \
                    contextlib.redirect_stdout(out):
                report.main()
            text = out.getvalue()
            self.assertIn('TABLE 5 N4 spirit', text)
            self.assertIn('N6 SUMMARY', text)
            self.assertIn('Direct BSPN (existing S2 N4) | 75.0000 / 75.0000 / 75.0000', text)
            self.assertIn('TOTAL completed=3/72', snapshot(root, depth=6, campaign='additional72'))
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_prepare_does_not_require_completed_first_jobs_source(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / 'configs').symlink_to(ROOT / 'configs', target_is_directory=True)
            with patch.object(launcher, 'ROOT', root), \
                    patch('src.data.prepare.ensure_data') as data, \
                    patch.object(runner, 'ensure_embeddings') as embeddings, \
                    patch('src.utils.normalization_controls.source_checkpoint',
                          side_effect=AssertionError('prepare must not resolve unused source')):
                launcher.execute(normalization_plan('spirit')[0], False, prepare=True)
            data.assert_called_once()
            embeddings.assert_called_once()

    def test_live_calibration_and_distillation_epoch(self):
        from src.utils.live_progress import read_progress
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'run.log'
            log.write_text('Calibrating: 50%|bar| 50/100 [00:20<00:20, 2.5it/s]\n')
            self.assertEqual(read_progress(log)['phase'], 'calibration')
            log.write_text('Epoch 3/80 | loss=0.2000 (task=0.1000 distill=0.3000) | best=0.1500 | lr=1.0e-04\n')
            result = read_progress(log)
            self.assertEqual(result['phase'], 'training')
            self.assertIn('last finished epoch=3/80 loss=0.2000', result['summary'])

    def test_cli_dry_run_72_and_scope_rejection(self):
        script = str(ROOT / 'scripts/run_depth4_controls.py')
        result = subprocess.run([sys.executable, script, '--campaign', 'additional72', '--dry-run'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 72)
        self.assertIn('epochs=0', result.stdout)
        for args in (['--campaign', 'additional72', '--depth', '4'], ['--campaign', 'additional108', '--depth', '4'],
                     ['--campaign', 'additional72', '--force']):
            result = subprocess.run([sys.executable, script, *args], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
