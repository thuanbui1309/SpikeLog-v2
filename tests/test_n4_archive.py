"""Superseded artifacts survive archive, retries, conflicts and active workers."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_results
from src.utils.atomic import atomic_json
from src.utils.n4_archive import ARCHIVE, archive_superseded, obsolete_ids
from src.utils.registry import get_status, mark_completed
from src.utils.run_lock import file_lock


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.vid = 'ctrl_n4_bspn_noprune_seed42_bs64'
        self.src = self.root / 'results/spirit' / self.vid
        self.dst = self.root / 'results/_archive' / ARCHIVE / 'spirit' / self.vid
        self.src.mkdir(parents=True)
        (self.src / 'weights.pth').write_bytes(b'preserve me')
        mark_completed(self.root, 'spirit', self.vid, {'f1': .8})

    def archive(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return archive_superseded(self.root)

    def test_preserves_artifacts_registry_and_unrelated_runs_and_is_idempotent(self):
        random = 'ctrl_n4_random_kr070_seed42_bs64'
        mark_completed(self.root, 'spirit', random, {'f1': .7})
        old = json.loads((self.src.parent / 'registry.json').read_text())['experiments'][self.vid]
        self.assertEqual(self.archive(), ['spirit/' + self.vid])
        self.assertFalse(self.src.exists())
        self.assertEqual((self.dst / 'weights.pth').read_bytes(), b'preserve me')
        saved = json.loads((self.dst.parent / 'registry.json').read_text())
        self.assertEqual(saved['experiments'][self.vid], old)
        self.assertIsNone(get_status(self.root, 'spirit', self.vid))
        self.assertEqual(get_status(self.root, 'spirit', random), 'completed')
        self.assertEqual(self.archive(), [])
        self.assertEqual(len(obsolete_ids()), 6)

    def test_live_old_worker_blocks_archive(self):
        with file_lock(self.src / '.run.lock'):
            with self.assertRaisesRegex(RuntimeError, 'Already active'):
                self.archive()
        self.assertTrue(self.src.exists())
        self.assertFalse(self.dst.exists())
        self.assertEqual(get_status(self.root, 'spirit', self.vid), 'completed')

    def test_preflight_conflict_does_not_move_earlier_dataset(self):
        vid = 'ctrl_n4_ln_noprune_seed2026_bs64'
        source = self.root / 'results/hdfs' / vid
        target = self.root / 'results/_archive' / ARCHIVE / 'hdfs' / vid
        source.mkdir(parents=True)
        target.mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, 'Archive conflict'):
            self.archive()
        self.assertTrue(self.src.exists())
        self.assertFalse(self.dst.exists())

    def test_retry_after_move_before_registry_update(self):
        def fail_registry(value, path):
            if Path(path) == self.src.parent / 'registry.json':
                raise OSError('interrupted registry update')
            atomic_json(value, path)
        with patch('src.utils.n4_archive.atomic_json', fail_registry):
            with self.assertRaises(OSError):
                self.archive()
        self.assertFalse(self.src.exists())
        self.assertTrue(self.dst.exists())
        self.archive()
        self.assertIsNone(get_status(self.root, 'spirit', self.vid))
        self.assertEqual((self.dst / 'weights.pth').read_bytes(), b'preserve me')

    def test_report_excludes_old_runs_even_before_archive(self):
        output = io.StringIO()
        with patch('sys.argv', ['report', '--root', str(self.root), '--scope', 'n4', '--dataset', 'spirit']), \
                contextlib.redirect_stdout(output):
            report_results.main()
        self.assertNotIn(self.vid, output.getvalue())
        self.assertIn('excluded 1 superseded', output.getvalue())
        self.assertIn('ctrl_n4_s2_seed42_bs64', output.getvalue())
        self.assertTrue(self.src.exists())

    def test_symlink_and_registry_conflict_are_refused(self):
        self.dst.parent.mkdir(parents=True)
        self.dst.symlink_to(self.src, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, 'symlink'):
            self.archive()
        self.dst.unlink()
        atomic_json({'experiments': {self.vid: {'status': 'failed'}}}, self.dst.parent / 'registry.json')
        with self.assertRaisesRegex(RuntimeError, 'registry conflict'):
            self.archive()
        self.assertTrue(self.src.exists())
