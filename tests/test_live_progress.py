import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from benchmarks.live_progress import run_logged


class LiveProgress(unittest.TestCase):
    def test_terminal_receives_carriage_returns_and_log_retains_output(self):
        with TemporaryDirectory() as directory:
            log=Path(directory)/'worker.log'
            terminal=io.BytesIO()
            command=[sys.executable,'-c',"import sys;sys.stdout.write('start\\n');sys.stdout.flush();sys.stderr.write('\\r1/2\\r2/2\\n');sys.stderr.flush()"]
            run_logged(command,log,cwd=directory,stream=terminal)
            self.assertEqual(log.read_bytes(),terminal.getvalue())
            self.assertIn(b'\r1/2\r2/2',terminal.getvalue())

    def test_worker_failure_preserves_log_and_return_code(self):
        with TemporaryDirectory() as directory:
            log=Path(directory)/'worker.log'
            with self.assertRaises(subprocess.CalledProcessError) as error:
                run_logged([sys.executable,'-c',"print('failed',flush=True);raise SystemExit(7)"],
                           log,cwd=directory,stream=io.BytesIO())
            self.assertEqual(error.exception.returncode,7)
            self.assertIn(b'failed',log.read_bytes())


class RunLock(unittest.TestCase):
    def test_lock_rejects_second_runner_and_releases_on_exit(self):
        from benchmarks.live_progress import run_lock
        with TemporaryDirectory() as directory:
            root=Path(directory)
            with run_lock(root):
                with self.assertRaisesRegex(RuntimeError,'Another experiment'):
                    with run_lock(root):pass
            with run_lock(root):pass
