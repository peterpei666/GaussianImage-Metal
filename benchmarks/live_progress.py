"""Mirror worker output to its log and the terminal, including carriage-return progress."""
import subprocess
import sys


def run_logged(command, log_path, *, cwd, stream=None):
    target = stream if stream is not None else getattr(sys.stderr, 'buffer', sys.stderr)
    with log_path.open('wb') as log, subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            while chunk := process.stdout.read1(65536):
                log.write(chunk)
                log.flush()
                try:
                    target.write(chunk)
                except TypeError:
                    target.write(chunk.decode('utf-8',errors='replace'))
                target.flush()
            result = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if result:
        raise subprocess.CalledProcessError(result,command)


from contextlib import contextmanager


@contextmanager
def run_lock(output):
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.suite.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another experiment is running in {output}') from error
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
