"""Build the SAPFOR predictor used for NPB without modifying its checkout."""

import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


_PROJECT = Path(__file__).resolve().parents[1]
_PATCH = _PROJECT / 'patches' / 'sapfor-npb.patch'
_CACHE = _PROJECT / '.cache' / 'npb-sapfor'
_LOG = logging.getLogger(__name__)


def build_npb_sapfor(source: Path) -> Path:
    source = source.resolve(strict=True)
    if not (source / 'CMakeLists.txt').is_file():
        raise ValueError(f'Нет CMakeLists.txt SAPFOR в {source}')

    patch = _PATCH.read_bytes()
    _CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='build-', dir=_CACHE) as scratch:
        work = Path(scratch)
        tree = work / 'source'
        shutil.copytree(
            source, tree,
            ignore=shutil.ignore_patterns('.git', 'bin', '_bin', 'build', '.cache'),
        )
        digest = hashlib.sha256(patch)
        for path in sorted(tree.rglob('*')):
            if path.is_file():
                digest.update(os.fsencode(str(path.relative_to(tree))) + b'\0')
                digest.update(hashlib.sha256(path.read_bytes()).digest())

        executable = _CACHE / f'Sapfor_F-{digest.hexdigest()}'
        if os.access(executable, os.X_OK):
            return executable

        for line in patch.splitlines():
            if line.startswith(b'+++ b/'):
                path = tree / os.fsdecode(line[6:])
                path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))

        build = work / 'build'
        commands = (
            (['patch', '--batch', '--forward', '-p1', '-i', _PATCH], tree),
            (['cmake', '-S', tree, '-B', build], work),
            (['cmake', '--build', build, '--target', 'Sapfor_F',
              '--parallel', str(min(os.cpu_count() or 1, 8))], work),
        )
        _LOG.info('Сборка SAPFOR для NPB из %s', source)
        for command, cwd in commands:
            result = subprocess.run(
                command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors='replace', check=False,
            )
            if result.returncode:
                details = '\n'.join(result.stdout.splitlines()[-25:])
                raise RuntimeError(f'{command[0]} завершился с кодом {result.returncode}\n{details}')
        (build / 'Sapfor_F').replace(executable)
        return executable
