import json
import logging
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import TextIO

import yaml

from .npb_build import PROFILE_SOURCE_DIR
from .npb_params import NPB_COVERAGE_FILE, npb_param_dir


_VERIFIED = re.compile(r'^\s*Verification\s*=\s*SUCCESSFUL\s*$', re.IGNORECASE | re.MULTILINE)
_BUILD_DRIVER = Path(__file__).with_name('npb_build.py').resolve()
_TOOL_TIMEOUT = 300


class NpbCoverageCollector:
    def __init__(self, sapfor: str, compiler_flags: str):
        executable = shutil.which(sapfor)
        if executable is None and Path(sapfor).is_file():
            executable = sapfor
        self.sapfor = str(Path(executable).resolve()) if executable else sapfor
        self.env = {**os.environ, 'NPB_COVERAGE_FLAGS': compiler_flags}
        self.logger = logging.getLogger(__name__)

    def collect(self, source: Path, destination: Path, manifest_path: str) -> tuple[int, int]:
        with open(manifest_path, encoding='utf-8') as manifest_file:
            manifest = yaml.safe_load(manifest_file)
        verified = total = analyzed = complete = 0
        for program in manifest['programs']:
            for params in program['param_sets']:
                total += 1
                case_dir = destination / program['name'] / npb_param_dir(params)
                self.logger.info("Сбор покрытия NPB для %s %s", program['name'], params)
                status = self._collect_case(
                    source, case_dir, program, params, manifest.get('run_timeout', _TOOL_TIMEOUT)
                )
                verified += status['gcov'] == 'ok'
                analyzed += status['sapfor'] == 'ok'
                complete += status['gcov'] == status['sapfor'] == 'ok'
                if status['gcov'] != 'ok' or status['sapfor'] != 'ok':
                    self.logger.warning(
                        "%s %s: gcov=%s, SAPFOR=%s. Журнал: %s",
                        program['name'], params, status['gcov'], status['sapfor'],
                        case_dir / 'coverage_output.log',
                    )
        self.logger.info("Покрытие NPB: gcov %d/%d, SAPFOR %d/%d", verified, total, analyzed, total)
        return complete, total

    def _collect_case(
        self, source: Path, destination: Path, program: dict, params: dict, run_timeout: int
    ) -> dict:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='npb-coverage-') as scratch, \
                tempfile.TemporaryDirectory(prefix='.coverage-', dir=destination.parent) as publish:
            work = Path(scratch)
            output = Path(publish) / 'new'
            output.mkdir()
            status = {'gcov': 'build_failed', 'sapfor': 'skipped'}
            with (output / 'coverage_output.log').open('w', encoding='utf-8') as log:
                try:
                    self._profile_case(source, work, output, program, params, run_timeout, log, status)
                except OSError as error:
                    print(error, file=log)
            (output / NPB_COVERAGE_FILE).write_text(
                json.dumps(status, indent=2) + '\n', encoding='utf-8'
            )
            # Keep the previous case until the new attempt has a complete status and log.
            previous = Path(publish) / 'previous'
            if destination.exists():
                destination.rename(previous)
            try:
                output.rename(destination)
            except BaseException:
                if previous.exists() and not destination.exists():
                    previous.rename(destination)
                raise
        return status

    def _profile_case(
        self, source: Path, work: Path, output: Path, program: dict, params: dict,
        run_timeout: int, log: TextIO, status: dict,
    ) -> None:
        tree = work / 'source'
        shutil.copytree(
            source, tree,
            ignore=shutil.ignore_patterns(
                'bin', 'setparams', 'npbparams.h', '*.o', '*.mod', '*.x', '*.gc*',
                '*.DVMH.*', '*.DVMH_*', 'dvm.err', 'dvm.tmp', PROFILE_SOURCE_DIR,
            ),
        )
        build = program['make']
        target = build['target']
        benchmark = tree / target
        executable = work / 'benchmark'
        variables = {**build.get('variables', {}), **params}
        link_flags = [
            flag for flag in shlex.split(variables.pop('LDFLAGS', '')) if flag != '-shared-dvm'
        ]
        # Replace the DVM compiler and link commands. The Makefiles still
        # generate headers and select precisely the units for this variant.
        driver = shlex.join([sys.executable, str(_BUILD_DRIVER)])
        command = [
            'make', '-f', Path(program['path']).name, target,
            *(f'{key}={value}' for key, value in variables.items()),
            f'LDFLAGS={shlex.join(link_flags)}',
            f'DVM_F={driver} compile {target}',
            f'DVM_FLINK={driver} link {target}',
            f'OUTPUT={executable}',
        ]
        built, _ = self._run(command, tree, log)
        if not built or not executable.is_file():
            return

        status['gcov'] = 'verification_failed'
        ran, stdout = self._run([executable], benchmark, log, timeout=run_timeout)
        if not ran or not _VERIFIED.search(stdout):
            return

        status['gcov'] = 'gcov_failed'
        prepared = benchmark / PROFILE_SOURCE_DIR
        sources = sorted((*prepared.glob('*.f'), *prepared.glob('*.f90')))
        sources = [path for path in sources if path.name != 'npb_coverage_clock.f']
        if not sources:
            return

        reports = []
        for src in sources:
            notes = src.with_suffix('.gcno').name
            if not (benchmark / notes).with_suffix('.gcda').is_file():
                print(f"Отсутствует профиль {src.name}", file=log)
                return
            covered, _ = self._run(['gcov', '-b', notes], benchmark, log)
            report = benchmark / f'{src.name}.gcov'
            if not covered or not report.is_file():
                return
            reports.append(report.rename(prepared / report.name))

        executed_lines, executable_lines = self._count_lines(reports)
        if not executable_lines:
            return
        for report in reports:
            shutil.copy2(report, output)
        status.update(gcov='ok', executed_lines=executed_lines, executable_lines=executable_lines)

        status['sapfor'] = 'failed'
        for header in benchmark.iterdir():
            if header.suffix in {'.h', '.incl'}:
                shutil.copy2(header, prepared)
        parsed, _ = self._run([self.sapfor, '-parse', '-spf', *(src.name for src in sources)], prepared, log)
        if not parsed or not (prepared / 'dvm.proj').is_file():
            return
        analyzed, _ = self._run(
            [self.sapfor, '-passN', 'GET_STATS_FOR_PREDICTOR', '-keepDVM'], prepared, log
        )
        info = prepared / 'info.json'
        if not analyzed or not info.is_file():
            return
        try:
            with info.open(encoding='utf-8') as info_file:
                report = json.load(info_file)
            if not isinstance(report, list) or not isinstance(report[0]['cluster_info'], dict):
                raise ValueError("нет cluster_info")
            program_info = report[1]['program_info']
            if not isinstance(program_info['arrays_info'], list):
                raise ValueError("нет arrays_info")
            if not isinstance(program_info['directives']['parallel'], list):
                raise ValueError("нет списка PARALLEL")
            for name in ('average_parallel_line_executions', 'parallel_execution_fraction'):
                if not math.isfinite(program_info[name]):
                    raise ValueError(f"некорректное значение {name}")
        except (ValueError, KeyError, TypeError, IndexError) as error:
            print(f"Некорректный info.json: {error}", file=log)
            return
        shutil.copy2(info, output)
        status['sapfor'] = 'ok'

    @staticmethod
    def _count_lines(reports: list[Path]) -> tuple[int, int]:
        executed = executable = 0
        for report in reports:
            with report.open(encoding='utf-8', errors='replace') as source:
                for line in source:
                    count, _, _ = line.partition(':')
                    count = count.strip().removesuffix('*')
                    if count.isdecimal():
                        executable += 1
                        executed += int(count) > 0
                    elif count in {'#####', '====='}:
                        executable += 1
        return executed, executable

    def _run(
        self, command: list[str | Path], cwd: Path, log: TextIO, timeout: int = _TOOL_TIMEOUT
    ) -> tuple[bool, str]:
        command = [os.fspath(arg) for arg in command]
        print(f"Команда: {shlex.join(command)}", file=log, flush=True)
        with subprocess.Popen(
            command, cwd=cwd, env=self.env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors='replace', start_new_session=True,
        ) as process:
            try:
                stdout, _ = process.communicate(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, _ = process.communicate()
                if isinstance(error, KeyboardInterrupt):
                    raise
                print(f"Истёк лимит {timeout} с", file=log)
                print(stdout, file=log, end='')
                return False, stdout
        print(stdout, file=log, end='')
        print(f"\nКод завершения: {process.returncode}\n", file=log, flush=True)
        return process.returncode == 0, stdout
