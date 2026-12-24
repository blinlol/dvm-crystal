"""Compiler commands used by the NPB Makefiles during coverage collection."""

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


PROFILE_SOURCE_DIR = 'coverage_sources'
_INCLUDE = re.compile(rb"""(?im)^[ \t]*include[ \t]+['"]([^'"]+)['"][ \t]*\r?$""")
_MG_SETUP = re.compile(rb'(?m)^([ \t]*(?:t1 = d1 - 1|if\(m[123]\(k\)\.eq\.3\)then);[^\r\n]*)')
_CLOCK = """      double precision function dvtime()
      integer(kind=8) ticks, rate
      call system_clock(ticks, rate)
      dvtime = dble(ticks) / dble(rate)
      end
"""


def _expand_includes(source: Path) -> bytes:
    return _INCLUDE.sub(
        lambda match: _expand_includes(source.parent / os.fsdecode(match[1])),
        source.read_bytes(),
    )


def _prepare_source(source: Path, target: str) -> bytes:
    if target in {'CG', 'MG_2.3'}:
        # CG includes subprograms. MG 2.3 needs separate declaration sites
        # for the pointer arrays shared through dvmvar.h.
        return _expand_includes(source)

    content = source.read_bytes()
    if target == 'EP':
        # The four labeled DO loops terminate at otherwise unused CONTINUEs.
        for label in (b'5', b'100', b'110', b'160'):
            content = re.sub(rb'(?im)^(      do) ' + label + rb'\b', rb'\1', content)
            content = re.sub(rb'(?im)^ ' + label + rb' +continue\b', b'      enddo', content)
    elif target == 'MG':
        if source.name == 'mg.fdv':
            # The processor grid is printed by MG. The serial grid is 1x1x1.
            content = content.replace(b'PROCESSORS_RANK()', b'3')
            content = content.replace(b'PROCESSORS_SIZE(pi)', b'1')
        elif source.name == 'setupDVM.fdv':
            # The Fortran fallback returns the integer displacement of an array.
            content = re.sub(
                rb'(?m)^( +integer allocate)(\r?)$', rb'\1, dims(3), disp\2', content
            )
        # SAPFOR expects a single Fortran statement per line.
        content = _MG_SETUP.sub(
            lambda match: b'\n'.join(
                b'      ' + statement.strip()
                for statement in match[1].split(b';') if statement.strip()
            ),
            content,
        )
    return content


def _compile(target: str, args: list[str], flags: list[str]) -> int:
    # The NPB recipes pass the source as their last argument and supply -f90
    # only for free-form sources.
    source = Path(args[-1])
    free_form = '-f90' in args
    profile_dir = Path(PROFILE_SOURCE_DIR)
    profile_dir.mkdir(exist_ok=True)
    prepared_source = profile_dir / source.with_suffix('.f90' if free_form else '.f').name
    prepared_source.write_bytes(_prepare_source(source, target))

    command = ['gfortran', *flags, '--coverage', '-fallow-argument-mismatch', '-I', '.']
    if free_form:
        command.append('-ffree-line-length-none')
    command.extend(arg for arg in args[:-1] if arg != '-f90')
    command.append(str(prepared_source))
    return subprocess.call(command)


def _link(args: list[str]) -> int:
    clock = Path(PROFILE_SOURCE_DIR) / 'npb_coverage_clock.f'
    clock.write_text(_CLOCK, encoding='ascii')
    return subprocess.call(['gfortran', '--coverage', *args, str(clock)])


if __name__ == '__main__':
    action, target, *arguments = sys.argv[1:]
    if action == 'compile':
        sys.exit(_compile(target, arguments, shlex.split(os.environ['NPB_COVERAGE_FLAGS'])))
    sys.exit(_link(arguments))
