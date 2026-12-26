"""Tests of the automatic workflow. A small script stands in for DFTB+."""
import csv
import os
import shlex
import stat
import sys

import numpy as np
import pytest
from ase import io, units
from ase.build import graphene

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import dftb_auto

BEST = 2.50     # lattice constant with the lowest energy in the stand-in

FAKE_DFTB = '''
import os, shutil, sys
lattice = open('dftb_in.gen').read().splitlines()[-3].split()
a = sum(float(x)**2 for x in lattice)**0.5
strain = float(os.path.basename(os.getcwd()).replace('final_', ''))
mode = os.environ.get('FAKE_MODE', '')
if mode == 'crash' and strain in (0.02, -0.03):
    print('ERROR!\\n-> Something broke')
    sys.exit(0)
first = not os.path.exists('detailed.previous.out')
ending = 'Geometry converged'
if mode == 'steps' and first:
    ending = '!!! Geometry did NOT converge!'
x = a - %r
energy = -10 + 5 * x**2 - 4 * x**3
if mode == 'jump' and strain == 0.02:
    energy -= 0.02
shutil.copy('dftb_in.gen', 'geo_end.gen')
open('detailed.out', 'w').write(f"""
Total energy:                {energy + 1:.10f} H   0.0 eV
Total Mermin free energy:    {energy:.10f} H   0.0 eV
Force related energy:        {energy:.10f} H   0.0 eV
SCC converged
{ending}
""")
''' % BEST

TEMPLATE = '''Geometry = GenFormat {
  <<< "dftb_in.gen"
}
Driver = LBFGS {
  MaxSteps = 100
}
Hamiltonian = DFTB {
  HubbardDerivs {
    C = -0.1492
    S = -0.11
  }
  SlaterKosterFiles = Type2FileNames {
    Prefix = "sk/"
    Separator = "-"
    Suffix = ".skf"
  }
  MaxAngularMomentum = {
  }
}
'''


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('FAKE_MODE', raising=False)
    (tmp_path / 'fake.py').write_text(FAKE_DFTB)
    (tmp_path / 'template.hsd').write_text(TEMPLATE)
    (tmp_path / 'sk').mkdir()
    for symbol, shells in (('C', '2s 2p'), ('S', '3s 3p 3d'), ('H', '1s')):
        (tmp_path / 'sk' / f'{symbol}-{symbol}.skf').write_text(
            f'0.02 500\n<Basis atom="1"> <Shells>{shells}</Shells> </Basis>\n')
    graphene(vacuum=8).write('layer.gen')
    command = shlex.join([sys.executable, str(tmp_path / 'fake.py')])

    def run(*arguments):
        return dftb_auto.main([*arguments, '--template', 'template.hsd', '--command', command, '--jobs', '4'])
    return run


def summary():
    with open('lattice_scan/summary.csv', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def launches(folder='layer'):
    total = 0
    for root, _, files in os.walk(os.path.join('lattice_scan', folder)):
        if 'launches' in files:
            with open(os.path.join(root, 'launches')) as stream:
                total += len(stream.readlines())
    return total


def test_finds_the_lattice_constant(run):
    assert run('layer.gen') == 0
    row, = summary()
    assert float(row['a_angstrom']) == pytest.approx(BEST, abs=1e-4)
    # the energy that belongs to the forces is used
    assert float(row['energy_eV']) == pytest.approx(-10 * units.Hartree, abs=1e-4)
    assert row['notes'] == ''
    final = io.read('lattice_scan/layer/optimized.gen')
    assert final.cell.lengths()[0] == pytest.approx(BEST, abs=1e-4)
    # 11 points and the final run, and nothing is repeated
    assert launches() == 12
    assert run('layer.gen') == 0
    assert launches() == 12


@pytest.mark.parametrize('a', [2.25, 2.80])
def test_scan_is_widened_until_the_minimum_is_inside(run, a):
    graphene(vacuum=8, a=a).write('layer.gen')
    assert run('layer.gen') == 0
    assert float(summary()[0]['a_angstrom']) == pytest.approx(BEST, abs=1e-3)


def test_minimum_out_of_reach_is_not_reported(run):
    graphene(vacuum=8, a=3.5).write('layer.gen')
    assert run('layer.gen') == 1
    row, = summary()
    assert row['status'] == 'failed' and row['a_angstrom'] == ''


def test_failed_runs_are_left_out_and_named(run, monkeypatch):
    monkeypatch.setenv('FAKE_MODE', 'crash')
    assert run('layer.gen') == 0
    row, = summary()
    assert float(row['a_angstrom']) == pytest.approx(BEST, abs=1e-4)
    assert '-0.03, 0.02' in row['notes'] and 'Something broke' in row['notes']
    # a later call runs only those again
    monkeypatch.delenv('FAKE_MODE')
    before = launches()
    assert run('layer.gen') == 0
    assert launches() == before + 2
    assert summary()[0]['notes'] == ''


def test_relaxation_is_continued(run, monkeypatch):
    monkeypatch.setenv('FAKE_MODE', 'steps')
    assert run('layer.gen') == 0
    assert launches() == 24
    assert os.path.exists('lattice_scan/layer/0.0/dftb_in.start.gen')
    assert run('layer.gen') == 0    # the start geometry is still recognized
    assert launches() == 24


def test_point_off_the_curve_is_reported(run, monkeypatch):
    monkeypatch.setenv('FAKE_MODE', 'jump')
    run('layer.gen')
    assert 'Strain 0.02 fits worst' in summary()[0]['notes']


def test_other_settings_are_not_mixed(run, tmp_path):
    assert run('layer.gen') == 0
    (tmp_path / 'template.hsd').write_text(TEMPLATE.replace('100', '200'))
    assert run('layer.gen') == 1
    assert 'other settings' in summary()[0]['notes']


def test_submitted_jobs(run, tmp_path, monkeypatch):
    # the stand-in queue only takes notes, the jobs are run below
    sbatch = tmp_path / 'queue'
    sbatch.write_text('#!/bin/sh\npwd >> "$QUEUE"\n')
    sbatch.chmod(sbatch.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('QUEUE', str(tmp_path / 'jobs'))
    (tmp_path / 'job.sh').write_text('dftb+\n')
    submit = ('layer.gen', '--submit', 'job.sh', '--submit-with', str(sbatch))

    def work():
        jobs = (tmp_path / 'jobs').read_text().split()
        (tmp_path / 'jobs').write_text('')
        for folder in jobs:
            os.system(f'cd {shlex.quote(folder)} && {shlex.quote(sys.executable)} {shlex.quote(str(tmp_path / "fake.py"))}')
        return len(jobs)

    assert run(*submit) == 3
    assert run(*submit) == 3        # waiting jobs are not submitted twice
    assert work() == 11
    assert run(*submit) == 3
    assert work() == 1
    assert run(*submit) == 0
    assert float(summary()[0]['a_angstrom']) == pytest.approx(BEST, abs=1e-4)
    # a job that was lost
    os.remove('lattice_scan/layer/0.0/detailed.out')
    assert run(*submit) == 3 and work() == 0
    assert run(*submit, '--retry') == 3 and work() == 1
    assert run(*submit) == 0


def make(atoms, moved=None, given=None):
    text, _, notes = dftb_auto.make_hsd('template.hsd', atoms, moved, given or {})
    return text, notes


def test_input_is_completed_from_the_skf_files(run, tmp_path):
    layer = graphene(vacuum=8)
    text, notes = make(layer)
    assert 'C = "p"' in text and 'S = ' not in text     # DFTB+ stops at elements that are not there
    assert f'Prefix = "{tmp_path}/sk/"' in text         # runs are in other folders
    assert 'MovedAtoms' not in text and not notes
    layer.symbols[0] = 'S'
    text, notes = make(layer)
    assert 'S = "d"' in text and 'S = -0.11' in text and not notes
    # a value from the user is kept, with a note when the files disagree
    text, notes = make(layer, given={'S': 'p'})
    assert 'S = "p"' in text and 'S-S.skf' in notes[0]
    template = tmp_path / 'template.hsd'
    template.write_text(TEMPLATE.replace('MaxAngularMomentum = {', 'MaxAngularMomentum = {\n    S = "p"'))
    text, notes = make(layer)
    assert 'S = "p"' in text and 'S-S.skf' in notes[0]


def test_unknown_shells_are_not_guessed(run, tmp_path):
    (tmp_path / 'sk' / 'C-C.skf').write_text('0.02 500\n')
    with pytest.raises(dftb_auto.ProblemError, match='--momentum C=p'):
        make(graphene(vacuum=8))


def test_first_layer(run):
    layer = graphene(size=(2, 2, 1), vacuum=8)
    top = layer.copy()
    top.positions[:, 2] += 3.35
    both = layer + top
    assert 'MovedAtoms = 1:8\n' in make(both, 'first-layer')[0]
    mixed = both[[0, 8, 1, 9, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15]]
    assert 'MovedAtoms = 1:1 3:3 5:10\n' in make(mixed, 'first-layer')[0]
    with pytest.raises(dftb_auto.ProblemError, match='second layer'):
        make(layer, 'first-layer')


def test_fit_only(run, capsys):
    assert run('layer.gen') == 0
    capsys.readouterr()
    assert dftb_auto.main(['--fit-only', 'lattice_scan/layer']) == 0
    assert 'a = 2.5000' in capsys.readouterr().out


def test_fit_of_a_known_curve():
    x = np.linspace(-0.05, 0.05, 11)
    best, energy, shift, _, _ = dftb_auto.fit_minimum(x, -3 + 40 * (x - 0.0123)**2 - 90 * (x - 0.0123)**3)
    assert best == pytest.approx(0.0123, abs=1e-9)
    assert energy == pytest.approx(-3)
    assert shift < 1e-9
