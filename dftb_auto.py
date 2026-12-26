"""Take structures to their best in-plane lattice constant with DFTB+, in one command.

    python dftb_auto.py structure.cif --template template.hsd

For every structure this makes the strained cells, runs or submits DFTB+, checks that
each run converged, fits the energies and relaxes the atoms once more in the best cell.
Run the same command again to continue after an interruption or when submitted jobs are
done. Finished runs are never repeated. See README.md for the options.
"""

import argparse
import csv
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ase import io, units
from ase.data import chemical_symbols
from ase.neighborlist import build_neighbor_list, natural_cutoffs

from dftb_batch import lattice_opt

SHELLS = 'spdf'
MIN_POINTS = 5


class ProblemError(Exception):
    """Something the user has to change. The message says what."""


# ---------------------------------------------------------------- hsd template

def block_entries(lines, name):
    """Return (key, first line, last line) of every entry directly inside a block."""
    head = re.compile(r'\s*' + name + r'\s*=?\s*(\w+\s*)?\{\s*(#.*)?$', re.I)
    start = next((i for i, line in enumerate(lines) if head.match(line)), None)
    if start is None:
        return []
    entries, depth, first = [], 1, None
    for i, line in enumerate(lines[start + 1:], start + 1):
        code = line.split('#')[0]
        if depth == 1 and code.strip() and code.strip() != '}':
            first = i
        depth += code.count('{') - code.count('}')
        if depth <= 0:
            break
        if depth == 1 and first is not None:
            entries.append((re.split(r'[=\s{]', lines[first].strip())[0], first, i))
            first = None
    return entries


def setting(lines, name, default=None):
    """Value of the first 'name = value' line, without quotes."""
    for line in lines:
        match = re.match(r'\s*' + re.escape(name) + r'\s*=\s*("[^"]*"|\'[^\']*\'|[^#\s]+)', line, re.I)
        if match:
            return match.group(1).strip('"\'')
    return default


def is_yes(lines, name, default):
    return setting(lines, name, default).lower() in ('yes', 'true', '1')


def skf_file(lines, symbol):
    """Path of the Slater-Koster file for symbol-symbol that the template points to."""
    explicit = setting(lines, f'{symbol}-{symbol}')
    if explicit is not None:
        return explicit
    prefix = setting(lines, 'Prefix')
    if prefix is None:
        raise ProblemError('the template does not say where the Slater-Koster files are')
    if is_yes(lines, 'LowerCaseTypeName', 'No'):
        symbol = symbol.lower()
    return prefix + symbol + setting(lines, 'Separator', '') + symbol + setting(lines, 'Suffix', '')


def momentum_from_skf(path):
    """Highest shell that the Slater-Koster file was made for, or None if it does not say.

    The integral table is not used for this: sets such as mio-1-1 also tabulate shells
    that are not part of the basis.
    """
    with open(path, encoding='utf-8', errors='replace') as skf:
        shells = re.findall(r'<Shells>(.*?)</Shells>', skf.read(), re.S)
    found = re.findall(r'\d([spdf])', shells[0]) if shells else []
    return max(found, key=SHELLS.index) if found else None


def set_momenta(lo, lines, symbols, given):
    """Fill MaxAngularMomentum. Order: command line, template, Slater-Koster files."""
    in_template = {key: lines[first] for key, first, last in block_entries(lines, 'MaxAngularMomentum')
                   if first == last}
    new, notes = [], []
    for symbol in symbols:
        path = skf_file(lines, symbol)
        if not os.path.isfile(path):
            raise ProblemError(f'the Slater-Koster file {path} does not exist')
        in_file = momentum_from_skf(path)
        chosen = given.get(symbol)
        if chosen is None and symbol in in_template:
            match = re.search(r'=\s*["\']?([spdf])\b', in_template[symbol])
            if match is None:
                continue    # e.g. SelectedShells, kept as written
            chosen = match.group(1)
        if chosen is None:
            chosen = in_file
        if chosen is None:
            raise ProblemError(f'{path} does not name its shells, add for example --momentum {symbol}=p')
        if in_file is not None and chosen != in_file:
            notes.append(f'{symbol} = "{chosen}" is used, but {os.path.basename(path)} was made for "{in_file}"')
        new.append(f'{symbol} = "{chosen}"')
    return lo._fill_block(lines, r'MaxAngularMomentum\s*=?', new, 'MaxAngularMomentum'), notes


def drop_other_elements(lines, block, symbols):
    """DFTB+ stops at entries for elements that the structure does not have."""
    drop = set()
    for key, first, last in block_entries(lines, block):
        if key in chemical_symbols and key not in symbols:
            drop.update(range(first, last + 1))
    return [line for i, line in enumerate(lines) if i not in drop]


def first_layer(atoms):
    """MovedAtoms selection for the atoms that are bonded, directly or not, to atom 1."""
    neighbors = build_neighbor_list(atoms, natural_cutoffs(atoms, mult=1.1), self_interaction=False, bothways=True)
    found, todo = {0}, [0]
    while todo:
        new = set(neighbors.get_neighbors(todo.pop())[0].tolist()) - found
        found |= new
        todo += new
    if len(found) == len(atoms):
        raise ProblemError('--moved first-layer: all atoms are bonded together, so there is no second layer')
    numbers = sorted(i + 1 for i in found)
    ranges = []
    for i in numbers:
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return ' '.join(f'{a}:{b}' for a, b in ranges)


def make_hsd(template, atoms, moved, given):
    """Return the text of dftb_in.hsd for one structure, and notes for the report."""
    lo = lattice_opt()
    try:
        lines = lo._read_template(template)
        symbols = list(dict.fromkeys(atoms.get_chemical_symbols()))
        if is_yes(lines, 'LatticeOpt', 'No'):
            raise ProblemError('the template must not optimize the lattice itself (LatticeOpt)')
        if not is_yes(lines, 'WriteDetailedOut', 'Yes'):
            raise ProblemError('the template must not turn off WriteDetailedOut, the energies are read from it')
        # a relative path would be looked up from the folder of each run
        prefix = setting(lines, 'Prefix')
        if prefix is not None and not os.path.isabs(prefix):
            absolute = os.path.join(os.path.dirname(os.path.abspath(template)), os.path.expanduser(prefix))
            lines = [line.replace(prefix, absolute) if re.match(r'\s*Prefix\s*=', line, re.I) else line
                     for line in lines]
        notes = []
        if not any(re.match(r'\s*Hamiltonian\s*=\s*xTB\b', line, re.I) for line in lines):
            for block in ('MaxAngularMomentum', 'HubbardDerivs'):
                lines = drop_other_elements(lines, block, symbols)
            lines, notes = set_momenta(lo, lines, symbols, given)
        if moved == 'all':
            moved = '1:-1'
        elif moved == 'first-layer':
            moved = first_layer(atoms)
        elif moved is not None:
            if not 1 <= int(moved) <= len(atoms):
                raise ProblemError(f'--moved {moved} does not fit a structure with {len(atoms)} atoms')
            moved = f'1:{moved}'
        # _fill_block also reports a missing Driver block
        lines = lo._fill_block(lines, r'Driver\s*=\s*\w+', [f'MovedAtoms = {moved}'] if moved else [], 'Driver')
    except (ValueError, OSError) as error:
        raise ProblemError(str(error)) from error
    return 'Geometry = GenFormat {\n' + '\n'.join(lines) + '\n', setting(lines, 'OutputPrefix', 'geo_end'), notes


# ---------------------------------------------------------------- energies

def fit_minimum(strain, energy):
    """Fit a smooth curve and return the strain and energy of its minimum.

    The third value is how far the minimum moves at most when one point is left out, the
    fourth is the index of the point that fits worst, and the last one is the curve.
    """
    strain, energy = np.asarray(strain, float), np.asarray(energy, float)
    if len(strain) < MIN_POINTS:
        raise ProblemError(f'only {len(strain)} converged energies, at least {MIN_POINTS} are needed for the fit')
    scale = np.abs(strain).max()

    def minimum(x, y):
        curve = np.polynomial.Polynomial.fit(x / scale, y - energy.min(), 4 if len(x) >= 7 else 3)
        lowest = x[y.argmin()]
        roots = curve.deriv().roots()
        roots = roots[abs(roots.imag) < 1e-9].real
        roots = [r for r in roots if curve.deriv(2)(r) > 0 and x.min() <= r * scale <= x.max()]
        if not roots:
            return None, curve
        return min(roots, key=lambda r: abs(r * scale - lowest)), curve

    best, curve = minimum(strain, energy)
    if best is None:
        raise ProblemError('the energies have no minimum inside the scanned range')
    shifts, others = np.zeros(len(strain)), np.zeros(len(strain))
    if len(strain) > MIN_POINTS:
        for i in range(len(strain)):
            keep = np.arange(len(strain)) != i
            other, rest = minimum(strain[keep], energy[keep])
            others[i] = np.abs(rest(strain[keep] / scale) + energy.min() - energy[keep]).max()
            shifts[i] = np.inf if other is None else abs(other - best) * scale
    x = np.linspace(strain.min(), strain.max(), 200)
    drawn = x, curve(x / scale) + energy.min()
    return best * scale, curve(best) + energy.min(), shifts.max(), int(others.argmin()), drawn


def off_curve(shift, strain):
    amount = 'has no minimum' if np.isinf(shift) else f'moves by up to {shift:.2%}'
    return (f'the energies are not on one smooth curve, the result {amount} when one point is left out. '
            f'Strain {strain} fits worst, check fit.png and that run')


def read_result(folder, prefix='geo_end'):
    """Return (state, energy in eV) of one DFTB+ run.

    States: 'done', 'geometry' (steps used up), 'scc' (charges not converged),
    'unfinished' (still running, or stopped with an error).
    """
    try:
        with open(os.path.join(folder, 'detailed.out'), encoding='utf-8', errors='replace') as out:
            text = out.read()
    except FileNotFoundError:
        return 'unfinished', None
    if 'SCC is NOT converged' in text:
        return 'scc', None
    if 'Geometry did NOT converge' in text:
        return 'geometry', None
    if 'Geometry converged' not in text:
        return 'unfinished', None
    # with electronic smearing, the forces belong to the free energy and not to the total energy
    for name in ('Force related energy', 'Total Mermin free energy', 'Total energy'):
        found = re.findall(name + r':\s+(\S+) H', text, re.I)
        if found:
            break
    else:
        return 'unfinished', None
    start = io.read(os.path.join(folder, 'dftb_in.gen'))
    end_file = os.path.join(folder, prefix + '.gen')
    if os.path.exists(end_file) and not np.allclose(io.read(end_file).cell, start.cell, atol=1e-4):
        raise ProblemError(f'DFTB+ changed the lattice in {folder}')
    return 'done', float(found[-1]) * units.Hartree


def error_text(folder):
    """The error that DFTB+ printed, on one line."""
    try:
        with open(os.path.join(folder, 'dftb.log'), encoding='utf-8', errors='replace') as log:
            text = log.read()
    except FileNotFoundError:
        return ''
    found = text.rfind('ERROR!')
    lines = [line.strip(' ->') for line in text[found:].splitlines()[1:4]] if found >= 0 else text.splitlines()[-1:]
    return ' '.join(line for line in lines if line and not line.startswith(('ERROR STOP', 'Note:', 'Path:')))


# ---------------------------------------------------------------- running DFTB+

class Runner:
    """Start DFTB+ in a folder, either here or through a queue."""

    def __init__(self, options):
        self.script = options.submit
        self.blocking = options.submit is None or options.wait
        command = options.command
        if self.script:
            command = options.submit_with + (' --wait' if options.wait else '')
        self.command = shlex.split(command)
        if shutil.which(self.command[0]) is None:
            raise ProblemError(f'the program {self.command[0]} was not found')
        self.env = dict(os.environ)
        if self.script:
            if not os.path.isfile(self.script):
                raise ProblemError(f'the job script {self.script} does not exist')
            self.command.append(os.path.basename(self.script))
            self.workers = 100 if options.wait else 1
        else:
            self.workers = options.jobs
            if options.jobs > 1:
                self.env.setdefault('OMP_NUM_THREADS', str(max(1, (os.cpu_count() or 1) // options.jobs)))

    def __call__(self, folder):
        # an old result must not be mistaken for the one of this run
        out = os.path.join(folder, 'detailed.out')
        if os.path.exists(out):
            os.replace(out, os.path.join(folder, 'detailed.previous.out'))
        if self.script:
            shutil.copy2(self.script, folder)
        with open(os.path.join(folder, 'launches'), 'a', encoding='utf-8') as launches:
            launches.write(time.strftime('%Y-%m-%d %H:%M:%S ') + shlex.join(self.command) + '\n')
        log = 'submit.log' if self.script else 'dftb.log'
        with open(os.path.join(folder, log), 'w', encoding='utf-8') as stream:
            code = subprocess.run(self.command, cwd=folder, env=self.env, stdout=stream,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if self.script and not self.blocking and code != 0:
            os.remove(os.path.join(folder, 'launches'))
            raise ProblemError(f'{shlex.join(self.command)} failed in {folder}, see submit.log there')
        if self.script and self.blocking:
            # shared file systems can show the files of another computer with a delay
            for _ in range(15):
                if os.path.exists(out):
                    break
                time.sleep(1)


class Scan:
    """All runs of one structure."""

    def __init__(self, name, atoms, options):
        self.name, self.atoms, self.options = name, atoms, options
        self.folder = os.path.join(options.out, name)
        if not atoms.cell[:2].any(axis=1).all():
            raise ProblemError('the structure has no lattice vectors a and b')
        self.hsd, self.prefix, self.notes = make_hsd(options.template, atoms, options.moved, options.momentum)
        a, b = atoms.cell.lengths()[:2]
        if abs(a - b) > 1e-3 * a:
            self.notes.append('a and b differ, their ratio is kept and only the common scale is optimized')
        if self._gap_along_c() < 5:
            self.notes.append('there is no vacuum along c, and c is kept as it is')
        n = options.points
        self.steps = list(range(-n, n + 1))
        self.ended = set()      # folders whose run came to its end during this call
        self.continued = {}
        self.points = []
        self.fit = None, None   # curve and strain of the minimum
        self.result = None
        self.problem = None
        self.waiting = []

    def _gap_along_c(self):
        z = np.sort(self.atoms.get_scaled_positions()[:, 2])
        gap = np.diff(np.append(z, z[0] + 1)).max()
        a, b, c = self.atoms.cell
        normal = np.cross(a, b)
        return gap * abs(np.dot(c, normal)) / np.linalg.norm(normal)

    def strain(self, step):
        return round(step * self.options.step, 10)

    def strained(self, strain, atoms=None):
        atoms = (atoms or self.atoms).copy()
        cell = self.atoms.cell.array.copy()
        cell[:2] *= 1 + strain
        atoms.set_cell(cell, scale_atoms=True)
        return atoms

    def point_folder(self, step):
        return os.path.join(self.folder, str(self.strain(step)))

    def prepare(self, folder, atoms, compare_positions=True):
        """Write the input, or make sure that what is there belongs to the same calculation."""
        hsd_file = os.path.join(folder, 'dftb_in.hsd')
        if not os.path.exists(hsd_file):
            os.makedirs(folder, exist_ok=True)
            io.write(os.path.join(folder, 'dftb_in.gen'), atoms, format='gen')
            with open(hsd_file, 'w', encoding='utf-8') as hsd:
                hsd.write(self.hsd)
            return
        start = os.path.join(folder, 'dftb_in.start.gen')
        old = io.read(start if os.path.exists(start) else os.path.join(folder, 'dftb_in.gen'))
        with open(hsd_file, encoding='utf-8') as hsd:
            same = hsd.read() == self.hsd
        same = same and old.get_chemical_symbols() == atoms.get_chemical_symbols()
        same = same and np.allclose(old.cell, atoms.cell, atol=1e-6)
        if compare_positions:
            same = same and np.allclose(old.positions, atoms.positions, atol=1e-6)
        if not same:
            raise ProblemError(f'{folder} was made with other settings or another structure. '
                               'Energies from different settings cannot be compared, so choose a new --out folder')

    def run(self, folders, runner, pool):
        """Bring every folder to a final state. Return {folder: (state, energy)}."""
        while True:
            states, start = {}, []
            for folder in folders:
                state, energy = states[folder] = read_result(folder, self.prefix)
                if state == 'done':
                    continue
                marker = os.path.join(folder, 'launches')
                if folder not in self.continued and (self.options.retry or not runner.script):
                    # begin the count again for everything that did not finish in an earlier call
                    self.continued[folder] = 0
                    if state != 'geometry':
                        start.append(folder)
                        continue
                if not os.path.exists(marker):
                    self.continued.setdefault(folder, 0)
                    start.append(folder)
                elif state == 'geometry':
                    if folder not in self.continued:
                        with open(marker, encoding='utf-8') as launches:
                            self.continued[folder] = len(launches.readlines()) - 1
                    if self.continued[folder] < self.options.max_restarts:
                        self.continued[folder] += 1
                        self._continue_from_last(folder)
                        start.append(folder)
                elif state == 'unfinished' and runner.script and folder not in self.ended:
                    states[folder] = 'waiting', None
            if not start:
                return states
            print(f'{self.name}: {"submitting" if runner.script else "running"} {len(start)} '
                  f'calculation{"s" if len(start) > 1 else ""}', flush=True)
            list(pool.map(runner, start))
            if runner.blocking:
                self.ended.update(start)

    def _continue_from_last(self, folder):
        last = os.path.join(folder, self.prefix + '.gen')
        start = os.path.join(folder, 'dftb_in.start.gen')
        current = os.path.join(folder, 'dftb_in.gen')
        if os.path.exists(last):
            if not os.path.exists(start):
                shutil.copy2(current, start)
            shutil.copy2(last, current)

    def optimize(self, runner, pool):
        """Scan, widen the scan until the minimum is inside, fit, and relax in the best cell."""
        try:
            limit = 3 * self.options.points
            while True:
                for step in self.steps:
                    self.prepare(self.point_folder(step), self.strained(self.strain(step)))
                states = self.run([self.point_folder(step) for step in self.steps], runner, pool)
                self.points = [(self.strain(step),) + states[self.point_folder(step)] for step in self.steps]
                self.waiting = [self.point_folder(s) for s, p in zip(self.steps, self.points) if p[1] == 'waiting']
                if self.waiting:
                    return
                done = [(step, energy) for step, (_, state, energy) in zip(self.steps, self.points) if state == 'done']
                if len(done) < MIN_POINTS:
                    break
                lowest = min(done, key=lambda p: p[1])[0]
                new = []
                if sum(step < lowest for step, _ in done) < 2:
                    new += [min(self.steps) - 1, min(self.steps) - 2]
                if sum(step > lowest for step, _ in done) < 2:
                    new += [max(self.steps) + 1, max(self.steps) + 2]
                new = [s for s in new if abs(s) <= limit and self.strain(s) > -0.5]
                if not new:
                    break
                self.steps = sorted(self.steps + new)
            self.finish(runner, pool)
        except ProblemError as error:
            self.problem = str(error)
        except Exception as error:      # keep the other structures going
            self.problem = f'{type(error).__name__}: {error}'

    def finish(self, runner, pool):
        reasons = {'scc': 'the charges did not converge', 'geometry': 'the atoms did not converge',
                   'unfinished': 'DFTB+ stopped'}
        left_out = {}
        for step, (strain, state, _) in zip(self.steps, self.points):
            if state != 'done':
                detail = error_text(self.point_folder(step)) if state == 'unfinished' else ''
                left_out.setdefault(reasons[state] + (f': {detail}' if detail else ''), []).append(str(strain))
        for reason, strains in left_out.items():
            self.notes.append(f'left out strain {", ".join(strains)}, {reason}')
        done = [(strain, energy) for strain, state, energy in self.points if state == 'done']
        # after widening the scan, points far from the minimum would only distort the fit
        lowest = min(done, key=lambda p: p[1])[0] if done else 0
        reach = (self.options.points + 0.5) * self.options.step
        near = [p for p in done if abs(p[0] - lowest) < reach]
        best, fitted, shift, index, curve = fit_minimum([p[0] for p in near], [p[1] for p in near])
        self.fit = curve, best
        if shift > 1e-3:
            self.notes.append(off_curve(shift, near[index][0]))

        nearest = min(done, key=lambda p: abs(p[0] - best))[0]
        relaxed = io.read(os.path.join(self.folder, str(nearest), self.prefix + '.gen'))
        folder = os.path.join(self.folder, f'final_{best:+.6f}')
        start = self.strained(best, relaxed)
        self.prepare(folder, start, compare_positions=False)
        state, energy = self.run([folder], runner, pool)[folder]
        if state == 'waiting':
            self.waiting = [folder]
            return
        if state != 'done':
            raise ProblemError(f'the final run in {folder} failed, {reasons[state]} {error_text(folder)}'.strip())

        tolerance = max(1e-3, 1e-4 * len(self.atoms))
        lowest = min(e for _, e in done)
        if energy > lowest + tolerance or abs(energy - fitted) > 5 * tolerance:
            self.notes.append(f'the final energy differs from the curve by {energy - fitted:+.4f} eV, '
                              'so the atoms may have relaxed into different arrangements')
        final = io.read(os.path.join(folder, self.prefix + '.gen'))
        final.set_cell(start.cell)      # gen files of DFTB+ round the lattice
        io.write(os.path.join(self.folder, 'optimized.gen'), final)
        io.write(os.path.join(self.folder, 'optimized.cif'), final)
        lengths = final.cell.lengths()
        self.result = {'a': lengths[0], 'b': lengths[1], 'strain': best, 'energy': energy, 'uncertainty': shift}


# ---------------------------------------------------------------- output

def write_points(folder, atoms_cell, points, curve=None, best=None):
    a, b = atoms_cell.lengths()[:2]
    with open(os.path.join(folder, 'energies.csv'), 'w', newline='', encoding='utf-8') as stream:
        table = csv.writer(stream)
        table.writerow(['strain', 'a_angstrom', 'b_angstrom', 'energy_eV', 'state'])
        for strain, state, energy in points:
            table.writerow([strain, f'{a * (1 + strain):.6f}', f'{b * (1 + strain):.6f}',
                            '' if energy is None else f'{energy:.8f}', state])
    if curve is None:
        return
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return
    done = np.array([(s, e) for s, state, e in points if state == 'done'])
    figure = Figure(figsize=(5, 3.6), layout='constrained')
    axes = figure.add_subplot()
    axes.plot(a * (1 + curve[0]), curve[1] - done[:, 1].min(), color='#2a78d6', lw=2, label='Fit')
    axes.plot(a * (1 + done[:, 0]), done[:, 1] - done[:, 1].min(), 'o', color='#222222', ms=5, label='DFTB+')
    axes.axvline(a * (1 + best), color='#888888', lw=1, ls='--')
    axes.set(xlabel='Lattice constant a (Å)', ylabel='Energy above lowest point (eV)',
             title=f'Minimum at a = {a * (1 + best):.4f} Å')
    axes.spines[['top', 'right']].set_visible(False)
    axes.legend(frameon=False)
    figure.savefig(os.path.join(folder, 'fit.png'), dpi=200)


def find_structures(paths, input_name, out):
    """Return {name: atoms} for structure files and for folders that hold them."""
    lo = lattice_opt()
    lo.save_parameters(0, 0, '', out, input_name, 0)
    found = {}
    for path in paths:
        if os.path.isdir(path):
            files = lo.read_path(path)
            if not files:
                raise ProblemError(f'no {input_name} was found in {path}, see --input-name')
            root = os.path.dirname(os.path.abspath(path))
            named = [(os.path.relpath(os.path.dirname(os.path.abspath(f)), root), f) for f in files]
        else:
            named = [(os.path.splitext(os.path.basename(path))[0], path)]
        for name, file in named:
            if name in found:
                raise ProblemError(f'two structures are called {name}, rename one of them')
            try:
                found[name] = io.read(file)
            except Exception as error:
                raise ProblemError(f'{file} could not be read: {error}') from error
    return found


def fit_only(folders):
    """Fit scans that were run by hand, for example after dftb_batch.py."""
    failed = False
    for folder in folders:
        points = []
        for entry in os.listdir(folder):
            try:
                strain = float(entry)
            except ValueError:
                continue
            points.append((strain,) + read_result(os.path.join(folder, entry)) + (entry,))
        points.sort()
        done = [p for p in points if p[1] == 'done']
        try:
            best, energy, shift, index, curve = fit_minimum([p[0] for p in done], [p[2] for p in done])
        except ProblemError as error:
            print(f'{folder}: {error}')
            failed = True
            continue
        cell = io.read(os.path.join(folder, done[0][3], 'dftb_in.gen')).cell.copy()
        cell[:2] /= 1 + done[0][0]
        write_points(folder, cell, [p[:3] for p in points], curve, best)
        a, b = cell.lengths()[:2] * (1 + best)
        print(f'{folder}: a = {a:.4f} Å, b = {b:.4f} Å, strain {best:+.3%}, energy {energy:.4f} eV')
        for strain, state, _, entry in points:
            if state != 'done':
                print(f'  note: {entry} is left out ({state})')
        if shift > 1e-3:
            print('  note: ' + off_curve(shift, done[index][0]))
    return int(failed)


def report(scans, out):
    print()
    with open(os.path.join(out, 'summary.csv'), 'w', newline='', encoding='utf-8') as stream:
        table = csv.writer(stream)
        table.writerow(['structure', 'status', 'a_angstrom', 'b_angstrom', 'strain', 'energy_eV',
                        'fit_uncertainty_strain', 'notes'])
        for scan in scans:
            r = scan.result
            if r:
                status = 'done'
                print(f'{scan.name}: a = {r["a"]:.4f} Å, b = {r["b"]:.4f} Å, strain {r["strain"]:+.3%}, '
                      f'energy {r["energy"]:.4f} eV')
                values = [f'{r["a"]:.6f}', f'{r["b"]:.6f}', f'{r["strain"]:.6f}', f'{r["energy"]:.8f}',
                          f'{r["uncertainty"]:.6f}']
            else:
                status = 'waiting' if scan.waiting and not scan.problem else 'failed'
                values = [''] * 5
                if status == 'waiting':
                    print(f'{scan.name}: waiting for submitted calculations ({len(scan.waiting)}), '
                          'for example ' + scan.waiting[0])
                else:
                    print(f'{scan.name}: FAILED, {scan.problem}')
            for note in scan.notes:
                print(f'  note: {note}')
            table.writerow([scan.name, status] + values + ['; '.join(scan.notes + [scan.problem or '']).strip('; ')])


def momentum(text):
    match = re.fullmatch(r'([A-Z][a-z]?)=([spdf])', text)
    if not match:
        raise argparse.ArgumentTypeError('write it like S=d')
    return match.groups()


def moved_atoms(text):
    if text in ('all', 'first-layer') or text.isdigit():
        return text
    raise argparse.ArgumentTypeError('use all, first-layer or the number of the last atom that may move')


def parse(arguments):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('structures', nargs='+', help='structure files, or folders that are searched for --input-name')
    parser.add_argument('--template', help='DFTB+ input with everything except the structure')
    parser.add_argument('--out', default='lattice_scan', help='result folder (default: %(default)s)')
    parser.add_argument('--input-name', default='dftb_in.gen', help='file to look for in folders (default: %(default)s)')
    parser.add_argument('--points', type=int, default=5, help='strains on each side of zero (default: %(default)s)')
    parser.add_argument('--step', type=float, default=0.01, help='strain between points (default: %(default)s)')
    parser.add_argument('--moved', type=moved_atoms, metavar='WHICH',
                        help='all, first-layer (fix all layers but that of atom 1) or the number of the last atom '
                             'that may move (default: as in the template)')
    parser.add_argument('--momentum', type=momentum, action='append', default=[], metavar='S=d',
                        help='highest angular momentum of an element (default: from the template or the .skf files)')
    parser.add_argument('--command', default='dftb+', help='how to start DFTB+ here (default: %(default)s)')
    parser.add_argument('--jobs', type=int, default=1, help='calculations at the same time (default: %(default)s)')
    parser.add_argument('--submit', metavar='JOB.SH', help='submit this job script in every folder instead')
    parser.add_argument('--submit-with', default='sbatch', help='submit command (default: %(default)s)')
    parser.add_argument('--wait', action='store_true', help='stay until the submitted jobs end (SLURM only)')
    parser.add_argument('--max-restarts', type=int, default=2,
                        help='continue a relaxation that ran out of steps this often (default: %(default)s)')
    parser.add_argument('--retry', action='store_true', help='submit unfinished and failed jobs again')
    parser.add_argument('--fit-only', action='store_true', help='only fit finished scans, given as folders')
    options = parser.parse_args(arguments)
    options.momentum = dict(options.momentum)
    if not options.fit_only and not options.template:
        parser.error('--template is needed')
    if options.points < 2 or options.step <= 0 or options.points * options.step >= 0.5 or options.jobs < 1:
        parser.error('--points must be at least 2, --step and --jobs positive, and points*step below 0.5')
    return options


def main(arguments=None):
    """Return 0 when all is done, 1 when something failed, 3 while jobs are waiting."""
    options = parse(arguments)
    try:
        if options.fit_only:
            return fit_only(options.structures)
        runner = Runner(options)
        scans = []
        # everything is checked before the first calculation starts
        for name, atoms in find_structures(options.structures, options.input_name, options.out).items():
            try:
                scans.append(Scan(name, atoms, options))
            except ProblemError as error:
                raise ProblemError(f'{name}: {error}') from error
    except ProblemError as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    os.makedirs(options.out, exist_ok=True)
    with ThreadPoolExecutor(runner.workers) as pool, ThreadPoolExecutor(len(scans)) as structures:
        list(structures.map(lambda scan: scan.optimize(runner, pool), scans))
    for scan in scans:
        if scan.points:
            write_points(scan.folder, scan.atoms.cell, scan.points, *scan.fit)
    report(scans, options.out)
    if any(scan.waiting for scan in scans):
        print('\nRun the same command again when the jobs are done. If a job is no longer in the queue and '
              'its folder has no result, add --retry.')
    if any(scan.result is None and not scan.waiting for scan in scans):
        return 1
    return 3 if any(scan.waiting for scan in scans) else 0


if __name__ == '__main__':
    sys.exit(main())
