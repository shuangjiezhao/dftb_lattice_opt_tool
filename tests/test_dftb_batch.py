import os
import sys

import numpy as np
import pytest
from ase import Atoms, io
from ase.build import graphene
from ase.neighborlist import neighbor_list

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from dftb_batch import lattice_opt

GEOMETRY = 'Geometry = GenFormat {\n  <<< "dftb_in.gen"\n}\n'
DRIVER = 'Driver = LBFGS {\n  MaxForceComponent = 1e-4\n  MaxSteps = 30000\n}\n'
HAMILTONIAN = '''Hamiltonian = DFTB {
  SCC = Yes
  SlaterKosterFiles = Type2FileNames {
    Prefix = "/home/some user/slater koster/3ob-3-1/"
    Separator = "-"
    Suffix = ".skf"
  }
  MaxAngularMomentum = {
  }
}
'''


@pytest.fixture
def lo(tmp_path):
    lo = lattice_opt()
    lo.save_parameters(2, 0.01, 'scan', str(tmp_path / 'out'), 'dftb_in.gen', 0)
    return lo


@pytest.fixture
def bilayer():
    layer = graphene(size=(3, 3, 1), vacuum=8)
    top = layer.copy()
    top.positions[:, 2] += 3.4
    return layer + top


def make_hsd(lo, tmp_path, template, geo=None, sep=None):
    path = tmp_path / 'template.hsd'
    path.write_text(template)
    geo = geo or Atoms('CHNO', positions=np.eye(4, 3), cell=[5, 5, 5], pbc=True)
    return list(lo.generate_hsd([geo], path, lo.pre_set_momenta(), [sep])[0])


def test_atoms_follow_the_lattice(lo, bilayer):
    reference = neighbor_list('d', bilayer, 1.7)
    for i, geo in zip(range(-2, 3), lo.lattice_sep(bilayer)):
        bonds = neighbor_list('d', geo, 1.7)
        assert len(bonds) == len(reference)
        np.testing.assert_allclose(bonds, bonds[0])
        np.testing.assert_allclose(bonds[0], reference[0] * (1 + 0.01 * i))
        np.testing.assert_allclose(geo.positions[:, 2], bilayer.positions[:, 2])
        np.testing.assert_allclose(geo.cell[2], bilayer.cell[2])


def test_scale_atoms_false_keeps_positions(lo, bilayer):
    for geo in lo.lattice_sep(bilayer, scale_atoms=False):
        np.testing.assert_allclose(geo.positions, bilayer.positions)


def test_structure_without_lattice_is_refused(lo):
    with pytest.raises(ValueError):
        lo.lattice_sep(Atoms('C'))


@pytest.mark.parametrize('blocks', [DRIVER + HAMILTONIAN, HAMILTONIAN + DRIVER])
def test_new_lines_land_in_their_blocks(lo, tmp_path, blocks):
    lines = make_hsd(lo, tmp_path, GEOMETRY + blocks, sep=2)
    i = lines.index('Driver = LBFGS {')
    assert lines[i + 1:i + 4] == ['  MovedAtoms = 1:2', '  MaxForceComponent = 1e-4', '  MaxSteps = 30000']
    i = lines.index('  MaxAngularMomentum = {')
    assert lines[i + 1:i + 6] == ['    C = "p"', '    H = "s"', '    N = "p"', '    O = "p"', '  }']
    # everything else is copied unchanged
    added = {'  MovedAtoms = 1:2', '    C = "p"', '    H = "s"', '    N = "p"', '    O = "p"'}
    assert [l for l in lines if l not in added] == (GEOMETRY + blocks).splitlines()[1:]


@pytest.mark.parametrize('change', [
    ('30000', '1000'),
    ('  MaxSteps = 30000\n', ''),
    ('MaxAngularMomentum = {\n  }', 'MaxAngularMomentum {}'),
    ('Geometry =', '# my template\n\nGeometry ='),
    ('Geometry = GenFormat {', 'any first line'),
    ('LBFGS {', 'LBFGS {\n  MovedAtoms = 1:-1'),
    ('  MaxAngularMomentum = {', '  MaxAngularMomentum = {\n    C = "d"'),
])
def test_template_variants(lo, tmp_path, change):
    template = GEOMETRY + DRIVER + HAMILTONIAN
    assert change[0] in template
    lines = make_hsd(lo, tmp_path, template.replace(*change), sep=2)
    assert lines[0] == '  <<< "dftb_in.gen"'
    assert [l.strip() for l in lines if 'MovedAtoms' in l] == ['MovedAtoms = 1:2']
    assert [l.strip() for l in lines if l.strip().startswith('C =')] == ['C = "p"']
    assert sum(l.count('{') - l.count('}') for l in lines) == -1    # assign_hsd opens Geometry


def test_bad_input_is_reported(lo, tmp_path):
    good = GEOMETRY + DRIVER + HAMILTONIAN
    with pytest.raises(ValueError, match='Driver'):
        make_hsd(lo, tmp_path, GEOMETRY + HAMILTONIAN)
    with pytest.raises(ValueError, match='first'):
        make_hsd(lo, tmp_path, DRIVER + GEOMETRY + HAMILTONIAN)
    with pytest.raises(ValueError, match='layer_sep_index'):
        make_hsd(lo, tmp_path, good, sep=5)
    with pytest.raises(KeyError, match='Zn'):
        make_hsd(lo, tmp_path, good, geo=Atoms('Zn'))
    with pytest.warns(UserWarning, match='dftb_in.gen'):
        make_hsd(lo, tmp_path, good.replace('dftb_in.gen', 'other.gen'))
    with pytest.raises(ValueError, match='one entry per structure'):
        lo.generate_hsd([Atoms('C'), Atoms('C')], tmp_path / 'template.hsd', lo.pre_set_momenta(), [None])


def test_pre_set_momenta_fit_3ob(lo):
    published = {'C': 'p', 'F': 'p', 'H': 's', 'N': 'p', 'O': 'p', 'P': 'd', 'S': 'd'}
    momenta = lo.pre_set_momenta()
    assert {s: momenta[s] for s in published} == {s: f'{s} = "{l}"' for s, l in published.items()}


def test_whole_workflow(lo, tmp_path, bilayer):
    """The steps from the README."""
    for name in ('b', 'a', 'c'):
        (tmp_path / 'in' / name).mkdir(parents=True)
        bilayer.write(tmp_path / 'in' / name / 'dftb_in.gen')
    (tmp_path / 'template.hsd').write_text(GEOMETRY + DRIVER + HAMILTONIAN)
    (tmp_path / 'submit.sh').write_text('dftb+\n')

    paths = lo.read_path(str(tmp_path / 'in'))
    assert [os.path.basename(os.path.dirname(p)) for p in paths] == ['a', 'b', 'c']
    collect = [lo.lattice_sep(io.read(p)) for p in paths]
    lo.folders_make(paths)
    lo.assign_geo(collect, paths)
    hsd = lo.generate_hsd(collect, tmp_path / 'template.hsd', lo.pre_set_momenta(), [None, 18, 3])
    lo.assign_hsd(collect, hsd, paths)
    lo.assign_submit(collect, tmp_path / 'submit.sh', paths)

    for name, moved in zip('abc', ('1:-1', '1:18', '1:3')):
        for i in range(-2, 3):
            folder = tmp_path / 'out' / 'scan' / name / str(i * 0.01)
            assert sorted(os.listdir(folder)) == ['dftb_in.gen', 'dftb_in.hsd', 'submit.sh']
            geo = io.read(folder / 'dftb_in.gen')
            np.testing.assert_allclose(geo.cell[:2], bilayer.cell[:2] * (1 + 0.01 * i), atol=1e-8)
            text = (folder / 'dftb_in.hsd').read_text()
            assert text.startswith(GEOMETRY)
            assert f'  MovedAtoms = {moved}\n' in text

    # a second run must not overwrite the first
    with pytest.raises(FileExistsError):
        lo.folders_make(paths)


def test_read_path_ignores_earlier_results(lo, tmp_path, bilayer):
    lo.folder_path = str(tmp_path)
    bilayer.write(tmp_path / 'dftb_in.gen')
    paths = lo.read_path(str(tmp_path))
    assert paths == [str(tmp_path / 'dftb_in.gen')]
    lo.folders_make(paths)
    lo.assign_geo([lo.lattice_sep(bilayer)], paths)
    assert lo.read_path(str(tmp_path)) == paths


def test_folder_names(lo, tmp_path):
    # both would end up in out/scan/x, so nothing is created
    with pytest.raises(FileExistsError, match='subdir_layernum'):
        lo.folders_make(['a/x/dftb_in.gen', 'b/x/dftb_in.gen'])
    assert not (tmp_path / 'out').exists()
    # '..' in the input path does not lead out of the result folder
    lo.subdir_layernum = 2
    lo.folders_make(['../in/x/dftb_in.gen'])
    assert os.listdir(tmp_path / 'out') == ['scan']
