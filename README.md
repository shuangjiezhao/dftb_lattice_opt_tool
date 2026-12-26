# DFTB+ Lattice Optimization Tool
## Overview
The dftb_lattice_opt_tool is a Python script that simplifies the process of batch lattice optimization calculations using the DFTB+ (Density-Functional Tight-Binding) software. It automates the generation of hierarchical directories, assignment of lattice parameters, and creation of DFTB+ input files (.hsd) for multiple structures.
Key Features

- Pre-set angular momentum values for common chemical elements
- Ability to add or remove angular momentum for specific elements
- Automatic generation of directories based on the specified gradient and step length
- Assignment of geometry files (.gen) to the appropriate directories
- Generation and assignment of DFTB+ input files (.hsd) with the correct lattice parameters
- Copying of submission scripts (e.g., .sh) to the generated directories

## Requirements
Python 3.8 or newer with `ase` and `numpy` (`pip install ase`), and `matplotlib` for the plots. Run the script from the folder that contains `dftb_batch.py`, or add that folder to `PYTHONPATH`.

## One command from structure to lattice constant
```
python dftb_auto.py structure.cif --template template.hsd
```
For every structure, `dftb_auto.py`

1. makes the strained cells (-5 % to +5 % in a and b, change it with `--points` and `--step`),
2. completes the `.hsd` template (see below) and runs or submits DFTB+,
3. checks that charges and atoms converged, and continues relaxations that ran out of steps,
4. adds more strains if the minimum is not inside the scanned range,
5. fits the energies and relaxes the atoms once more at the best lattice constant.

You can give several structures in any format that ASE reads, or a folder that is searched for `dftb_in.gen` (`--input-name` for another name). Results are in `lattice_scan` (`--out`):

- `summary.csv`: lattice constants, energy and notes for every structure. Read the notes, they name failed runs and energies that do not lie on one curve.
- `<structure>/optimized.gen` and `optimized.cif`: the relaxed structure in the best cell.
- `<structure>/energies.csv` and `fit.png` (needs `matplotlib`): the scan and the fit.

Run the same command again to continue after an interruption. Finished runs are not repeated. With a changed template or structure, use a new `--out` folder, because energies from different settings cannot be compared.

### On a cluster
```
python dftb_auto.py structure.cif --template template.hsd --submit job.sh          # sbatch, then stops
python dftb_auto.py structure.cif --template template.hsd --submit job.sh --wait   # SLURM: stays until all is done
```
`job.sh` is your own job script. It is copied to every run folder, submitted there, and must start DFTB+ in that folder. Without `--wait`, run the command again when the jobs are done: the first time it submits the final run, and then it writes the result. `--submit-with qsub` is for other queues. `--retry` submits lost and failed jobs again. To run on the computer you are on, use `--jobs 4` for four calculations at a time and `--command` if DFTB+ is not called `dftb+`.

### What is filled in for you
- `MaxAngularMomentum` comes from the Slater-Koster files that the template names. A value in the template or `--momentum S=d` is used instead if you give one, with a note if it does not match the files.
- Entries of `MaxAngularMomentum` and `HubbardDerivs` for elements that a structure does not have are removed, so one template can serve many structures.
- `MovedAtoms` stays as in the template. `--moved 10` lets atoms 1 to 10 move, and `--moved first-layer` finds the layer of atom 1 from the bonds and fixes all others.

### What you still decide
The physical settings in the template (Slater-Koster set, k-points, dispersion, convergence limits), which layer may move, and whether the noted warnings matter. a and b are scaled together and c is kept, so a/b and the angle do not change.

### Fit a scan that is already finished
```
python dftb_auto.py --fit-only lattice_optimization/structure
```
The folder must contain the strain folders (`-0.01`, `0.0`, ...) that `dftb_batch.py` makes.

## Step by step in Python
```python
###Import the necessary modules:

from ase import io
from dftb_batch import lattice_opt

###Initialize the lattice_opt class:
lo = lattice_opt()

###Set the required parameters:
lo.save_parameters(
    gradient_number=5,
    step_length=0.01,
    folder_name="lattice_optimization",
    folder_path="/path/to/output/directory",
    output="dftb_in.gen",
    subdir_layernum=2
)

###Prepare the angular momentum dictionary:
angular_m_dic = lo.pre_set_momenta()

###Read the input geometry files (sorted by path):
geo_path_list = lo.read_path("/path/to/input/directory")
print(geo_path_list)

###Generate the geometry files with varying lattice parameters:
geo_collect_all = []
for geo_path in geo_path_list:
    geo = io.read(geo_path)
    geo_collect = lo.lattice_sep(geo)
    geo_collect_all.append(geo_collect)

###Create the directories and assign the geometry files:
lo.folders_make(geo_path_list)
lo.assign_geo(geo_collect_all, geo_path_list)

###Generate and assign the DFTB+ input files (.hsd).
###layer_sep_index has one entry per structure, in the order of geo_path_list:
hsd_collect = lo.generate_hsd(
    geo_list=geo_collect_all,
    path_hsd_template="/path/to/hsd/template.hsd",
    angular_m_dic=angular_m_dic,
    layer_sep_index=[None, 10, 20]
)
lo.assign_hsd(geo_collect_all, hsd_collect, geo_path_list)

###Assign the submission scripts (e.g., .sh) to the directories:
lo.assign_submit(geo_collect_all, "/path/to/submit/template.sh", geo_path_list)
```

## What the settings mean

- `gradient_number` and `step_length`: with 5 and 0.01, the lattice vectors a and b are both changed from -5 % to +5 % in steps of 1 %, which gives 11 folders. c is kept. The atoms are strained together with the lattice. `lo.lattice_sep(geo, scale_atoms=False)` keeps their Cartesian positions instead, which puts all of the strain on the bonds that cross the cell border.
- `output`: the name of the geometry files that `read_path()` looks for. Only folders without subfolders are read. The files that the tool writes are always called `dftb_in.gen`.
- `subdir_layernum`: how many parent folders of each structure folder are kept in the result path. With 0, `input/a/b/dftb_in.gen` goes to `b/`, with 1 to `a/b/`.
- `layer_sep_index`: the number of the last atom that may move, counted from 1 as in DFTB+. 10 writes `MovedAtoms = 1:10`, so atom 11 and all later atoms are fixed. `None` moves all atoms.

## The .hsd template
The Geometry block comes first and reads `dftb_in.gen`. `dftb_batch.py` fills in `MaxAngularMomentum` and adds `MovedAtoms` to the `Driver` block. Everything else is copied unchanged.

```
Geometry = GenFormat {
  <<< "dftb_in.gen"
}
Driver = LBFGS {
  MaxForceComponent = 1e-4
  MaxSteps = 30000
}
Hamiltonian = DFTB {
  SCC = Yes
  SlaterKosterFiles = Type2FileNames {
    Prefix = "/path/to/slater-koster/files/"
    Separator = "-"
    Suffix = ".skf"
  }
  MaxAngularMomentum = {
  }
}
```

## Customization

- The pre_set_momenta() method provides a dictionary of pre-defined angular momentum values for common elements. You can use the add_momenta() and delete_momenta() methods to customize the angular momentum settings as needed. The right values depend on your Slater-Koster set, so compare them with its README. S is "d", as 3ob and mio need. It was "p" before, so repeat older calculations of structures with S that used the pre-defined value. `lo.add_momenta(angular_m_dic, "S", "p")` brings the old value back for a set without d functions on S.
- The save_parameters() method allows you to set the specific parameters for your lattice optimization, such as the gradient number, step length, output directory, and more.
- The script assumes the existence of a DFTB+ input file (.hsd) template. See the example above. You can modify the generate_hsd() method to generate the input files according to your specific requirements.
- The assign_submit() method copies a submission script (e.g., .sh) to the generated directories. You can customize the submission script as needed for your computing environment.

## Tests
`python -m pytest tests` (needs `pytest`). DFTB+ is not needed.

## Contributing
Contributions to this project are welcome. If you find any issues or have suggestions for improvements, please feel free to open a new issue or submit a pull request.

## License
This project is licensed under the MIT License.
