# SeisFlows WD

**2D wave-equation dispersion inversion with SPECFEM2D**

Recover a near-surface S-wave velocity model from Rayleigh-wave dispersion curves. The [control notebook](model_test.ipynb) starts from a small velocity model and sets up the full synthetic experiment, from mesh generation and shot modelling to adjoint simulations, gradient assembly, line search and model updates.

This is a research extension of [SeisFlows 3.5.6](https://github.com/adjtomo/seisflows/tree/bcf99f82f685cf242b679db944078b74a3a6a9cc). The example uses the vertical displacement component and one picked branch on each side of the source. The experimental 3D WD and multimode workflows are outside this release. The separate [SWD repository](https://github.com/zhangchang271/SWD) contains the MATLAB implementation.

## Install

Use Linux, Python 3.10–3.12 and a single-precision CPU build of SPECFEM2D. Use a fresh virtual environment because this distribution and upstream SeisFlows both provide the `seisflows` Python package and command. If you downloaded the ZIP, open the extracted directory and skip the first two commands.

```bash
git clone https://github.com/zhangchang271/SeisFlows-WD.git
cd SeisFlows-WD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[notebook,test]'
python -m pytest -q
```

The Python tests run without SPECFEM. They check notebook setup with a small substitute mesh, GLL I/O, shot layout, offset selection, frequency bins, curve input, adjoint files, model bounds and error reporting. The complete experiment also needs the source checkout for the notebook, model and input templates.

### SPECFEM2D

If you have a build, set `SPECFEM2D_ROOT` to the directory containing `bin/`. The four required executables are `xmeshfem2D`, `xspecfem2D`, `xcombine_sem` and `xsmooth_sem`. They must run as single processes in your shell. The default root is `./specfem2d`.

For a new build, install Git, Make, GCC, GFortran, Open MPI and the JPEG and PNG development libraries. The example uses [SPECFEM2D 8.1.0](https://github.com/SPECFEM/specfem2d/commit/e70c9c88e5f0a1edc64870c514ef52d08e5d1ef0). See the [build guide](https://specfem2d.readthedocs.io/en/latest/02_getting_started/) for other toolchains.

```bash
git clone https://github.com/SPECFEM/specfem2d.git
(
  set -e
  cd specfem2d
  git checkout e70c9c88e5f0a1edc64870c514ef52d08e5d1ef0
  git submodule update --init --recursive
  ./configure FC=gfortran CC=gcc MPIFC=mpif90 --with-mpi
  make -j2 all
)
export SPECFEM2D_ROOT="$PWD/specfem2d"
```

## Run the example

| Setting | Quick test | Reference experiment |
| --- | --- | --- |
| Shots | 3 at 30, 78 and 126 m | 27 from 0 to 156 m every 6 m |
| Receivers | 80 every 2 m | Same |
| Frequency band | 10–80 Hz at 0.5 Hz | 10–80 Hz at 0.1 Hz |
| Maximum offset | 96 m | 96 m, with shorter windows available |
| Requested iterations | 1 | 5 |
| Default work directory | `runs/quick` | `runs/demo` |

**Quick test from the terminal.** The command runs the notebook, including the inversion. It writes a separate executed notebook and leaves the source clean.

```bash
WD_QUICK=1 WD_RUN=1 jupyter nbconvert --execute --to notebook \
  --ExecutePreprocessor.timeout=-1 --output quick.executed.ipynb model_test.ipynb
```

Check `runs/quick/sflog.txt` for `COMPLETE ITERATION 01`. Check the optimizer table for an accepted step and compare `output/MODEL_01` against `output/MODEL_INIT`. A completed forward simulation alone does not establish a model update.

**Full experiment in Jupyter.** Run `jupyter lab model_test.ipynb` at the repository root. In cell 1 set `QUICK = False` and `RUN_INVERSION = True`, then run all cells. To review the setup first, leave `RUN_INVERSION = False`. Cell 6 still runs the mesher and solver to prepare the GLL models. Cell 7 prints the shell command for the inversion. After it finishes, rerun cell 8 to refresh the figure and history.

The notebook refuses to replace an existing work directory. Set `WD_WORKDIR_NAME` to a fresh directory for another run. Choose a short path without spaces for SPECFEM. Keep generated files outside the source tree or under the ignored `runs/` directory.

**On a cluster**, start the notebook or terminal command inside a compute allocation. The generic `cluster` backend launches processes within that allocation. It does not request nodes. Each shot uses one rank. `WD_WORKERS` sets the maximum number of simultaneous shots and defaults to 1. Increase it within your CPU and memory allocation. For a full noninteractive run, omit `WD_QUICK=1` above and use a different output notebook name.

## Read the results

Paths below are relative to the work directory.

| File or directory | Contents |
| --- | --- |
| `parameters.yaml`, `wd_config.npz` | SeisFlows controls, acquisition, sampling, bounds and offset windows |
| `waveforms/014/Uz_file_single_d.bin` | Reference shot 14, float32 vertical displacement, Fortran order, shape `(nt, ng)` |
| `dispersion/014/offset48r.npy` | Right-side target curve for the 96 m aperture |
| `output/GRADIENT_01/` | First gradient on the spectral-element mesh |
| `output/MODEL_01/proc000000_vs.bin` | Updated GLL velocities in m/s, with coordinates in `output/MODEL_INIT/` |
| `output/optimize/output_optim.txt` | CSV with the initial score followed by accepted steps |
| `models.pdf` | Model sections generated by cell 8 |
| `sflog.txt`, `logs/` | Workflow progress and per-task output |

### Interpreting the objective

The [original WD workflow](seisflows/workflow/WD_inversion.py) uses the right-side phase-velocity residual for the line search. It averages squared residuals over frequency, divides by two and averages over the included shots. The adjoint source uses **both** sides, with the right side taking precedence at a shared receiver. It uses a soft approximation to the pick, keeps the real part of the frequency-domain backprojection before the inverse FFT and normalizes each shot by its peak. This is an approximate update direction. The reported score does not measure a symmetric two-sided fit.

The initial density is fixed throughout. The workflow bounds Vs and resets Vp to 1.732 times Vs after each trial. If the search fails or the relative gain falls below 1%, the next iteration moves to a shorter offset window when available. The reference setup provides 96 to 16 m in 8 m steps. The quick setup uses a single window.

## Adapt the inputs

- **Velocity model.** Edit cells 2–3. The [demo file](models/demo_velocity_model.mat) contains `vs[depth, x]` with 40 rows and 160 columns in m/s. Grid intervals are 1 m, depth increases downwards and the source peak frequency is 30 Hz. The historical mesh spans x = 0–160 m and z = 0–39 m. The last horizontal interval uses linear extrapolation from the sampled grid.
- **Geometry.** Cell 4 defines the acquisition and maximum offset in metres. Keep the supplied regularly spaced geometry for the first run. Window labels count receiver intervals, so `offset48` means 48 × 2 m here. With topography enabled, the transform measures distance along the surface. The input depth datum is the highest surface point.
- **Observed curves.** The optional `MODE = "field"` path takes preprocessed curves, with a directory per source such as `field_data/dispersion/001/`. Supply `offset48r.npy`, `offset48l.npy` and matching files for every configured window. Each is a finite 1D phase-velocity array in m/s on the ascending frequency grid, including both endpoints (701 values for the reference settings). Use `[0.0]` only for a side with no selected receivers. Raw field records and real-data validation are outside this example.
- **Implementation.** [Model preparation](make_gll_model.py) maps gridded variables to GLL nodes. [The solver extension](seisflows/solver/specfem2dWd.py) reads binary gathers and picks curves. [The workflow](seisflows/workflow/WD_inversion.py) forms adjoint sources, combines kernels and updates the model. [The optimizer](seisflows/optimize/gradientWD.py) controls the line search.

## Citation and credits

For the inversion method, see Chang Zhang, Jing Li, Sherif Hanafy, Lige Bai, Hui Liu, Huaqing Cao and Yibo Wang (2026), [Wave-equation skeletonized inversion of dispersion curves and spectra](https://doi.org/10.1190/GEO-2024-0762), *Geophysics* 91(1), KS1–KS14. Machine-readable metadata is in [CITATION.cff](CITATION.cff).

Please also acknowledge [SeisFlows](https://doi.org/10.1016/j.cageo.2018.02.004), its [adjoint tomography workflow](https://doi.org/10.1093/gji/ggaa381) and [SPECFEM2D](https://github.com/SPECFEM/specfem2d/blob/master/CITATION.cff) when using these tools.

## License

The WD extension and this combined distribution use the [GNU General Public License version 3](LICENSE). The original SeisFlows code retains the [Princeton University BSD 2-Clause notice](LICENSE.SeisFlows). The 2026-12-31 source distribution modifies the workflow, solver interfaces, optimization, runtime, packaging and example setup. The [input templates](DATA/) are adapted from SPECFEM2D. SPECFEM2D is built separately and its executables are excluded from this repository.
