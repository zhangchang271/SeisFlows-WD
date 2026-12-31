"""Regression tests for the 2D WD example. No external solver is needed."""
from pathlib import Path
import shutil
import subprocess
import sys

import nbformat
import numpy as np
import pytest
import yaml

import make_gll_model
from seisflows.solver.specfem2dWd import Specfem2Dwd, norm_trace
from seisflows.system.cluster import Cluster
from seisflows.tools.config import custom_import
from seisflows.tools.specfem import read_fortran_binary, write_fortran_binary
from seisflows.workflow.WD_inversion import WdInversion

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("quick,ns,nfreq,end", [(False, 27, 701, 5), (True, 3, 141, 1)])
def test_notebook_setup(tmp_path, monkeypatch, quick, ns, nfreq, end):
    """Exercise the actual notebook, substituting only a small mesh and solver log."""
    work = tmp_path / "run"
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("WD_WORKDIR_NAME", str(work))
    monkeypatch.setenv("WD_QUICK", str(int(quick)))
    monkeypatch.setenv("WD_RUN", "0")
    monkeypatch.setenv("WD_WORKERS", "1")
    monkeypatch.setenv("SPECFEM2D_ROOT", str(tmp_path))
    (tmp_path / "bin").mkdir()
    for name in ("xmeshfem2D", "xspecfem2D", "xcombine_sem", "xsmooth_sem"):
        binary = tmp_path / "bin" / name
        binary.touch(mode=0o755)

    def mesh_fixture(workdir, executable, log_name, nproc):
        if executable == "xspecfem2D":
            out = workdir / "OUTPUT_FILES"
            (out / log_name).write_text("Maximum suggested time step = 1.251009392906950E-004\n")
            for key, values in (("x", [0, 159, 0, 159]), ("z", [39, 39, 0, 0])):
                write_fortran_binary(np.asarray(values, dtype="f4"), str(out / f"proc000000_{key}.bin"))

    monkeypatch.setattr(make_gll_model, "run_specfem_binary", mesh_fixture)
    if sys.platform == "win32":
        # Creating symlinks on Windows may require administrator privileges.
        monkeypatch.setattr(Path, "symlink_to", lambda p, t: p.write_bytes((p.parent / t).read_bytes()))

    nb = nbformat.read(ROOT / "model_test.ipynb", as_version=4)
    nbformat.validate(nb)
    ctx = {}
    cells = [c.source for c in nb.cells if c.cell_type == "code"]
    for source in cells[:-1]:
        exec(compile(source, "model_test.ipynb", "exec"), ctx)
    compile(cells[-1], "model_test.ipynb", "exec")
    params = yaml.safe_load((work / "parameters.yaml").read_text())
    assert params["end"] == end
    assert params["ntask"] == ns
    assert params["ntask_max"] == 1
    assert len(list(Path(params["path_specfem_data"]).glob("SOURCE_*"))) == ns
    np.testing.assert_array_equal(
        read_fortran_binary(str(Path(params["path_model_true"]) / "proc000000_vs.bin")),
        [194, 194, 740, 740],
    )
    wd = WdInversion(workdir=str(work))
    assert wd._npair == nfreq
    assert wd._offset_distance[48] == 96
    assert wd.timeSeq.size == 6000
    assert wd._receiver_coord.shape == (80, 2)
    assert wd._source_coord.shape == (ns, 2)
    np.testing.assert_allclose(wd._freq[[0, -1]], [10, 80])
    assert custom_import("solver", params["solver"]) is Specfem2Dwd
    subprocess.run([sys.executable, "-m", "seisflows.seisflows", "check"],
                   cwd=work, check=True)
    with pytest.raises(FileExistsError):
        exec(cells[5], ctx)


@pytest.mark.parametrize("side,indices", [("left", [2, 1, 0]), ("right", [2, 3, 4])])
def test_rt_physical_distance_and_frequency_blocks(side, indices):
    rng = np.random.default_rng(3)
    gx = np.array([1, 3, 5, 6, 9, 11])
    seismo = rng.normal(size=(64, len(gx)))
    solver = Specfem2Dwd()
    ml, saved = solver.RTcoord(seismo, 1., 1/128, 100, 125, 2, 39, 4, gx, 5, side)
    np.testing.assert_array_equal(saved["uxtpos" + side[0]], indices)
    spectrum = np.fft.fft(seismo[:, indices], n=128, axis=0)
    dist = abs(gx[indices] - 5)
    v = np.arange(100, 126)[:, None]
    expected = np.column_stack([
        (np.exp(2j * np.pi * f * dist / v) * spectrum[f]).sum(axis=1)
        for f in range(2, 40)
    ])
    np.testing.assert_allclose(saved["mm"], expected, atol=1e-12)
    np.testing.assert_allclose(ml, abs(expected), atol=1e-12)


def test_binary_gather_and_silent_traces(tmp_path):
    data = np.array([[0., -2.], [0., 1.], [0., 0.]], dtype="f4")
    data.T.tofile(tmp_path / "Uz_file_single_d.bin")
    seismo = Specfem2Dwd().read_shot(tmp_path, ascii=0, ng=2)
    np.testing.assert_array_equal(seismo, data)
    np.testing.assert_array_equal(norm_trace(seismo), data / 2)


def test_failed_submission_is_reported(monkeypatch):
    def fail(*args, **kwargs):
        if kwargs["check"]:
            raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(SystemExit) as failure:
        Cluster().submit(workdir=".")
    assert failure.value.code != 0


def test_field_curves_and_two_sided_adjoint(tmp_path, monkeypatch):
    """Use a small gather to exercise the actual picker and adjoint file writer."""
    monkeypatch.setenv("SEISFLOWS_TASKID", "0")
    shot = tmp_path / "scratch" / "solver" / "001"
    field = tmp_path / "field" / "001"
    for path in (shot / "traces/syn", shot / "traces/adj", shot / "disp/obs",
                 shot / "disp/syn", field):
        path.mkdir(parents=True)
    gx = np.arange(9) * 2.
    dt = 1 / 128
    np.savez(tmp_path / "wd_config.npz", gx=gx, sx=[8.], topoDmC=gx, topoSmC=[8.],
             vmin=150, vmax=250, df=1., dt=dt, fmin=5., fmax=25.,
             ng=9, ns=1, dg=2, M=5, w=4, offsetMax=8, timeSeq=np.arange(64) * dt)
    flow = WdInversion(workdir=str(tmp_path), path_observed_dispersion=str(field.parent))
    flow.solver = Specfem2Dwd(workdir=str(tmp_path))
    flow.solver._source_names = ["001"]
    flow.offset = 8
    flow.first_count = 0
    gather = np.random.default_rng(42).normal(size=(64, 9)).astype("f4")
    gather.T.tofile(shot / "traces/syn/Uz_file_single_d.bin")
    flow.run_dispersion_simulations(0, shot / "traces/syn", str(field / "offset8"))
    for side, delta in (("r", 2.), ("l", -3.)):
        path = field / f"offset8{side}.npy"
        np.save(path, np.load(path) + delta)
    flow.prepare_data_for_solver(_copy_function=shutil.copy2)
    residuals = tmp_path / "residuals.txt"
    adj = shot / "traces/adj"
    flow.quantify_misfit("001", save_residuals=residuals, save_adjsrcs=adj)
    np.testing.assert_array_equal(np.loadtxt(residuals), np.full(21, 4.))
    vertical = np.column_stack([np.loadtxt(p)[:, 1] for p in sorted(adj.glob("*.BXZ.adj"))])
    assert vertical.shape == gather.shape
    assert np.isfinite(vertical).all()
    assert np.any(vertical[:, :4]) and np.any(vertical[:, 5:])
    assert np.max(abs(vertical)) == 1
    assert len(list(adj.glob("*.BXX.adj"))) == 9
    np.save(shot / "disp/obs/offset8l.npy", [200.])
    with pytest.raises(ValueError, match="left"):
        flow.quantify_misfit("001", save_residuals=residuals, save_adjsrcs=adj)


def test_model_bounds(tmp_path):
    from types import SimpleNamespace
    np.savez(tmp_path / "wd_config.npz", vsmin=194., vsmax=740., vmin=155, vmax=888,
             vpmin=194. * 1.732, vpmax=740. * 1.732)
    wd = WdInversion(workdir=str(tmp_path))
    model = SimpleNamespace(parameters=["vp", "vs"], merge=lambda: None,
                            model={"vp": [np.ones(3)], "vs": [np.array([50., 300., 900.])]})
    result = wd.update_model_bound(model)
    np.testing.assert_allclose(result.model["vs"][0], [194., 300., 740.])
    np.testing.assert_allclose(result.model["vp"][0], result.model["vs"][0] * 1.732)


def test_displacement_export(tmp_path, monkeypatch):
    monkeypatch.setenv("SEISFLOWS_TASKID", "0")
    monkeypatch.chdir(tmp_path)
    solver = Specfem2Dwd(workdir=str(tmp_path))
    solver._source_names = ["001"]
    directory = Path(solver.cwd)
    (directory / "DATA").mkdir(parents=True)
    (directory / "OUTPUT_FILES").mkdir()
    shutil.copy2(ROOT / "DATA/Par_file", directory / "DATA")
    saved = tmp_path / "saved"
    exported = tmp_path / "exported"
    monkeypatch.setattr(solver, "_run_binary", lambda **kwargs: None)
    with pytest.raises(FileNotFoundError, match="Uz_file"):
        solver.forward_simulation(save_traces=str(saved))
    for suffix in ("x", "z"):
        (directory / f"OUTPUT_FILES/U{suffix}_file_single_d.bin").write_bytes(b"trace")
    solver.forward_simulation(save_traces=str(saved), export_traces=str(exported))
    for folder in (saved, exported):
        assert (folder / "Uz_file_single_d.bin").read_bytes() == b"trace"
        assert (folder / "Ux_file_single_d.bin").read_bytes() == b"trace"
