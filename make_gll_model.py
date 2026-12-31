#!/usr/bin/env python3
"""Build SPECFEM2D GLL binary models from physical-coordinate arrays.

Bypasses TOMOGRAPHY_FILE -> Fortran interpolation by writing
proc*_vp.bin / proc*_vs.bin / proc*_rho.bin directly on the GLL mesh.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from scipy.io import loadmat

from seisflows.tools.specfem import read_fortran_binary, setpar, write_fortran_binary


ROOT = Path(__file__).resolve().parent
DEFAULT_WORKDIR = ROOT / "specfem2d_workdir"
DEFAULT_MESH_WORKDIR = ROOT / "specfem2d_workdir_gll_direct"


def layered_demo_models():
    """Return a small layered demo true/init model on a depth-x grid."""
    nz = 35
    nx = 96
    vs_true = np.zeros((nz, nx), dtype=float)
    vs_true[:5, :] = 270.0
    vs_true[5:15, :] = 330.0
    vs_true[15:20, :] = 330.0
    vs_true[20:35, :] = 540.0

    depth_values = np.linspace(270.0, 540.0, nz)
    vs_init = np.tile(depth_values[:, np.newaxis], (1, nx))
    return vs_true, vs_init


def density_from_vp(vp):
    return 310.0 * np.asarray(vp, dtype=float) ** 0.25


def load_array_file(path: Path, key: str | None):
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path)
    if suffix == ".npz":
        data = np.load(path)
        if key is None:
            keys = list(data.keys())
            if len(keys) != 1:
                raise ValueError(f"{path} has keys {keys}; specify the array key")
            key = keys[0]
        return data[key]
    if suffix == ".mat":
        data = loadmat(path)
        if key is None:
            keys = [k for k, v in data.items() if not k.startswith("__") and np.ndim(v) == 2]
            if len(keys) != 1:
                raise ValueError(f"{path} has 2-D keys {keys}; specify the array key")
            key = keys[0]
        return data[key]
    raise ValueError(f"unsupported model file type: {path}")


def orient_depth_x(arr, order: str):
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"model array must be 2-D, got shape {arr.shape}")
    if order == "depth-x":
        return arr
    if order == "x-depth":
        return arr.T
    if order == "auto":
        # For automatic detection, assume the smaller axis is depth.
        return arr if arr.shape[0] <= arr.shape[1] else arr.T
    raise ValueError(f"unknown array order: {order}")


def build_interpolator(values_depth_x, dx, dz, x0, depth0):
    nz, nx = values_depth_x.shape
    depth = depth0 + np.arange(nz, dtype=float) * dz
    x = x0 + np.arange(nx, dtype=float) * dx
    return RegularGridInterpolator(
        (depth, x), values_depth_x, method="linear", bounds_error=False, fill_value=None
    )


def values_on_gll(values_depth_x, x_gll, z_gll, dx, dz, x0, depth0, z_top=None):
    if z_top is None:
        z_top = float(np.nanmax(z_gll))
    depth_gll = z_top - z_gll
    interp = build_interpolator(values_depth_x, dx=dx, dz=dz, x0=x0, depth0=depth0)
    return interp(np.column_stack([depth_gll, x_gll])).astype(np.float32)


def copy_template(template: Path, outdir: Path, force: bool):
    if outdir.exists():
        if not force:
            raise FileExistsError(f"{outdir} exists; pass --force to overwrite it")
        shutil.rmtree(outdir)
    shutil.copytree(template, outdir)


def proc_ids(model_dir: Path):
    files = sorted(model_dir.glob("proc*_x.bin"))
    if not files:
        raise FileNotFoundError(f"no proc*_x.bin files found in {model_dir}")
    ids = []
    for f in files:
        name = f.name
        ids.append(name[len("proc") : len("proc") + 6])
    return ids


def replace_first_region(par_file: Path, nx_elem: int, nz_elem: int):
    lines = par_file.read_text(encoding="utf-8").splitlines(True)
    region_line = f"1 {nx_elem}  1 {nz_elem} 1                                    # solid\n"
    found = False
    for idx, line in enumerate(lines):
        if line.startswith("nbregions"):
            lines[idx] = "nbregions                       = 1\n"
        if "format of each line" in line:
            lines[idx + 1] = region_line
            # blank out any remaining region lines
            for j in range(idx + 2, len(lines)):
                stripped = lines[j].strip()
                if stripped and not stripped.startswith("#"):
                    lines[j] = "\n"
                elif stripped.startswith("#"):
                    break
            found = True
            break
    if not found:
        raise RuntimeError(f"could not find region table in {par_file}")
    par_file.write_text("".join(lines), encoding="utf-8")


def replace_first_material(par_file: Path, rho: float = 1960.0, vp: float = 1600.0, vs: float = 800.0):
    lines = par_file.read_text(encoding="utf-8").splitlines(True)
    material = f"1 1 {rho:.8g}d0 {vp:.8g}d0 {vs:.8g}d0 0 0 9999 9999 0 0 0 0 0 0\n"

    # locate nbmodels and replace the first material line after it
    for idx, line in enumerate(lines):
        if line.startswith("nbmodels"):
            lines[idx] = "nbmodels                        = 1\n"
            for j in range(idx + 1, len(lines)):
                stripped = lines[j].strip()
                # material line: "N 1 rho vp vs ..." with d0 suffix
                if stripped and not stripped.startswith("#") and "d0" in stripped:
                    lines[j] = material
                    par_file.write_text("".join(lines), encoding="utf-8")
                    return
            raise RuntimeError(f"no material line found after nbmodels in {par_file}")

    # fallback: old-style inline material (legacy Par_file format)
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and ("1960" in stripped or "solid from tomo file" in stripped):
            lines[idx] = material
            par_file.write_text("".join(lines), encoding="utf-8")
            return
    raise RuntimeError(f"could not find material table in {par_file}")


def fortran_float(value: float):
    return f"{float(value):.12g}d0"


def topography_points(ztop, x0: float, xmax: float, dx: float | None = None):
    """Return topography as (x, z) arrays.

    ztop can be a scalar, a 1-D z array sampled uniformly from x0 to xmax, or
    an (N, 2) array of explicit x/z points.
    """
    ztop = np.asarray(ztop, dtype=float)
    if ztop.ndim == 0 or ztop.size == 1:
        if dx is None:
            xs = np.array([x0, xmax], dtype=float)
        else:
            n_topo = int(round((xmax - x0) / dx)) + 1
            xs = np.linspace(x0, xmax, n_topo)
        zs = np.full_like(xs, float(np.ravel(ztop)[0]), dtype=float)
        return xs, zs
    if ztop.ndim == 2 and ztop.shape[1] == 2:
        xs = ztop[:, 0].astype(float)
        zs = ztop[:, 1].astype(float)
        if np.any(np.diff(xs) <= 0):
            raise ValueError("topography x coordinates must be strictly increasing")
        if xs[0] > x0 or xs[-1] < xmax:
            raise ValueError("topography points must cover the full model x range")
        return xs, zs
    if ztop.ndim == 1:
        xs = np.linspace(x0, xmax, len(ztop))
        return xs, ztop.astype(float)
    raise ValueError("ztop must be scalar, a 1-D z array, or an (N, 2) x/z array")


def write_interfaces(path: Path, x0: float, xmax: float, ztop, nz_elem: int):
    """Write interfaces.dat. ztop can be scalar, z array, or explicit x/z points."""
    xs, ztop = topography_points(ztop, x0=x0, xmax=xmax)
    with path.open("w", encoding="utf-8") as f:
        f.write("# number of interfaces\n2\n")
        f.write("# for each interface below, we give the number of points and then x,z for each point\n")
        f.write("# interface number 1 (bottom of the mesh)\n2\n")
        f.write(f"{x0} 0\n{xmax} 0\n")
        f.write(f"# interface number 2 (top)\n{len(xs)}\n")
        for x, z in zip(xs, ztop):
            f.write(f"{x} {z}\n")
        f.write(f"# for each layer, we give the number of spectral elements in the vertical direction\n# layer number\n{nz_elem}\n")


def source_name(i: int):
    return f"SOURCE_{i:03d}"


def write_source_file(path: Path, template: Path | None, x: float, z: float, f0: float):
    if template and template.exists():
        shutil.copy2(template, path)
    else:
        path.write_text(
            "source_surf                     = .true.\n"
            f"xs                              = {x}\n"
            f"zs                              = {z}\n"
            "source_type                     = 1\n"
            "time_function_type              = 1\n"
            "name_of_source_file             = YYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYY\n"
            "burst_band_width                = 0.d0\n"
            f"f0                              = {f0}\n"
            "tshift                          = 0.0d0\n"
            "anglesource                     = 0.d0\n"
            "Mxx                             = 1.d0\n"
            "Mzz                             = 1.d0\n"
            "Mxz                             = 0.d0\n"
            "factor                          = 1.d10\n"
            "vx                              = 0.d0\n"
            "vz                              = 0.d0\n",
            encoding="utf-8",
        )
    setpar("xs", x, file=str(path))
    setpar("zs", z, file=str(path))
    setpar("f0", f0, file=str(path))


def run_specfem_binary(workdir: Path, executable: str, log_name: str, nproc: int):
    log_path = workdir / "OUTPUT_FILES" / log_name
    if int(nproc) == 1:
        cmd = [str(workdir / "bin" / executable)]
    else:
        cmd = ["mpirun", "-n", str(nproc), str(workdir / "bin" / executable)]
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=str(workdir), stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def create_mesh_and_get_dt(
    nz, nx, dx, dz, xmax, ztop,
    vmin, vmax,
    dg=2, ds=6, f0=35,
    nx_elem=None, nz_elem=None,
    workdir=None, specfem_source=None,
    nproc=1, vp_vs_ratio=1.732,
    receiver_x=None, source_x=None,
    dt_override=None, nt_override=None,
    force=False,
):
    """Create SPECFEM mesh with a placeholder linear-gradient model and return
    template directories + recommended dt from solver_log.txt.

    ztop: scalar (flat), 1-D z array, or (N, 2) explicit x/z topography.
    """
    if workdir is None:
        workdir = ROOT / "specfem2d_workdir_gll_direct"
    workdir = Path(workdir)
    if workdir.exists():
        if not force:
            raise FileExistsError(f"{workdir} exists; pass force=True to overwrite")
        shutil.rmtree(workdir)

    if specfem_source is None:
        specfem_source = os.environ.get("SPECFEM2D_ROOT", ROOT / "specfem2d")
    specfem_source = Path(specfem_source).resolve()
    specfem_bin = specfem_source / "bin"
    if not specfem_bin.exists():
        raise FileNotFoundError(f"SPECFEM bin directory not found: {specfem_bin}")

    if nx_elem is None:
        nx_elem = nx
    if nz_elem is None:
        nz_elem = max(nz // 2, 5)

    # --- placeholder model: linear vertical gradient with inversion velocity bounds ---
    x0 = 0.0
    vs_placeholder = np.linspace(vmin, vmax, nz)[:, None] * np.ones((1, nx))
    vp_placeholder = vs_placeholder * vp_vs_ratio
    rho_placeholder = density_from_vp(vp_placeholder)

    # --- workdir structure ---
    data_dir = workdir / "DATA"
    output_dir = workdir / "OUTPUT_FILES"
    data_dir.mkdir(parents=True)
    output_dir.mkdir()
    (workdir / "bin").mkdir()
    for binary in ("xmeshfem2D", "xspecfem2D", "xcombine_sem", "xsmooth_sem"):
        shutil.copy2(specfem_bin / binary, workdir / "bin" / binary)

    # --- Par_file ---
    par_template = ROOT / "DATA" / "Par_file"
    shutil.copy2(par_template, data_dir / "Par_file")

    # --- interfaces ---
    write_interfaces(data_dir / "interfaces.dat", x0=x0, xmax=xmax, ztop=ztop, nz_elem=nz_elem)
    topo_x, topo_z = topography_points(ztop, x0=x0, xmax=xmax, dx=dx)
    np.save(data_dir / "interfaces.npy", np.column_stack([topo_x, topo_z]))

    # --- initial dt/nt estimate for placeholder run ---
    dz_elem = (nz * dz) / nz_elem
    dt_init = 0.3 * dz_elem / (vmax * vp_vs_ratio)
    if dt_override is not None:
        dt_init = float(dt_override)
    # Use a reasonable reference velocity (not too small, not the placeholder min)
    vs_ref = max(float(np.median(vs_placeholder)), 200.0)
    nt_init = int(xmax / vs_ref / dt_init * 1.5)
    if nt_override is not None:
        nt_init = int(nt_override)

    # --- geometry (STATIONS will be overwritten by mesher, save for later) ---
    sx = (np.asarray(source_x, dtype=float) if source_x is not None
          else np.arange(x0, xmax + 1e-9, ds, dtype=float))
    gx = (np.asarray(receiver_x, dtype=float) if receiver_x is not None
          else np.arange(x0 + dg / 2, xmax, dg, dtype=float))
    if sx.ndim != 1 or gx.ndim != 1 or sx.size == 0 or gx.size == 0:
        raise ValueError("source_x and receiver_x must be non-empty 1-D arrays")
    # interpolate ztop onto source/receiver x positions
    sz = np.interp(sx, topo_x, topo_z)
    gz = np.interp(gx, topo_x, topo_z)

    stations = data_dir / "STATIONS"
    stations.write_text("", encoding="utf-8")
    with stations.open("a", encoding="utf-8") as f:
        for i, (x, z) in enumerate(zip(gx, gz), start=1):
            f.write(f"S{i:04d}    AA            {x}           {z}       0.0         0.0\n")

    source_template = ROOT / "DATA" / "SOURCE"
    for i, (x, z) in enumerate(zip(sx, sz), start=1):
        write_source_file(data_dir / source_name(i), source_template if source_template.exists() else None, x, z, f0)

    source_link = data_dir / "SOURCE"
    if source_link.exists() or source_link.is_symlink():
        source_link.unlink()
    source_link.symlink_to("SOURCE_001")

    # --- Par_file settings ---
    par_file = data_dir / "Par_file"
    setpar("MODEL", "default", file=str(par_file))
    setpar("SAVE_MODEL", "binary", file=str(par_file))
    setpar("setup_with_binary_database", 1, file=str(par_file))
    setpar("save_ascii_kernels", ".false.", file=str(par_file))
    setpar("TOMOGRAPHY_FILE", "dummy", file=str(par_file))
    setpar("NSTEP", nt_init, file=str(par_file))
    setpar("DT", dt_init, file=str(par_file))
    setpar("NGNOD", 4, file=str(par_file))
    setpar("APPROXIMATE_HESS_KL", ".true.", file=str(par_file))
    setpar("NTSTEP_BETWEEN_OUTPUT_SEISMOS", nt_init, file=str(par_file))
    setpar("seismotype", 1, file=str(par_file))
    setpar("nreceiversets", 1, file=str(par_file))
    setpar("nrec", len(gx), file=str(par_file))
    setpar("use_existing_STATIONS", ".true.", file=str(par_file))
    setpar("interfacesfile", "./interfaces.dat", file=str(par_file))
    setpar("xmin", fortran_float(x0), file=str(par_file))
    setpar("xmax", fortran_float(xmax), file=str(par_file))
    setpar("nx", nx_elem, file=str(par_file))
    setpar("NPROC", nproc, file=str(par_file))

    template_vp = float(np.nanmax(vp_placeholder))
    template_vs = float(np.nanmax(vs_placeholder))
    template_rho = float(np.nanmax(rho_placeholder))
    replace_first_material(par_file, rho=template_rho, vp=template_vp, vs=template_vs)
    print(f"placeholder material: rho={template_rho:.1f} vp={template_vp:.1f} vs={template_vs:.1f}")
    print(f"initial dt={dt_init:.2e} nt={nt_init} (placeholder run)")
    replace_first_region(par_file, nx_elem=nx_elem, nz_elem=nz_elem)

    # --- run SPECFEM ---
    run_specfem_binary(workdir, "xmeshfem2D", "mesher_log.txt", nproc)
    run_specfem_binary(workdir, "xspecfem2D", "solver_log.txt", nproc)

    for f in data_dir.glob("*.bin"):
        shutil.move(str(f), output_dir / f.name)

    # --- extract recommended dt from solver log ---
    solver_log = output_dir / "solver_log.txt"
    dt_suggested = None
    with solver_log.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "Maximum suggested time step" in line:
                dt_suggested = float(line.strip().split()[-1])
                break
    if dt_suggested is None:
        raise RuntimeError(f"could not find 'Maximum suggested time step' in {solver_log}")

    # update dt/nt to actual values and re-run mesher+solver
    # (MODEL stays "default" to avoid mesher complaint about model change)
    dt_real = dt_suggested * 0.95
    if dt_override is not None:
        dt_real = float(dt_override)
    nt_real = int((xmax / vs_ref / dt_real + 1000) // 10 * 10 - 500)
    if nt_override is not None:
        nt_real = int(nt_override)
    setpar("DT", dt_real, file=str(par_file))
    setpar("NSTEP", nt_real, file=str(par_file))
    setpar("NTSTEP_BETWEEN_OUTPUT_SEISMOS", nt_real, file=str(par_file))

    run_specfem_binary(workdir, "xmeshfem2D", "mesher_log.txt", nproc)
    run_specfem_binary(workdir, "xspecfem2D", "solver_log.txt", nproc)
    for f in data_dir.glob("*.bin"):
        shutil.move(str(f), output_dir / f.name)

    # switch to GLL for SeisFlows (after SPECFEM runs)
    setpar("MODEL", "gll", file=str(par_file))

    # --- create template copies ---
    template_init = workdir / "OUTPUT_FILES_INIT_TEMPLATE"
    template_true = workdir / "OUTPUT_FILES_TRUE_TEMPLATE"
    shutil.copytree(output_dir, template_init)
    shutil.copytree(output_dir, template_true)
    print(f"created mesh templates:\n  {template_init}\n  {template_true}")
    print(f"suggested dt = {dt_suggested:.6e}, use dt <= {dt_suggested * 0.95:.6e}")

    return template_init, template_true, dt_suggested


def write_gll_model(template: Path, outdir: Path, vs_depth_x, vp_depth_x=None, rho_depth_x=None,
                    dx=1.0, dz=1.0, x0=0.0, depth0=0.0, vp_vs_ratio=1.732,
                    force=False):
    template = Path(template)
    outdir = Path(outdir)
    copy_template(template, outdir, force=force)

    vs_depth_x = orient_depth_x(vs_depth_x, "depth-x")
    if vp_depth_x is None:
        vp_depth_x = vs_depth_x * vp_vs_ratio
    else:
        vp_depth_x = orient_depth_x(vp_depth_x, "depth-x")
    if rho_depth_x is None:
        rho_depth_x = density_from_vp(vp_depth_x)
    else:
        rho_depth_x = orient_depth_x(rho_depth_x, "depth-x")

    summaries = []
    for pid in proc_ids(outdir):
        x_file = outdir / f"proc{pid}_x.bin"
        z_file = outdir / f"proc{pid}_z.bin"
        x_gll = read_fortran_binary(str(x_file))
        z_gll = read_fortran_binary(str(z_file))
        z_top = float(np.nanmax(z_gll))

        vs_gll = values_on_gll(vs_depth_x, x_gll, z_gll, dx, dz, x0, depth0, z_top=z_top)
        vp_gll = values_on_gll(vp_depth_x, x_gll, z_gll, dx, dz, x0, depth0, z_top=z_top)
        rho_gll = values_on_gll(rho_depth_x, x_gll, z_gll, dx, dz, x0, depth0, z_top=z_top)

        write_fortran_binary(rho_gll, str(outdir / f"proc{pid}_rho.bin"))
        write_fortran_binary(vp_gll, str(outdir / f"proc{pid}_vp.bin"))
        write_fortran_binary(vs_gll, str(outdir / f"proc{pid}_vs.bin"))
        summaries.append((pid, len(vs_gll), vs_gll.min(), vs_gll.max(), vp_gll.min(), vp_gll.max(), rho_gll.min(), rho_gll.max()))

    return summaries


def print_summary(label, outdir, summaries):
    print(f"{label}: {outdir}")
    for pid, n, vsmin, vsmax, vpmin, vpmax, rhomin, rhomax in summaries:
        print(
            f"  proc{pid}: n={n}, "
            f"vs={vsmin:.3f}/{vsmax:.3f}, "
            f"vp={vpmin:.3f}/{vpmax:.3f}, "
            f"rho={rhomin:.3f}/{rhomax:.3f}"
        )


def main():
    """CLI entry point for common presets. For custom models, use the notebook."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["layered-demo"], required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--create-mesh", action="store_true")
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--mesh-workdir", default=str(DEFAULT_MESH_WORKDIR))
    args = parser.parse_args()

    if args.preset == "layered-demo":
        vs_true, vs_init = layered_demo_models()
        nz, nx = vs_true.shape
        dx, dz = 1.0, 1.0
        xmax = (nx - 1) * dx
        ztop = nz * dz
        vsmin, vsmax = vs_true.min(), vs_true.max()
        vmin, vmax = vsmin * 0.8, vsmax * 1.2

        if args.create_mesh:
            template_init, template_true, dt_suggested = create_mesh_and_get_dt(
                nz=nz, nx=nx, dx=dx, dz=dz, xmax=xmax, ztop=ztop,
                vmin=vmin, vmax=vmax, dg=2, ds=6, f0=35,
                workdir=args.mesh_workdir, force=args.force,
            )
            print(f"Use dt = {dt_suggested * 0.95:.6e} in parameters.yaml")
        else:
            workdir = Path(args.workdir)
            template_init = workdir / "OUTPUT_FILES_INIT"
            template_true = workdir / "OUTPUT_FILES_TRUE"

        out_init = Path(args.workdir) / "OUTPUT_FILES_INIT_GLL_DIRECT"
        out_true = Path(args.workdir) / "OUTPUT_FILES_TRUE_GLL_DIRECT"

        init_summary = write_gll_model(template_init, out_init, vs_init, dx=dx, dz=dz, force=args.force)
        true_summary = write_gll_model(template_true, out_true, vs_true, dx=dx, dz=dz, force=args.force)
        print_summary("INIT", out_init, init_summary)
        print_summary("TRUE", out_true, true_summary)
        print(f"\nTo use in SeisFlows:\n  seisflows par path_model_init {out_init}\n  seisflows par path_model_true {out_true}")


if __name__ == "__main__":
    main()
