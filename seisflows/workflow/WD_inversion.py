#!/usr/bin/env python3
"""
WD (wave-equation dispersion) Inversion Workflow.

A seismic inversion workflow that uses dispersion curves (rather than
waveforms) as the observable. Dispersion curves are extracted from shot
gathers using Radon Transform, and the misfit between observed and synthetic
dispersion curves drives the model update.

This workflow inherits from the standard Inversion workflow and overrides
key methods to implement shot-based dispersion curve processing.
"""
import os
import sys
import numpy as np
from glob import glob

from seisflows import logger
from seisflows.workflow.inversion import Inversion
from seisflows.tools import msg, unix
from seisflows.tools.model import Model
from seisflows.tools.config import get_task_id
from seisflows.solver.specfem2dWd import norm_trace, GW_mute, GW_mute1
from scipy.special import softmax


WD_SCALARS = (
    "vpmax", "vpmin", "vsmax", "vsmin", "vmax", "vmin",
    "fmax", "fmin", "df", "dt", "nt", "ng", "ns", "dg", "ds",
    "M", "w", "offsetMax",
)

WD_ARRAYS = {
    "gx": "_gx",
    "sx": "_sx",
    "gz": "_gz",
    "sz": "_sz",
    "gtrace": "_gtrace",
}


class WdInversion(Inversion):
    """
    WD Inversion Workflow
    ---------------------
    Performs iterative nonlinear inversion using dispersion curve misfit
    as the objective function.
    """

    def __init__(self, vpmax=5000, vpmin=100, vsmax=3000, vsmin=100,
                 vmax=5000, vmin=100, fmax=30, fmin=1, df=1, dt=0.001,
                 ng=100, ns=20, dg=10, M=5, w=10, offsetMax=None,
                 path_observed_dispersion=None, **kwargs):
        """Instantiate WD-specific parameters"""
        self.vpmax, self.vpmin = vpmax, vpmin
        self.vsmax, self.vsmin = vsmax, vsmin
        self.vmax, self.vmin = vmax, vmin
        self.fmax, self.fmin = fmax, fmin
        self.df, self.dt = df, dt
        self.ng, self.ns = ng, ns
        self.dg, self.M = dg, M
        self.w = w
        self.offsetMax = offsetMax if offsetMax is not None else ng
        super().__init__(**kwargs)
        self.path["dispersion"] = os.path.join(self.path.workdir, "dispersion")
        self.observed_dispersion = path_observed_dispersion

        wd_config_path = os.path.join(self.path.workdir, "wd_config.npz")
        if not os.path.exists(wd_config_path):
            raise FileNotFoundError(
                f"Notebook-generated WD config not found: {wd_config_path}"
            )
        self._load_wd_config(wd_config_path)
        self._finalize_wd_config()

    def _load_wd_config(self, path):
        """Load flat notebook-generated WD parameters from wd_config.npz."""
        with np.load(path) as cfg:
            for key in WD_SCALARS:
                if key in cfg:
                    setattr(self, key, np.asarray(cfg[key]).item())

            for key, attr in WD_ARRAYS.items():
                if key in cfg:
                    setattr(self, attr, np.asarray(cfg[key], dtype=float))

            if "timeSeq" in cfg:
                self.timeSeq = np.asarray(cfg["timeSeq"], dtype=float)
            if "topoDmC" in cfg:
                self.topoDmC = np.asarray(cfg["topoDmC"], dtype=float)
            if "topoSmC" in cfg:
                self.topoSmC = np.asarray(cfg["topoSmC"], dtype=float)
            if "topography_x" in cfg:
                self.topography_x = np.asarray(cfg["topography_x"],
                                               dtype=float)
            if "topography_z" in cfg:
                self.topography_z = np.asarray(cfg["topography_z"],
                                               dtype=float)
            if "offset_schedule" in cfg:
                self._offset_schedule = [
                    int(x) for x in np.asarray(cfg["offset_schedule"]).ravel()
                ]
            if "offset_distance_schedule" in cfg:
                self._offset_distance_schedule = [
                    float(x) for x in
                    np.asarray(cfg["offset_distance_schedule"]).ravel()
                ]

    def _finalize_wd_config(self):
        """Create derived WD arrays after wd_config loading."""
        self.vmin, self.vmax = int(self.vmin), int(self.vmax)
        self.ng, self.ns = int(self.ng), int(self.ns)
        self.M, self.w = int(self.M), int(self.w)
        self.offsetMax = int(self.offsetMax)
        self.dg = float(self.dg)
        self.df, self.dt = float(self.df), float(self.dt)
        self.fmin, self.fmax = float(self.fmin), float(self.fmax)

        if not hasattr(self, "_gx"):
            self._gx = np.arange(0, self.dg * self.ng, self.dg)
        else:
            self.ng = len(self._gx)
        if not hasattr(self, "_sx"):
            self._sx = np.arange(0, self.dg * self.M * self.ns,
                                 self.dg * self.M)
        else:
            self.ns = len(self._sx)
        if not hasattr(self, "topoDmC"):
            self.topoDmC = np.arange(0, self.dg * self.ng, self.dg)
        if not hasattr(self, "topoSmC"):
            if hasattr(self, "topography_x") and hasattr(self, "topography_z"):
                distance = np.insert(
                    np.cumsum(np.sqrt(np.diff(self.topography_x) ** 2 +
                                      np.diff(self.topography_z) ** 2)),
                    0, 0.0)
                self.topoSmC = np.interp(self._sx, self.topography_x,
                                         distance)
            else:
                self.topoSmC = self._sx.copy()
        if not hasattr(self, "timeSeq"):
            self.timeSeq = np.arange(0, 1, self.dt)

        if hasattr(self, "_gz") and hasattr(self, "_sz"):
            self._receiver_coord = np.column_stack([self._gx, self._gz])
            self._source_coord = np.column_stack([self._sx, self._sz])
        else:
            self._receiver_coord = self._gx
            self._source_coord = self._sx
        if hasattr(self, "topoDmC") and hasattr(self, "topoSmC"):
            self._receiver_rt_coord = self.topoDmC
            self._source_rt_coord = self.topoSmC
        else:
            self._receiver_rt_coord = self._receiver_coord
            self._source_rt_coord = self._source_coord

        # Use the same inclusive FFT bins as RTcoord, including fractional df.
        self._freq = self.df * np.arange(round(self.fmin / self.df),
                                         round(self.fmax / self.df) + 1)
        self._Velocity = np.arange(self.vmin, self.vmax + 1, 1)
        self._npair = len(self._freq)
        self._np1 = len(self._Velocity)
        if not hasattr(self, "_offset_schedule"):
            self._offset_schedule = list(
                range(min(self.offsetMax, self.ng), 4, -4)
            )
        if hasattr(self, "_offset_distance_schedule"):
            if len(self._offset_distance_schedule) != len(self._offset_schedule):
                raise ValueError("offset_distance_schedule must match "
                                 "offset_schedule length")
            self._offset_distance = {
                offset: distance for offset, distance in
                zip(self._offset_schedule, self._offset_distance_schedule)
            }
        elif max(self._offset_schedule) <= self.ng:
            self._offset_distance = {
                offset: float(offset * self.dg)
                for offset in self._offset_schedule
            }
        else:
            self._offset_distance = {
                offset: float(offset) for offset in self._offset_schedule
            }

        self._space_M = np.broadcast_to(
            np.arange(1., self._np1 + 1)[:, None], (self._np1, self._npair)
        )

    @property
    def task_list(self):
        """WD-specific task list with dispersion curve generation."""
        return [self.generate_synthetic_data_LRT,
                self.evaluate_initial_misfit,
                self.run_adjoint_simulations,
                self.postprocess_event_kernels,
                self.evaluate_gradient_from_kernels,
                self.initialize_line_search,
                self.evaluate_line_search_misfit,
                self.update_line_search,
                self.finalize_iteration
                ]

    def check(self):
        """Checks WD-specific parameters"""
        super().check()

    def setup(self):
        """Setup WD workflow, initialize dispersion directories"""
        super().setup()
        if self.generate_data:
            for source_name in self.solver.source_names:
                unix.mkdir(os.path.join(self.path.dispersion, source_name))

    def run(self):
        """Run the WD inversion with offset-decrement logic."""
        offset_schedule = self._offset_schedule
        offset_index = 0
        self.offset = offset_schedule[offset_index]
        for self.iteration in range(self.start, self.end + 1):
            logger.info(msg.mjr(f"RUNNING ITERATION {self.iteration:0>2}"))
            self.first_count = 0
            n = 0
            for func in self.task_list:
                if (func.__name__ in self._states.keys()) and (
                        self._states[func.__name__] == 1):
                    logger.info(
                        f"'{func.__name__}' has already been run, skipping")
                    continue
                else:
                    try:
                        _log_name = func.__name__.replace("_", " ").upper()
                        logger.info(msg.mnr(_log_name))
                        func()
                        n += 1
                        self._states[func.__name__] = 1
                        self.checkpoint()
                    except Exception as e:
                        self._states[func.__name__] = -1
                        self.checkpoint()
                        raise
                if self.stop_after and func.__name__ == self.stop_after:
                    logger.info(
                        msg.mjr(
                            f"STOP WORKFLOW (`stop_after`={self.stop_after})")
                    )
                    break

            self.checkpoint()
            logger.info(f"completed {n} tasks from task list")

            if self.stop_after is None:
                logger.info(
                    msg.mjr(f"COMPLETE ITERATION {self.iteration:0>2}"))
                self.iteration += 1
                logger.info(
                    f"setting current iteration to: {self.iteration}")
                self._states = {key: 0 for key in self._states}
                self.checkpoint()
            else:
                break

            if self.optimize.loop_states == "FAIL":
                offset_index += 1
                if offset_index >= len(offset_schedule):
                    break
                self.offset = offset_schedule[offset_index]
                logger.info(
                    f"#######################current offset: {self.offset}")

    def checkpoint(self):
        """Add iteration tracking to state file"""
        super().checkpoint()

    def generate_synthetic_data_LRT(self, **kwargs):
        """Generate synthetic dispersion data for all offsets."""
        super().generate_synthetic_data(**kwargs)
        if self.iteration == 1 and self.generate_data:
            # Cap offset to actual receiver count to avoid redundant computation
            eff_max = self._offset_schedule[0]
            for offset in self._offset_schedule:
                self.offset = offset
                self.generate_dispersion_curve(**kwargs)
            self.offset = eff_max

    def evaluate_objective_function(self, save_residuals=False,
                                    components=None, **kwargs):
        """
        WD-specific objective function evaluation using dispersion curve misfit.
        Overrides the standard preprocess-based misfit quantification.
        """
        iteration = kwargs.get("iteration", 1)
        step_count = kwargs.get("step_count", 0)
        save_adjsrcs = kwargs.get("save_adjsrcs",
                                  os.path.join(self.solver.cwd, "traces",
                                               "adj"))

        if save_residuals:
            assert ("{src}" in save_residuals), (
                "objective function evaluation requires string formatter {} "
                f"in `save_residuals`: {save_residuals}"
            )
            save_residuals = save_residuals.format(
                src=self.solver.source_name)

        if self.export_residuals:
            export_residuals = os.path.join(self.path.output, "residuals")
        else:
            export_residuals = False

        logger.debug(f"quantifying WD misfit for "
                     f"{self.solver.source_name}")

        self.quantify_misfit(
            source_name=self.solver.source_name, components=components,
            save_adjsrcs=save_adjsrcs, save_residuals=save_residuals,
            export_residuals=export_residuals,
            iteration=iteration, step_count=step_count
        )

    def evaluate_initial_misfit(self, **kwargs):
        """Override to skip preprocess setup for WD workflow."""
        super().evaluate_initial_misfit(**kwargs)

    def prepare_data_for_solver(self, _src=None, _copy_function=unix.ln,
                                **kwargs):
        """Prepare dispersion observation data for solver."""
        dst = os.path.join(self.solver.cwd, "disp", "obs", "")

        if glob(os.path.join(dst, "*.npy")):
            logger.warning(f"data already found in "
                           f"{self.solver.source_name}/disp/obs/*, "
                           f"skipping data preparation")
            return

        logger.info(f"preparing observation dispersion curve for source "
                    f"{self.solver.source_name}")
        root = self.observed_dispersion or self.path.dispersion
        src = _src or os.path.join(root, self.solver.source_name, "offset*.npy")
        logger.debug(f"looking for data in: '{src}'")

        if not glob(src):
            logger.critical(msg.cli(
                f"{self.solver.source_name} found no `obs` data with "
                f"wildcard: '{src}'. Please check `path_observed_dispersion` or manually "
                f"import data and re-submit", border="=",
                header="data import error")
            )
            sys.exit(-1)

        for src_ in glob(src):
            _copy_function(src_, dst)

    def run_forward_simulations(self, **kwargs):
        """Run forward simulations, same as base class."""
        super().run_forward_simulations(**kwargs)

    def _run_adjoint_simulation_single(self, save_kernels=None,
                                       export_kernels=None, **kwargs):
        """
        Override to also save Hessian kernels alongside standard kernels.
        """
        super()._run_adjoint_simulation_single(save_kernels=save_kernels,
                                               export_kernels=export_kernels,
                                               **kwargs)
        save_kernels = os.path.join(self.path.eval_grad, "kernels",
                                    self.solver.source_name, "")
        for par in ['Hessian1', 'Hessian2']:
            kernel_files = glob(
                self.solver.model_wildcard(par=par, kernel=True))
            if kernel_files:
                unix.mv(src=kernel_files, dst=save_kernels)

    def postprocess_event_kernels(self):
        """
        Combine event kernels with Hessian preconditioning and smoothing.
        """

        def combine_event_kernels(**kwargs):
            input_paths = [os.path.join(self.path.eval_grad, "kernels", src)
                           for src in self.solver.source_names]
            logger.info("combining event kernels into single misfit kernel")
            parameters = [f"{par}_kernel" for par in
                          self.solver._parameters + ['Hessian1', 'Hessian2']]
            self.solver.combine(
                input_paths=input_paths,
                output_path=os.path.join(self.path.eval_grad, "misfit_kernel"),
                parameters=parameters
            )

        def smooth_misfit_kernel(**kwargs):
            if self.solver.smooth_h > 0. or self.solver.smooth_v > 0.:
                logger.info(
                    f"smoothing misfit kernel: "
                    f"H={self.solver.smooth_h}; V={self.solver.smooth_v}")
                parameters = self.solver._parameters + ['Hessian1', 'Hessian2']
                unix.mv(
                    src=os.path.join(self.path.eval_grad, "misfit_kernel"),
                    dst=os.path.join(self.path.eval_grad, "mk_nosmooth")
                )
                self.solver.smooth(
                    input_path=os.path.join(self.path.eval_grad, "mk_nosmooth"),
                    output_path=os.path.join(self.path.eval_grad,
                                             "misfit_kernel"),
                    parameters=parameters
                )

        def update_with_hessian(**kwargs):
            misfit_kernel_path = os.path.join(self.path.eval_grad,
                                              "misfit_kernel")
            gradient = Model(path=misfit_kernel_path,
                             parameters=['vp_kernel', 'vs_kernel',
                                         'Hessian1_kernel',
                                         'Hessian2_kernel'])
            for i_model in range(len(gradient.model['vp_kernel'])):
                gradient.model['vp_kernel'][i_model] = \
                    gradient.model['vp_kernel'][i_model] * 0
                gradient.model['vs_kernel'][i_model] = \
                    gradient.model['vs_kernel'][i_model] / \
                    gradient.model['Hessian1_kernel'][i_model]
            gradient.merge()
            gradient.write(path=misfit_kernel_path)

        tags = ["misfit_kernel", "mk_nosmooth"]
        for tag in tags:
            scratch_path = os.path.join(self.path.eval_grad, tag)
            if os.path.exists(scratch_path):
                import shutil
                shutil.rmtree(scratch_path)

        self.system.run([combine_event_kernels, smooth_misfit_kernel,
                         update_with_hessian], single=True,
                        tasktime=self.system.tasktime * 2)

    def evaluate_gradient_from_kernels(self):
        """
        Override to convert kernel to gradient and expose to optimization.
        """
        super().evaluate_gradient_from_kernels()

    def initialize_line_search(self):
        """
        Initialize line search with model bounds enforcement.
        """
        self.first_count = self.first_count + 1
        self.optimize.initialize_search()

        alpha, _ = self.optimize.calculate_step_length()
        m_try = self.optimize.compute_trial_model(alpha=alpha)
        m_try = self.update_model_bound(m_try)

        self.optimize.save_vector(name="m_try", m=m_try)
        self.optimize.save_vector(name="alpha", m=alpha)
        self.optimize.checkpoint()

        _path_m_try = os.path.join(self.path.eval_func, "model")
        m_try.write(path=_path_m_try)

    def evaluate_line_search_misfit(self):
        """
        Evaluate line search misfit f_try by running forward simulations
        through the trial model m_try.
        """
        logger.info(msg.sub(f"LINE SEARCH STEP COUNT "
                            f"{self.optimize.step_count:0>2}"))

        logger.info(f"`m_try` model parameters for line search evaluation:")
        self.solver.check_model_values(path=os.path.join(self.path.eval_func,
                                                         "model"))

        self.system.run(
            [self.run_forward_simulations,
             self.evaluate_objective_function],
            path_model=os.path.join(self.path.eval_func, "model"),
            save_residuals=os.path.join(
                self.path.eval_func, "residuals",
                f"residuals_{{src}}_{self.evaluation}.txt")
        )

        residuals_files = glob(os.path.join(
            self.path.eval_func, "residuals",
            f"residuals_*_{self.evaluation}.txt")
        )
        assert residuals_files, (
            f"No residuals files found for evaluation {self.evaluation} "
            f"Please check preprocessing log files."
        )
        self.sum_residuals(residuals_files, save_to="f_try")

    def update_line_search(self):
        """
        WD-specific line search update with best model selection and
        offset decrement.
        """
        self.optimize.update_search()
        alpha, status = self.optimize.calculate_step_length()
        m_try = self.optimize.compute_trial_model(alpha=alpha)
        m_try = self.update_model_bound(m_try)

        if alpha is not None:
            self.optimize.save_vector("alpha", alpha)
        if m_try is not None:
            self.optimize.save_vector("m_try", m_try)

        if status.upper() == "PASS":
            logger.info(
                "Select the best model in the iterative process as m_try")
            _path_m_try = os.path.join(self.path.eval_func, "model")
            x, f = self.optimize.get_search_history()
            best_model = np.argmin(f)
            m_try = self.optimize.compute_trial_model(alpha=x[best_model])
            m_try = self.update_model_bound(m_try)
            m_try.write(path=_path_m_try)
            self.optimize.save_vector("m_try", m_try)
            logger.info("trial step successful. finalizing line search")
            self.optimize.finalize_search()
            self.optimize.checkpoint()
            if (f[0] - f[best_model]) / f[0] < 0.01:
                self.optimize.loop_states = "FAIL"
            return
        elif status.upper() == "TRY":
            logger.info(
                "trial step unsuccessful. re-attempting line search")
            _path_m_try = os.path.join(self.path.eval_func, "model")
            m_try.write(path=_path_m_try)
            self._states["evaluate_line_search_misfit"] = 0
            self.optimize.checkpoint()
            self.evaluate_line_search_misfit()
            self.update_line_search()
        elif status.upper() == "FAIL":
            self.optimize.loop_states = status.upper()
            return

    def finalize_iteration(self):
        """Finalize with model bounds enforcement."""
        m_new = self.optimize.load_vector("m_new")
        m_new = self.update_model_bound(m_new)
        self.optimize.save_vector("m_new", m_new)
        logger.info(f"Force update of model max and min bounds")

        super().finalize_iteration()

    def update_model_bound(self, model):
        """Enforce VP/VS bounds on model parameters."""
        if model is None:
            return model
        for i_model in range(len(model.model['vp'])):
            for parameter in model.parameters:
                if parameter == "vp":
                    v_max = self.vpmax
                    v_min = self.vpmin
                elif parameter == "vs":
                    v_max = self.vsmax
                    v_min = self.vsmin
                model.model[parameter][i_model] = np.where(
                    model.model[parameter][i_model] > v_max, v_max,
                    model.model[parameter][i_model])
                model.model[parameter][i_model] = np.where(
                    model.model[parameter][i_model] < v_min, v_min,
                    model.model[parameter][i_model])
            model.model['vp'][i_model] = 1.732 * model.model['vs'][i_model]
        model.merge()
        logger.debug(f"Force update of model max and min bounds")
        return model

    def generate_dispersion_curve(self, **kwargs):
        """Parallel generation of dispersion curves for synthetic data."""
        self.system.run([self._generate_dispersion_curve_single], **kwargs)

    def _generate_dispersion_curve_single(self, _copy_function=unix.ln,
                                          **kwargs):
        """Generate dispersion curve for a single shot."""
        save_disp = os.path.join(self.path.dispersion,
                                 self.solver.source_name,
                                 'offset' + str(self.offset))
        path_shot = os.path.join(self.path.data, self.solver.source_name)
        i_shot = get_task_id()
        self.run_dispersion_simulations(i_shot, path_shot, save_disp=save_disp)

        src = save_disp + "[rl].npy"
        dst = os.path.join(self.solver.cwd, "disp", "obs")
        for src_ in glob(src):
            _copy_function(src_, dst)

    def run_dispersion_simulations(self, i_shot, path_shot, save_disp=None,
                                   **kwargs):
        """Run dispersion analysis for a single shot gather."""
        seismo_v = norm_trace(
            self.solver.read_shot(path_shot, ascii=0, ng=self.ng))

        if save_disp is None:
            save_disp = os.path.join(self.solver.cwd, "disp", "syn",
                                     'offset' + str(self.offset))
        mlr = 0
        mll = 0
        cr_pre_r = np.array([0])
        cr_pre_l = np.array([0])
        offset_distance = self._offset_distance[self.offset]
        source_coord = self._source_rt_coord[i_shot]

        mlr, save_r = self.solver.RTcoord(
            seismo_v, self.df, self.dt, self.vmin, self.vmax, self.fmin,
            self.fmax, offset_distance, self._receiver_rt_coord,
            source_coord, side="right")
        if save_r["uxtposr"].size:
            cr_pre_r = self.solver.extractDispCurve2(mlr, self.vmin)
        save_disp1 = save_disp + 'r'
        np.save(save_disp1, cr_pre_r)

        mll, save_l = self.solver.RTcoord(
            seismo_v, self.df, self.dt, self.vmin, self.vmax, self.fmin,
            self.fmax, offset_distance, self._receiver_rt_coord,
            source_coord, side="left")
        if save_l["uxtposl"].size:
            cr_pre_l = self.solver.extractDispCurve2(mll, self.vmin)
        save_disp1 = save_disp + 'l'
        np.save(save_disp1, cr_pre_l)

    def quantify_misfit(self, source_name=None, save_residuals=None,
                        export_residuals=None, save_adjsrcs=None,
                        components=None, **kwargs):
        """WD-specific misfit quantification using dispersion curves."""
        path_pre = os.path.join(self.solver.path.scratch, source_name,
                                "disp", "syn", 'offset' + str(self.offset))
        path_obs = os.path.join(self.solver.path.scratch, source_name,
                                "disp", "obs", 'offset' + str(self.offset))

        i_shot = get_task_id()
        path_shot = os.path.join(self.solver.path.scratch, source_name,
                                 "traces", "syn")
        seismo_v = norm_trace(
            self.solver.read_shot(path_shot, ascii=0, ng=self.ng))
        [nt, ng] = np.shape(seismo_v)
        mlr = 0
        mll = 0
        cr_pre_r = np.array([0])
        cr_pre_l = np.array([0])
        saveForBackwardr = np.array([0])
        saveForBackwardl = np.array([0])
        offset_distance = self._offset_distance[self.offset]
        source_coord = self._source_rt_coord[i_shot]

        mlr, saveForBackwardr = self.solver.RTcoord(
            seismo_v, self.df, self.dt, self.vmin, self.vmax, self.fmin,
            self.fmax, offset_distance, self._receiver_rt_coord,
            source_coord, side="right")
        if saveForBackwardr["uxtposr"].size:
            cr_pre_r = self.solver.extractDispCurve2(mlr, self.vmin)
        save_disp1 = path_pre + 'r'
        np.save(save_disp1, cr_pre_r)

        mll, saveForBackwardl = self.solver.RTcoord(
            seismo_v, self.df, self.dt, self.vmin, self.vmax, self.fmin,
            self.fmax, offset_distance, self._receiver_rt_coord,
            source_coord, side="left")
        if saveForBackwardl["uxtposl"].size:
            cr_pre_l = self.solver.extractDispCurve2(mll, self.vmin)
        save_disp1 = path_pre + 'l'
        np.save(save_disp1, cr_pre_l)

        cr_obs_r = np.load(path_obs + 'r.npy')
        cr_obs_l = np.load(path_obs + 'l.npy')
        for side, obs, pre in [("right", cr_obs_r, cr_pre_r), ("left", cr_obs_l, cr_pre_l)]:
            if obs.shape != pre.shape or not np.isfinite(obs).all():
                raise ValueError(f"{source_name} {side}: expected a finite dispersion "
                                 f"curve with shape {pre.shape}, got {obs.shape}")
        grad_outputr = cr_pre_r - cr_obs_r
        grad_outputl = cr_pre_l - cr_obs_l
        # Preserve the reference example's convention. The line search
        # scores right-side picks only. SWDgrad_1 below uses both sides.
        residuals = (grad_outputr ** 2).tolist()

        if i_shot <= self.ns - np.round(self.w / self.M):
            if save_residuals:
                with open(save_residuals, "w") as f:
                    for residual in residuals:
                        f.write(f"{residual:.2E}\n")
            if export_residuals:
                unix.mkdir(export_residuals)
                unix.cp(src=save_residuals, dst=export_residuals)

        logger.info(f"FINISH QUANTIFY MISFIT: {source_name}")

        if self.first_count == 0:
            a_data_res = self.SWDgrad_1(
                i_shot, self._space_M, nt, ng, grad_outputr, grad_outputl,
                saveForBackwardr, saveForBackwardl, SoftArgNorm=1e+4)

            # Guard against NaN in adjoint sources
            a_data_res = np.nan_to_num(a_data_res, nan=0.0, posinf=0.0, neginf=0.0)

            OutAdjointprefix = "AA"
            for i in range(ng):
                section = f"S{i + 1:04d}"
                adjsrc = np.zeros((nt, 2))
                adjsrc[:, 0] = self.timeSeq
                if save_adjsrcs:
                    OutAdjointFilename = f"{OutAdjointprefix}.{section}.BXX.adj"
                    fullPathAdj = os.path.join(save_adjsrcs,
                                               OutAdjointFilename)
                    adjsrc[:, 1] = a_data_res[:, i] * 0
                    np.savetxt(fullPathAdj, adjsrc,
                               fmt='%1.7E     %1.7E', delimiter='\n')
                    OutAdjointFilename = f"{OutAdjointprefix}.{section}.BXZ.adj"
                    fullPathAdj = os.path.join(save_adjsrcs,
                                               OutAdjointFilename)
                    adjsrc[:, 1] = a_data_res[:, i]
                    np.savetxt(fullPathAdj, adjsrc,
                               fmt='%1.7E     %1.7E', delimiter='\n')

    def SWDgrad_1(self, i_shot, space_M, nt, ng, grad_outputr, grad_outputl,
                  saveForBackwardr, saveForBackwardl, SoftArgNorm=1e+4):
        """Compute WD gradient from dispersion curve residuals."""
        a_data_res = np.zeros((nt, ng))
        if isinstance(saveForBackwardr, dict) and saveForBackwardr["uxtposr"].size:
            ll0 = saveForBackwardr['ll0']
            lf = saveForBackwardr['lf']
            nf = saveForBackwardr['nf']
            ccn = saveForBackwardr['ccn']
            uxtposr = saveForBackwardr['uxtposr']
            offsetr = np.size(uxtposr)
            mlr = saveForBackwardr['mlr']
            mlr = (mlr) ** (1 / 40)
            mmr = saveForBackwardr['mm']
            ml_Nr = softmax(mlr * SoftArgNorm, axis=0)
            gradmlr = np.zeros_like(ml_Nr)
            abs_mmr = np.abs(mmr)
            for i in range(self._npair):
                test = ml_Nr[:, i] * space_M[:, i] - np.sum(
                    (space_M[:, i] * ml_Nr[:, i]) * ml_Nr[:, i].reshape(-1, 1),
                    axis=1)
                gradmlr[:, i] = test * 2 * (grad_outputr[i]) * 1
            gradmmr = np.divide(mmr, abs_mmr,
                                out=np.zeros_like(mmr), where=abs_mmr != 0)
            gradmmr = gradmmr * gradmlr
            graddr = np.zeros((offsetr, ccn))
            for luoj in range(lf - 1, nf):
                temps = np.dot(np.exp(ll0 * (luoj)).conj().T,
                               gradmmr[:, luoj - lf + 1])
                graddr[:, luoj] = temps.real

            graduxtr = np.real(np.fft.ifft(graddr, ccn, 1))
            graduxtr = graduxtr[:, :nt]
            a_data_res[:, uxtposr] = graduxtr.T

        if isinstance(saveForBackwardl, dict) and saveForBackwardl["uxtposl"].size:
            ll0 = saveForBackwardl['ll0']
            lf = saveForBackwardl['lf']
            nf = saveForBackwardl['nf']
            ccn = saveForBackwardl['ccn']
            uxtposl = saveForBackwardl['uxtposl']
            offsetl = np.size(uxtposl)
            mll = saveForBackwardl['mll']
            mll = (mll) ** (1 / 40)
            mml = saveForBackwardl['mm']
            ml_Nl = softmax(mll * SoftArgNorm, axis=0)
            gradmll = np.zeros_like(ml_Nl)
            abs_mml = np.abs(mml)
            for i in range(self._npair):
                test = ml_Nl[:, i] * space_M[:, i] - np.sum(
                    (space_M[:, i] * ml_Nl[:, i]) * ml_Nl[:, i].reshape(-1, 1),
                    axis=1)
                gradmll[:, i] = test * 2 * (grad_outputl[i]) * 1
            gradmml = np.divide(mml, abs_mml,
                                out=np.zeros_like(mml), where=abs_mml != 0)
            gradmml = gradmml * gradmll
            graddl = np.zeros((offsetl, ccn))
            for luoj in range(lf - 1, nf):
                temps = np.dot(np.exp(ll0 * (luoj)).conj().T,
                               gradmml[:, luoj - lf + 1])
                graddl[:, luoj] = temps.real

            graduxtl = np.real(np.fft.ifft(graddl, ccn, 1))
            graduxtl = graduxtl[:, :nt]
            if isinstance(saveForBackwardr, dict):
                uxtposr = saveForBackwardr.get("uxtposr", np.array([]))
                keep = ~np.isin(uxtposl, uxtposr)
                a_data_res[:, uxtposl[keep]] = graduxtl[keep, :].T
            else:
                a_data_res[:, uxtposl] = graduxtl.T
        denom = np.max(np.abs(a_data_res))
        if denom > 0:
            a_data_res = a_data_res / denom
        a_data_res = np.nan_to_num(a_data_res, nan=0.0, posinf=0.0, neginf=0.0)
        return a_data_res
