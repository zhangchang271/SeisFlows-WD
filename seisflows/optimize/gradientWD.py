#!/usr/bin/env python3
"""
WD (wave-equation dispersion) Gradient descent optimization algorithm.

Extends the SeisFlows Gradient base class, overriding the line search logic
with a WD-specific algorithm based on dispersion curve misfit comparisons.
"""
import os
import sys
import numpy as np
from glob import glob

from seisflows import logger
from seisflows.tools import msg, unix
from seisflows.tools.config import Dict
from seisflows.tools.graphics import plot_optim_stats
from seisflows.tools.math import angle
from seisflows.tools.model import Model
from seisflows.optimize.gradient import Gradient


class Gradientwd(Gradient):
    """
    WD Gradient Optimization
    ------------------------
    Gradient-based optimization with WD-specific line search logic.
    """

    def __init__(self, **kwargs):
        """Instantiate WD-specific optimization parameters"""
        super().__init__(**kwargs)

        self.loop_states = ''
        self.step_len = 0

    def initialize_search(self):
        """
        Setup line search machinery. Simplified for WD - no gtg/gtp needed.
        """
        f = self.load_vector("f_new")
        if self._restarted:
            self._line_search.clear_search_history()
        # WD doesn't use gtg/gtp, pass 0
        self._line_search.initialize_line_search(func_val=f, gtg=0, gtp=0)

    def update_search(self):
        """
        Collect line search information and increment step count.
        """
        alpha_try = self.load_vector("alpha")
        f_try = self.load_vector("f_try")
        self._line_search.update_search_history(step_len=alpha_try,
                                                func_val=f_try)
        logger.info(f"saving misfit and step length for step count == "
                    f"{self.step_count}")

        x, f = self.get_search_history()
        idx_str = ", ".join([f"{_:>9}" for _ in range(len(x))])
        x_str = ", ".join([f"{_:.3E}" for _ in x])
        f_str = ", ".join([f"{_:.3E}" for _ in f])
        logger.info(f"step count  = {idx_str}")
        logger.info(f"step length = {x_str}")
        logger.info(f"misfit val  = {f_str}")

        self._line_search.step_count += 1
        logger.info(f"increment step count -> {self._line_search.step_count}")

    def calculate_step_length(self):
        """
        WD-specific step length calculation based on misfit comparison.
        """
        first_step = bool(self.step_count == 1)

        m = self.load_vector("m_new")
        p = self.load_vector("p_new")
        norm_m = np.sqrt(np.sum(m.vector ** 2))
        norm_p = np.sqrt(np.sum(p.vector ** 2))
        x, f = self.get_search_history()

        if first_step:
            self.step_len = self.step_len_init
            status = None
            status = "TRY"
            self.loop_states = status.upper()
        elif (np.all(f[-1] < f[:-1]) and self.step_len < self.step_len_max
              and f[1] < f[0]):
            self.step_len = self.step_len * 2
            status = "TRY"
            self.loop_states = status.upper()
        elif np.all(f[1:-1] > f[0]):
            if self.step_len > self.step_len_min:
                self.step_len = self.step_len * 0.5
                status = "TRY"
                self.loop_states = status.upper()
            else:
                self.step_len = None
                status = "FAIL"
                self.loop_states = status.upper()
        else:
            f1 = self.step_len_init
            f2 = self.step_len
            res0 = f[0]
            res1 = f[1]
            res2 = f[-1]
            self.step_len = (f1 ** 2 * (res0 - res2) + f2 ** 2 * (res1 - res0)) / (
                        2 * res0 * (f1 - f2) + 2 * res1 * f2 - 2 * res2 * f1)
            status = "PASS"
            self.loop_states = status.upper()

        if self.step_len is not None:
            alpha = self.step_len * norm_m / norm_p * 0.05
            logger.info(f"step length `alpha` = {alpha:.3E}")
        else:
            alpha = None

        return alpha, status

    def finalize_search(self):
        """
        Prepares algorithm machinery for next model update.
        Adapted for directory-based Model storage.
        """
        unix.cd(self.path.scratch)

        logger.info(msg.sub("FINALIZING LINE SEARCH"))

        # Remove the old-old model parameters
        old_files = glob(os.path.join(self.path.scratch, "?_old*"))
        if old_files:
            logger.info(f"removing previously accepted model files: {old_files}")
            for old_file in old_files:
                unix.rm(old_file)

        # Export stats and figures
        self.write_stats(fid=os.path.join(self.path._optim_output,
                                          "output_optim.txt"))
        plot_optim_stats(fid=os.path.join(self.path._optim_output,
                                          "output_optim.txt"),
                         path_out=self.path._optim_output)

        logger.info("setting current model as previous model (?_new -> ?_old)")
        for src in glob(os.path.join(self.path.scratch, "?_new*")):
            fid = os.path.basename(src)
            fid_new = fid.replace("_new", "_old")
            dst = src.replace(fid, fid_new)
            unix.mv(src, dst)

        logger.info("setting trial model as starting model (m_try -> m_new)")
        unix.mv(src=os.path.join(self.path.scratch, "m_try"),
                dst=os.path.join(self.path.scratch, "m_new"))

        x, f, _ = self._line_search.get_search_history()
        self.save_vector("f_new", f.min())
        logger.info(f"misfit of accepted trial model is f={f.min():.3E}")

        logger.info("resetting line search step count to 0")
        self._line_search.step_count = 0

    def get_search_history(self):
        """
        Convenience function to get step lengths and misfit values.
        Returns chronological order (unsorted), matching old WD behavior.
        """
        if not self._line_search.iteridx:
            return np.array([]), np.array([])
        idx = self._line_search.iteridx[-1]
        step_lens = np.array(self._line_search.step_lens[idx:])
        func_vals = np.array(self._line_search.func_vals[idx:])
        return step_lens, func_vals

    def restart(self):
        """WD optimization restart - no special behavior needed."""
        pass
