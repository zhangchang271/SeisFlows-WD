#!/usr/bin/env python3
"""
L-BFGS (Limited memory Broyden–Fletcher–Goldfarb–Shanno) algorithm for solving
nonlinear optimization problems, WD-specific variant.

L-BFGS Variables:
    s: memory of model differences
    y: memory of gradient differences

Optimization Variables:
    m: model
    f: objective function value
    g: gradient direction
    p: search direction
"""
import os
import numpy as np

from seisflows import logger
from seisflows.optimize.gradientWD import Gradientwd
from seisflows.tools import unix
from seisflows.tools.msg import DEG
from seisflows.tools.math import angle


class LBFGSWD(Gradientwd):
    """
    L-BFGS Optimization for WD
    --------------------------
    Limited memory BFGS nonlinear optimization algorithm with WD line search.
    """

    def __init__(self, lbfgs_mem=3, lbfgs_max=np.inf, lbfgs_thresh=0.,
                 **kwargs):
        """Instantiate L-BFGS specific parameters"""
        super().__init__(**kwargs)

        self.LBFGS_mem = lbfgs_mem
        self.LBFGS_max = lbfgs_max
        self.LBFGS_thresh = lbfgs_thresh

        self.path["_LBFGS"] = os.path.join(self.path.scratch, "LBFGS")
        self.path["_y_file"] = os.path.join(self.path["_LBFGS"], "Y.dat")
        self.path["_s_file"] = os.path.join(self.path["_LBFGS"], "S.dat")

        self._LBFGS_iter = 0
        self._memory_used = 0

    def setup(self):
        """Set up the LBFGS optimization schema"""
        super().setup()
        unix.mkdir(self.path._LBFGS)

    def checkpoint(self):
        """Overwrite default checkpointing to store internal L-BFGS attributes"""
        super().checkpoint()
        checkpoint_dict = dict(np.load(self.path._checkpoint))
        checkpoint_dict["LBFGS_iter"] = self._LBFGS_iter
        checkpoint_dict["memory_used"] = self._memory_used

        np.savez(file=self.path._checkpoint, **checkpoint_dict)

    def load_checkpoint(self):
        """Counterpart to checkpoint, restores internal L-BFGS attributes"""
        super().load_checkpoint()

        if not self.path._checkpoint.endswith(".npz"):
            fid = f"{self.path._checkpoint}.npz"
        else:
            fid = self.path._checkpoint

        if os.path.exists(fid):
            dict_in = np.load(file=fid)
            self._LBFGS_iter = int(dict_in["LBFGS_iter"])
            self._memory_used = int(dict_in["memory_used"])

    def compute_direction(self):
        """
        Call on the L-BFGS optimization machinery to compute a search
        direction using internally stored memory of previous gradients.
        """
        self._LBFGS_iter += 1
        logger.info(f"LBFGS iteration incremented -> {self._LBFGS_iter}")

        g = self.load_vector("g_new")
        p_new = g.copy()

        if self._LBFGS_iter == 1:
            logger.info("first L-BFGS iteration, default to gradient descent "
                        "(P = -G)")
            p_new.update(vector=-1 * g.vector)
            restarted = False
        elif self._LBFGS_iter > self.LBFGS_max:
            logger.info("restarting L-BFGS due to periodic restart condition. "
                        "setting search direction as inverse gradient (P = -G)")
            self.restart()
            p_new.update(vector=-1 * g.vector)
            restarted = True
        else:
            logger.info("applying inverse Hessian to gradient")
            s, y = self._update_search_history()
            q = g.copy()
            q.update(vector=self._apply_inverse_hessian(g.vector, s, y))

            if self._check_status(g.vector, q.vector):
                logger.info("new L-BFGS search direction found")
                p_new.update(vector=-1 * q.vector)
                restarted = False
            else:
                logger.info("new search direction not appropriate, defaulting "
                            "to gradient descent")
                self.restart()
                p_new.update(vector=-1 * g.vector)
                restarted = True

        self._restarted = restarted

        return p_new

    def restart(self):
        """
        Restart the L-BFGS optimization algorithm by clearing out stored
        gradient memory.
        """
        logger.info("restarting L-BFGS optimization algorithm")

        self._line_search.clear_search_history()
        self._restarted = True
        self._LBFGS_iter = 0
        self._memory_used = 0

        if os.path.exists(self.path._s_file):
            s = np.memmap(filename=self.path._s_file, mode="r+")
            s[:] = 0.
        if os.path.exists(self.path._y_file):
            y = np.memmap(filename=self.path._y_file, mode="r+")
            y[:] = 0.

    def _update_search_history(self):
        """
        Updates L-BFGS algorithm history using memmaps for memory efficiency.
        """
        s_k = \
            self.load_vector("m_new").vector - self.load_vector("m_old").vector
        y_k = \
            self.load_vector("g_new").vector - self.load_vector("g_old").vector

        m = len(s_k)
        n = self.LBFGS_mem

        if self._memory_used == 0:
            s = np.memmap(filename=self.path._s_file, mode="w+",
                          dtype="float32", shape=(m, n))
            y = np.memmap(filename=self.path._y_file, mode="w+",
                          dtype="float32", shape=(m, n))
            s[:, 0] = s_k
            y[:, 0] = y_k
            self._memory_used = 1
        else:
            s = np.memmap(filename=self.path._s_file, mode="r+",
                          dtype="float32", shape=(m, n))
            y = np.memmap(filename=self.path._y_file, mode="r+",
                          dtype="float32", shape=(m, n))
            s[:, 1:] = s[:, :-1]
            y[:, 1:] = y[:, :-1]
            s[:, 0] = s_k
            y[:, 0] = y_k

            if self._memory_used < self.LBFGS_mem:
                self._memory_used += 1

        return s, y

    def _apply_inverse_hessian(self, q, s=None, y=None):
        """
        Applies L-BFGS inverse Hessian to given vector.
        Two-loop recursion from Modrak & Tromp 2016.
        """
        if s is None or y is None:
            m = len(q)
            n = self.LBFGS_mem
            s = np.memmap(filename=self.path._s_file, mode="w+",
                          dtype="float32", shape=(m, n))
            y = np.memmap(filename=self.path._y_file, mode="w+",
                          dtype="float32", shape=(m, n))

        kk = self._memory_used
        rh = np.zeros(kk)
        al = np.zeros(kk)
        for ii in range(kk):
            rh[ii] = 1 / np.dot(y[:, ii], s[:, ii])
            al[ii] = rh[ii] * np.dot(s[:, ii], q)
            q = q - al[ii] * y[:, ii]

        r = self._precondition(q)

        sty = np.dot(y[:, 0], s[:, 0])
        yty = np.dot(y[:, 0], y[:, 0])
        r *= sty / yty

        for ii in range(kk - 1, -1, -1):
            be = rh[ii] * np.dot(y[:, ii], r)
            r = r + s[:, ii] * (al[ii] - be)

        return r

    def _check_status(self, g, r):
        """
        Check the status of the apply() function, determine if restart necessary.
        Return of False means restart, return of True means good to go.
        """
        theta = 180. * np.pi ** -1 * angle(g, r)
        logger.info(f"new search direction: {theta:.2f}{DEG} from current")

        if not 0. < theta < 90.:
            logger.info("restarting L-BFGS, theta not a descent direction")
            okay = False
        elif theta > 90. - self.LBFGS_thresh:
            logger.info("restarting L-BFGS due to practical safeguard")
            okay = False
        else:
            okay = True
        return okay
