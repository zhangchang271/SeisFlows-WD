#!/usr/bin/env python3
"""
This class provides WD (wave-equation dispersion) specific utilities for Specfem2D.
Extends the Specfem2D solver with dispersion curve analysis methods including
Radon Transform, dispersion curve extraction, and GPST (Generalized Phase
Shifting Transform).
"""
import sys
import os
from glob import glob
import pathlib
import numpy as np
from scipy.signal import find_peaks
from scipy.sparse import spdiags
from concurrent.futures import ProcessPoolExecutor, wait

from seisflows.solver.specfem2d import Specfem2D
from seisflows.tools import unix
from seisflows import logger


class Specfem2Dwd(Specfem2D):
    """
    Solver SPECFEM2D - WD Extension
    -------------------------------
    SPECFEM2D-specific alterations for WD (wave-equation dispersion) inversion,
    adding dispersion curve analysis and GPST methods.
    """
    __doc__ = Specfem2D.__doc__ + __doc__

    def __init__(self, **kwargs):
        """Instantiate a Specfem2D WD solver interface"""
        super().__init__(**kwargs)
        self.path['dispersion_pre'] = os.path.join(self.path.scratch,
                                                    "dispersion")

    def setup(self):
        super().setup()
        _required_structure = {"disp/obs", "disp/syn", "disp/adj"}
        source_paths = glob(self.path.scratch + "/*")
        self.initialize_disp_directory(_required_structure, source_paths)

    def forward_simulation(self, save_traces=None, export_traces=False,
                           **kwargs):
        """
        Override Specfem.forward_simulation for WD workflow.
        The WD template requests single-precision binary displacement
        gathers, including the vertical component Uz_file_single_d.bin.
        """
        from seisflows.tools.specfem import setpar

        unix.cd(self.cwd)
        setpar(key="SIMULATION_TYPE", val="1", file="DATA/Par_file")
        setpar(key="SAVE_FORWARD", val=".true.", file="DATA/Par_file")

        for exc in self._fwd_simulation_executables:
            stdout = f"fwd_{self._exc2log(exc)}.log"
            self._run_binary(executable=exc, stdout=stdout)

        # WD reads vertical displacement from the single-precision gather.
        output = pathlib.Path("OUTPUT_FILES")
        if not (output / "Uz_file_single_d.bin").is_file():
            raise FileNotFoundError(
                "Expected OUTPUT_FILES/Uz_file_single_d.bin. Check seismotype "
                "and save_binary_seismograms_single in DATA/Par_file."
            )
        traces = glob(str(output / "*file_single_d.bin"))
        traces += glob(str(output / self.data_wildcard()))
        if export_traces:
            unix.mkdir(export_traces)
            unix.cp(src=traces, dst=export_traces)
        if save_traces:
            unix.mkdir(save_traces)
            unix.mv(src=traces, dst=save_traces)

        logger.info(f"FINISH FORWARD SIMULATION: {self.source_name}")

    def read_shot(self, path_shot, component='Z', ascii=1, ng=1):
        path_shot1 = pathlib.Path(path_shot)
        if ascii == 1:
            if component == 'Z':
                traces = sorted(path_shot1.glob("*BXZ.semd"))
            elif component == 'X':
                traces = sorted(path_shot1.glob("*BXX.semd"))
            else:
                traces = sorted(path_shot1.glob("*BXZ.semd"))
            shot_data = []
            for trace in traces:
                shot_data.append(np.loadtxt(trace)[:, 1])

            shot_data = np.array(shot_data)
            return shot_data.T
        else:
            if component == 'Z':
                file_path = os.path.join(path_shot1, "Uz_file_single_d.bin")
            elif component == 'X':
                file_path = os.path.join(path_shot1, "Ux_file_single_d.bin")
            else:
                file_path = os.path.join(path_shot1, "Uz_file_single_d.bin")
            data = np.fromfile(file_path, dtype=np.float32)
            nt = int(len(data) / ng)
            data = data.reshape(nt, ng, order='F')
            return data

    def RTcoord(self, seismo_v1, df, dt, vmin, vmax, fmin, fmax, offset,
                receiver_coord, source_coord, side):
        """Linear Radon transform using real receiver/source coordinates."""
        receiver_coord = np.asarray(receiver_coord, dtype=float)
        source_coord = np.asarray(source_coord, dtype=float).ravel()
        if receiver_coord.ndim == 1:
            receiver_coord = receiver_coord[:, None]
        if source_coord.size == 1:
            signed = receiver_coord[:, 0] - source_coord[0]
            distance = np.abs(signed)
        else:
            delta = receiver_coord - source_coord[:receiver_coord.shape[1]]
            signed = receiver_coord[:, 0] - source_coord[0]
            distance = np.linalg.norm(delta, axis=1)

        if side == "right":
            selected = (signed >= 0) & (distance <= offset)
            pos_key, amp_key = "uxtposr", "mlr"
        elif side == "left":
            selected = (signed <= 0) & (distance <= offset)
            pos_key, amp_key = "uxtposl", "mll"
        else:
            raise ValueError(f"Unknown RT side: {side}")

        uxtpos = np.flatnonzero(selected)
        if uxtpos.size:
            order = np.argsort(distance[uxtpos])
            uxtpos = uxtpos[order]
        x = distance[uxtpos].reshape(1, -1)
        uxt = seismo_v1[:, uxtpos].T

        np1 = int(vmax - vmin + 1)
        lf = int(np.round(fmin / df) + 1)
        nf = int(np.round(fmax / df) + 1)
        ccn = int(np.fix(1 / df / dt))
        if uxtpos.size == 0:
            ml = np.zeros((np1, nf - lf + 1))
            saveForBackward = {
                "mm": ml.astype(complex),
                "ll0": np.zeros((np1, nf), dtype=complex),
                "lf": lf, "nf": nf, "ccn": ccn,
                amp_key: ml, pos_key: uxtpos,
            }
            return ml, saveForBackward

        d = np.fft.fft(uxt, n=ccn, axis=1)
        pp = 1 / np.linspace(vmin, vmax, np1)[:, None]
        ll0 = 1j * 2 * np.pi * df * np.dot(pp, x)
        # Limit the phase tensor to a few frequencies per shot. A single
        # full-band tensor in the example would occupy about 400 MB.
        mm = np.empty((np1, nf - lf + 1), dtype=complex)
        for start in range(lf - 1, nf, 16):
            stop = min(start + 16, nf)
            phase = np.exp(ll0[None, :, :] * np.arange(start, stop)[:, None, None])
            phase *= d[:, start:stop].T[:, None, :]
            mm[:, start - lf + 1:stop - lf + 1] = phase.sum(axis=2).T
        ml = np.abs(mm)
        saveForBackward = {'mm': mm, 'll0': ll0, 'lf': lf, 'nf': nf,
                           'ccn': ccn, amp_key: ml, pos_key: uxtpos}
        return ml, saveForBackward

    def extractDispCurve2(self, ml, vmin, ini=10):
        curve = self.extractDispCurve_w3(norm_trace(ml), min(ini, ml.shape[1] - 1))
        return curve + vmin

    def extractDispCurve(self, ml, ig, exDispLimV, vmin, ini=10, method=5,
                         iniV=0):
        if method == 1:
            ml = norm_trace(ml)
            curve = np.argmax(ml, axis=0)
        elif method == 2:
            ml = norm_trace(ml)
            curve = self.extractDispCurve_w2(ml)
        elif method == 3:
            index = np.unravel_index(ml.argmax(), ml.shape)
            curve = self.extractDispCurve_w3(norm_trace(ml), min(ini, ml.shape[1] - 1))
        elif method == 4:
            index = np.unravel_index(ml.argmax(), ml.shape)
            curve = self.extractDispCurve_w3(norm_trace(ml), index[1])
        elif method == 5:
            ml = norm_trace(ml)
            curve, iniVTemp = self.extractDispCurveVe(ml, ini, iniV)
            if np.any(curve > exDispLimV):
                peaksini, _ = find_peaks(ml[:, ini])
                seqini = iniVTemp - peaksini
                seqini = seqini[seqini > 0]
                if seqini.size == 0:
                    return curve + vmin
                iniV2 = peaksini[np.argmin(seqini)]
                curve, iniVTemp = self.extractDispCurveVe(ml, ini, iniV2)
        return curve + vmin

    def extractDispCurve_w2(self, ml):
        [_, nnf] = ml.shape
        interpz = np.zeros(nnf)
        curve = np.zeros(nnf)
        curve[0] = np.argmax(ml[:, 0])
        pos_f = 1
        pos_b = 0
        for k in range(1, nnf):
            pfpk, _ = find_peaks(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = find_peaks(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pos_f = pos_f + 1
                pos_b = pos_f - 1
            else:
                pos_f = pos_f + 1
        if np.nonzero(curve)[0].size == 0:
            curve = curve
        else:
            curve = np.interp(np.linspace(0, nnf - 1, nnf),
                              np.nonzero(curve)[0],
                              curve[np.nonzero(curve)])
        return curve

    def extractDispCurve_w3(self, ml, ini):
        [np1, nnf] = ml.shape
        curve = np.zeros(nnf)
        curve_dm = np.zeros(nnf)
        curve_um = np.zeros(nnf)

        curve[ini] = np.argmax(ml[:, ini])
        pfpk1, _ = find_peaks(-ml[:, ini])
        pfpk1 = np.append(0, pfpk1)
        pfpk1 = np.append(pfpk1, np1)
        d_loc = np.argwhere((pfpk1 - curve[ini]) > 0)[0][0]
        curve_um[ini] = pfpk1[d_loc]
        curve_dm[ini] = pfpk1[d_loc - 1]
        pos_f = ini + 1
        pos_b = ini
        for k in range(ini + 1, nnf):
            pfpk, _ = find_peaks(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = find_peaks(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = find_peaks(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f + 1
                pos_b = pos_f - 1
            else:
                pos_f = pos_f + 1
        pos_f = ini - 1
        pos_b = ini
        for k in range(ini - 1, 0, -1):
            pfpk, _ = find_peaks(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = find_peaks(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = find_peaks(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f - 1
                pos_b = pos_f + 1
            else:
                pos_f = pos_f - 1
        if np.nonzero(curve)[0].size == 0:
            curve = curve
        else:
            curve = np.interp(np.linspace(0, nnf - 1, nnf),
                              np.nonzero(curve)[0],
                              curve[np.nonzero(curve)])
        return curve

    def extractDispCurveVe(self, ml, ini, iniV):
        [np1, nnf] = ml.shape
        curve = np.zeros(nnf)
        curve_dm = np.zeros(nnf)
        curve_um = np.zeros(nnf)

        if iniV == 0:
            curve[ini] = np.argmax(ml[:, ini])
        else:
            peaksini, _ = find_peaks(ml[:, ini])
            if peaksini.size == 0:
                curve[ini] = np.argmax(ml[:, ini])
            else:
                idV = np.argmin((peaksini - iniV) ** 2)
                curve[ini] = peaksini[idV]
        iniVTemp = curve[ini]

        pfpk1, _ = find_peaks(-ml[:, ini])
        pfpk1 = np.append(0, pfpk1)
        pfpk1 = np.append(pfpk1, np1)
        d_loc = np.argwhere((pfpk1 - curve[ini]) > 0)[0][0]
        curve_um[ini] = pfpk1[d_loc]
        curve_dm[ini] = pfpk1[d_loc - 1]
        pos_f = ini + 1
        pos_b = ini
        for k in range(ini + 1, nnf):
            pfpk, _ = find_peaks(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = find_peaks(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = find_peaks(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f + 1
                pos_b = pos_f - 1
            else:
                pos_f = pos_f + 1
        pos_f = ini - 1
        pos_b = ini
        for k in range(ini - 1, 0, -1):
            pfpk, _ = find_peaks(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = find_peaks(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = find_peaks(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f - 1
                pos_b = pos_f + 1
            else:
                pos_f = pos_f - 1
        if np.nonzero(curve)[0].size == 0:
            curve = curve
        else:
            curve = np.interp(np.linspace(0, nnf - 1, nnf),
                              np.nonzero(curve)[0],
                              curve[np.nonzero(curve)])
        return curve, iniVTemp

    def extractDispCurveVeFast(self, ml, ini, iniV):
        [np1, nnf] = ml.shape
        curve = np.zeros(nnf)

        if iniV == 0:
            curve[ini] = np.argmax(ml[:, ini])
        else:
            peaksini, _ = findPeakO(ml[:, ini])
            if peaksini.size == 0:
                curve[ini] = np.argmax(ml[:, ini])
            else:
                idV = np.argmin((peaksini - iniV) ** 2)
                curve[ini] = peaksini[idV]
        iniVTemp = curve[ini]

        pfpk1, _ = findPeakO(-ml[:, ini])
        pfpk1 = np.append(0, pfpk1)
        pfpk1 = np.append(pfpk1, np1)
        d_loc = np.argwhere((pfpk1 - curve[ini]) > 0)[0][0]
        curve_um = np.zeros(nnf)
        curve_dm = np.zeros(nnf)
        curve_um[ini] = pfpk1[d_loc]
        curve_dm[ini] = pfpk1[d_loc - 1]
        pos_f = ini + 1
        pos_b = ini
        for k in range(ini + 1, nnf):
            pfpk, _ = findPeakO(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = findPeakO(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = findPeakO(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f + 1
                pos_b = pos_f - 1
            else:
                pos_f = pos_f + 1
        pos_f = ini - 1
        pos_b = ini
        for k in range(ini - 1, 0, -1):
            pfpk, _ = findPeakO(ml[:, pos_f])
            if pfpk.size == 0:
                pfpk = np.argmax(ml[:, pos_f])
                pfpk = np.array([pfpk])
            minp = np.argmin(np.abs(pfpk - curve[pos_b]))
            pfpk_val, _ = findPeakO(ml[:, pos_b])
            if pfpk_val.size == 0:
                pfpk_val = np.argmax(ml[:, pos_b])
                pfpk_val = np.array([pfpk_val])
            minp_val = np.argmin(np.abs(pfpk_val - pfpk[minp]))
            if pfpk_val[minp_val] == curve[pos_b]:
                curve[pos_f] = pfpk[minp]
                pfpk1, _ = findPeakO(-ml[:, pos_f])
                pfpk1 = np.append(0, pfpk1)
                pfpk1 = np.append(pfpk1, np1)
                d_loc = np.argwhere((pfpk1 - curve[pos_f]) > 0)[0][0]
                curve_um[pos_f] = pfpk1[d_loc]
                curve_dm[pos_f] = pfpk1[d_loc - 1]
                pos_f = pos_f - 1
                pos_b = pos_f + 1
            else:
                pos_f = pos_f - 1
        if np.nonzero(curve)[0].size == 0:
            curve = curve
        else:
            curve = np.interp(np.linspace(0, nnf - 1, nnf),
                              np.nonzero(curve)[0],
                              curve[np.nonzero(curve)])
        return curve, iniVTemp

    def GeneralizedPhaseShiftingSTransform(self, x, dt, freq, Velocity, r, M):
        n = len(x)
        xmM = x - np.mean(x)
        as1 = freq * dt
        npair = len(freq)
        xh = np.fft.fft(xmM).reshape(1, -1)
        xh2D = xh.repeat(npair, 0)
        xi = 2 * np.pi / n * np.arange(0, n).reshape(1, -1)
        xi2D = xi.repeat(npair, 0)
        as2D = xi2D / as1.reshape(-1, 1)
        psih2D = 1 / M * np.exp(-0.5 / M ** 2 * (as2D - 2 * np.pi) ** 2) * M
        psih2D2N = psih2D * xh2D
        xcpsi2D = np.fft.ifft(psih2D2N, n, 1)
        Wx1 = np.imag(xcpsi2D)
        dp = np.zeros((len(Velocity), len(freq)))
        T = dt * np.arange(1, n + 1)
        for i in range(npair):
            Ti = r / Velocity + 1 / 4 / freq[i]
            dp[:, i] = np.interp(Ti, T, Wx1[i, :], left=0, right=0)
            dp[:, i] = (dp[:, i] + np.abs(np.min(dp[:, i]))) / np.max(
                dp[:, i] + np.abs(np.min(dp[:, i])))
        return dp

    def GeneralizedPhaseShiftingSTransformNoNorm(self, x, dt, freq, Velocity,
                                                  r, M):
        n = len(x)
        xmM = x - np.mean(x)
        as1 = freq * dt
        npair = len(freq)
        xh = np.fft.fft(xmM).reshape(1, -1)
        xh2D = xh.repeat(npair, 0)
        xi = 2 * np.pi / n * np.arange(0, n).reshape(1, -1)
        xi2D = xi.repeat(npair, 0)
        as2D = xi2D / as1.reshape(-1, 1)
        psih2D = 1 / M * np.exp(-0.5 / M ** 2 * (as2D - 2 * np.pi) ** 2) * M
        psih2D2N = psih2D * xh2D
        xcpsi2D = np.fft.ifft(psih2D2N, n, 1)
        Wx1 = np.imag(xcpsi2D)
        dp = np.zeros((len(Velocity), len(freq)))
        T = dt * np.arange(1, n + 1)
        for i in range(npair):
            Ti = r / Velocity + 1 / 4 / freq[i]
            dp[:, i] = np.interp(Ti, T, Wx1[i, :], left=0, right=0)
        return dp

    def pickGPSTDisp(self, i_shot, M, dp, vmin, ini, rangeOffset,
                     exDispSlop=10, exDispLimV=1000):
        [_, npair, ng] = dp.shape
        cr_pre = np.zeros((npair, ng))
        ig_M = i_shot * M
        igR = np.min([ig_M + 1, ng - 1])
        cr_pre[:, igR] = self.extractDispCurve(dp[:, :, igR], igR,
                                                exDispLimV, vmin, ini,
                                                method=5, iniV=0)
        for ig in range(igR + 1, ng):
            if rangeOffset[ig] == 1:
                if ig - igR < 3:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig], ig, exDispLimV, vmin, ini,
                        method=5, iniV=0)
                else:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig], ig, exDispLimV, vmin,
                        int(ini + np.abs(ig - igR) / 7), method=5,
                        iniV=int(cr_pre[ini, ig - 1]))

        igL = np.max([ig_M - 1, 0])
        cr_pre[:, igL] = self.extractDispCurve(dp[:, :, igL], igL,
                                                exDispLimV, vmin,
                                                method=5, iniV=0)
        for ig in range(igL - 1, -1, -1):
            if rangeOffset[ig] == 1:
                if igL - ig < 3:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig], ig, exDispLimV, vmin, ini,
                        method=5, iniV=0)
                else:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig], ig, exDispLimV, vmin,
                        int(ini + np.abs(igL - ig) / 7), method=5,
                        iniV=int(cr_pre[ini, ig + 1]))
        return cr_pre

    def pickGPSTDispSaveMem(self, i_shot, M, dp, vmin, ng, idplas, ini,
                            rangeOffset, exDispSlop=10, exDispLimV=1000):
        [_, npair, _] = dp.shape
        cr_pre = np.zeros((npair, ng))
        ig_M = i_shot * M
        igR = np.min([ig_M + 1, ng - 1])
        cr_pre[:, igR] = self.extractDispCurve(
            dp[:, :, igR - idplas], igR, exDispLimV, vmin, ini,
            method=5, iniV=0)
        for ig in range(igR + 1, ng):
            if rangeOffset[ig] == 1:
                if ig - igR < 3:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig - idplas], ig, exDispLimV, vmin,
                        ini, method=5, iniV=0)
                else:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig - idplas], ig, exDispLimV, vmin,
                        int(ini + np.abs(ig - igR) / 10), method=5,
                        iniV=int(cr_pre[ini, ig - 1]))

        igL = np.max([ig_M - 1, 0])
        cr_pre[:, igL] = self.extractDispCurve(
            dp[:, :, igL - idplas], igL, exDispLimV, vmin,
            method=5, iniV=0)
        for ig in range(igL - 1, -1, -1):
            if rangeOffset[ig] == 1:
                if igL - ig < 3:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig - idplas], ig, exDispLimV, vmin,
                        ini, method=5, iniV=0)
                else:
                    cr_pre[:, ig] = self.extractDispCurve(
                        dp[:, :, ig - idplas], ig, exDispLimV, vmin,
                        int(ini + np.abs(igL - ig) / 10), method=5,
                        iniV=int(cr_pre[ini, ig + 1]))
        return cr_pre

    def initialize_disp_directory(self, _required_structure, source_paths,
                                  max_workers=None):
        if max_workers is None:
            max_workers = self._ntask_max or 1

        source_paths = [f for f in source_paths
                       if not f.endswith("mainsolver")]
        if source_paths:
            logger.info(f"adding {self.ntask} solver dispersion directories")
        else:
            return

        if max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(self._initialize_disp_directory, cwd,
                                    _required_structure)
                    for cwd in source_paths
                ]
            wait(futures)
            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    logger.critical(f"directory initialization error: {e}")
                    sys.exit(-1)
        else:
            for cwd in source_paths:
                self._initialize_disp_directory(cwd, _required_structure)

    def _initialize_disp_directory(self, cwd=None, _required_structure=None):
        if cwd is None:
            cwd = self.cwd
            source_name = self.source_name
        else:
            source_name = os.path.basename(cwd)

        for dir_ in _required_structure:
            unix.mkdir(os.path.join(cwd, dir_))


# --- Global helper functions ---

def OrthoNorm(gx, ng, topo):
    theta = np.zeros(ng)
    cosThetaX = np.zeros(ng)
    sinThetaX = np.zeros(ng)
    sinThetaY = np.zeros(ng)
    cosThetaY = np.zeros(ng)
    for i in range(ng):
        leLm = np.max(np.array([np.min(gx), gx[i] - 2]))
        rtLm = np.min(np.array([np.max(gx), gx[i] + 2]))
        alphaVec = np.array(
            [rtLm - leLm, topo[rtLm, 0] - topo[leLm, 0]])
        betaVec = np.array([rtLm - leLm, 0])
        cosThetaX[i] = np.dot(alphaVec, betaVec) / (
                    np.linalg.norm(alphaVec) * np.linalg.norm(betaVec))
        theta[i] = np.sign(topo[rtLm, 0] - topo[leLm, 0]) * np.arccos(
            cosThetaX[i])
        cosThetaX[i] = np.cos(theta[i])
        sinThetaX[i] = np.sin(theta[i])
        sinThetaY[i] = -np.sin(theta[i])
        cosThetaY[i] = cosThetaX[i]
    return cosThetaX, sinThetaX, sinThetaY, cosThetaY


def norm_trace(seis):
    """Normalize columns by their peak amplitude, keeping silent traces zero."""
    peak = np.max(np.abs(seis), axis=0)
    return np.divide(seis, peak, out=np.zeros(seis.shape, dtype=float),
                     where=peak != 0)



def smooth2a(matrixIn, Nr, Nc):
    [row, col] = matrixIn.shape
    eL = spdiags(np.ones((2 * Nr, row)), np.arange(-Nr, Nr), row, row)
    eR = spdiags(np.ones((2 * Nc, col)), np.arange(-Nc, Nc), col, col)
    nrmlize = eL @ (np.ones_like(matrixIn)) @ eR
    matrixOut = eL @ matrixIn @ eR
    matrixOut = matrixOut / nrmlize
    return matrixOut


def GW_mute(seismo_w, T1, gx, sx, T0, vg, dt):
    tau_o = T0 + np.ceil(np.abs(gx - sx) / vg / dt)
    [nt, ng] = seismo_w.shape
    tapering = np.ones((nt, ng))
    sig = 0.05 * T1
    for k in range(ng):
        b2 = tau_o[k]
        for j in range(nt):
            if j > b2:
                tapering[j, k] = np.exp(
                    (-(j - b2) ** 2) / (2 * (sig ** 2)))
    seismo_w_mute = seismo_w * (1 - tapering)
    return seismo_w_mute, tapering


def GW_mute1(seismo_w, T1, gx, sx, T0, vg, dt):
    tau_o = T0 + np.ceil(np.abs(gx - sx) / vg / dt)
    [nt, ng] = seismo_w.shape
    tapering = np.ones((nt, ng))
    sig = 0.05 * T1
    for k in range(ng):
        b2 = tau_o[k]
        for j in range(nt):
            if j > b2:
                tapering[j, k] = np.exp(
                    (-(j - b2) ** 2) / (2 * (sig ** 2)))
    seismo_w_mute = seismo_w * tapering
    return seismo_w_mute, (1 - tapering)


def findPeakO(Yin):
    y = np.asarray(Yin).flatten()
    n = len(y)
    Ypk = []
    Xpk = []

    if n < 3:
        return Ypk, Xpk
    dy = np.diff(y)
    rising = dy > 0
    falling = dy <= 0

    peak_candidates = np.where(rising[:-1] & falling[1:])[0] + 1
    inf_peaks = np.where(np.isinf(y))[0]
    peak_candidates = np.union1d(peak_candidates, inf_peaks)
    Ypk = y[peak_candidates]
    Xpk = peak_candidates

    return Xpk, Ypk
