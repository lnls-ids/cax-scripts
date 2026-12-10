"""This class controls the CAX's motors for scanning its mirror."""

from datetime import datetime
import time
import numpy as np

from caxscripts.h5file import HDF5File
from . import utils

from siriuspy.devices.device import _PVAccessor
from siriuspy.devices import CAXCtrl, DVFImgProc

# from caxscripts import h5file
# import matplotlib.pyplot as plt

# from pyKinGalil_module import pyKinGalil as M1Kinematics

# path_mirror_gui_pkg = '/usr/local/scripts/gui/mirror-gui/kinUtils'
# sys.path.append(path_mirror_gui_pkg)

# ## Beamline parameters.

# Detector range.
ZPOSMIN = 135.14
ZPOSMAX = 560
IMG_THRESHOLD = 100


class CAXMirrorMove:
    """Class to control the CAX's mirror motors."""

    def __init__(self, caxctrl: CAXCtrl):
        """Initialize the CAXMirrorMove instance with a CAX controller."""
        self.cax     = caxctrl
        self.m1      = self.cax.mirror
        self.devname = 'CAX Mirror'
        self.results = []

    def device_status(self) -> dict:
        """Show current status of mirror motors."""
        cax_status = utils.snapshot_machine_state(self.cax)
        mirror_status = cax_status['mirror']

        # mirror_status[key] = [mon, lolm, hilm, enbl]
        raw_motor_descr = {
            'tx': 'x position',
            'ry': 'y rotation',
            'y1': 'leveler Z-',
            'y2': 'leveler X+',
            'y3': 'leveler Z+',
        }
        kin_motor_descr = {
            'cs_ry': 'y rotation',
            'cs_rx': 'x rotation',
            'cs_rz': 'z rotation',
            'cs_tx': 'x position',
            'cs_ty': 'y position',
        }

        raw_motor = {
            desc: mirror_status[key]
            for key, desc in raw_motor_descr.items()
        }
        kin_motor = {
            desc: mirror_status[key]
            for key, desc in kin_motor_descr.items()
        }

        return {
            'raw_motor': raw_motor,
            'kinematics': kin_motor,
            'photocollector': mirror_status['photocollector']
            }

    def progress_bar(
            self,
            count: int,
            pv: float
            ) -> int:
        """Show progress bar."""
        pb = ['|', '/', '-', '\\']
        print(f"\r Scanning {self.devname}  status ..."
              f" {pb[count % 4]} [{pv}]",
              end="", flush=True)
        return count + 1

    def _step_update_and_save(
            self,
            h5file,
            step_index: int,
            motor: str,
            step_type: str
            ) -> dict:
        """Update the step dict with machine state and save to HDF5 file."""
        step = {
            'step'        : step_index,
            'scan_name'   : 'mirror',
            'scan_device' : 'mirror',
            'scan_motor'  : motor,
            'state'       : step_type,
            'time'        : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        step.update(utils.snapshot_machine_state(self.cax))
        self.results.append(step)
        utils.save_step(h5file, step)

        return step

    def device_scan(
            self,
            scanargs : dict,
            h5file   : HDF5File,
            do_return_to_initial: bool = False
            ) -> list:
        """Scan a mirror motor and return collected data.

        Args:
            scanargs             : dict with 'motor', 'start', 'stop',
                                  'nsteps', 'dtime'.
            h5file               : HDF5File instance for per-step saving
                                  (None to skip).
            do_return_to_initial : bool indicating whether to return motor
                                   to initial position after scan.

        Returns:
            list of dicts, one per scan step.
        """
        motor     = scanargs['motor']
        positions = np.linspace(
            scanargs['start'], scanargs['stop'], int(scanargs['nsteps'])
        )

        self.results = []
        t0 = time.time()

        # Record initial machine state before any movement.
        step0 = self._step_update_and_save(
            h5file, 0, motor, step_type='initial'
            )

        for idx, pos in enumerate(positions):
            print(f"\n Step: {idx+1}/{len(positions)} -"
                  f" Moving mirror {motor} to {pos}")
            self.m1.move(motor, pos)
            time.sleep(scanargs.get('dtime', 0))

            try:
                self._step_update_and_save(
                    h5file, idx+1, motor, step_type='scanning'
                    )
                print(f" Ended step {idx+1} -- snapshot saved. \n")
            except Exception as err:
                print(f" Could not save step {idx+1}: \n {err}\n")
                continue

        # Return motor to initial position.
        idx = len(positions)
        if do_return_to_initial:
            self.m1.move(motor, step0['mirror'][motor][0])

        try:
            self._step_update_and_save(
                h5file, idx+2, motor, step_type='final'
                )
            print(" Ended final step -- snapshot saved. \n")
        except Exception as err:
            print(f" Could not save final step: \n {err}\n")

        elapsed = (time.time() - t0) / 60
        print(f'\nElapsed time [min]: {elapsed:.2f}')

        return self.results

    """
    Dada a posicao (ry, tx, y1, y2, y3), a posição virtual (x, y, rx, ry, rz)
    é calculada em pkg_obj.direct_transf(*motorslist).

    motorlist vem de epics.caget_many(pvlist) e pvlist é do self.pvlist,
    onde self é da classe MirrorGui, então pvlist é [ry, tx, y1, y2, y3].

    pkg_obj é objeto pkg(kin_mode=0), onde pfg é classe pyKinGalil

    resumo da última:
    [tx, ty, rx, ry, rz] = pyKinGalil().direct_transf(ry, tx, y1, y2, y3)

    o inverso:
    [ry, tx, y1, y2, y3] = pyKinGalil().inverse_transf(tx, ty, rx, ry, rz)

    """

    def get_mirror_real(self) -> tuple:
        """Get the real mirror positions (ry, tx, y1, y2, y3)."""
        return (
            self.m1.ry,
            self.m1.tx,
            self.m1.y1,
            self.m1.y2,
            self.m1.y3
            )

    def set_mirror_real(self, ry, tx, y1, y2, y3) -> None:
        """Set the real mirror positions (ry, tx, y1, y2, y3)."""
        self.m1.ry = ry
        self.m1.tx = tx
        self.m1.y1 = y1
        self.m1.y2 = y2
        self.m1.y3 = y3

    # def get_mirror_virtual(self):
    #     """."""
    #     ry, tx, y1, y2, y3 = self.get_mirror_real()
    #     tx, ty, rx, ry, rz = self.m1kin.direct_transf(ry, tx, y1, y2, y3)
    #     return tx, ty, rx, ry, rz

    # def set_mirror_virtual(self, tx, ty, rx, ry, rz):
    #     """."""
    #     ry, tx, y1, y2, y3 = self.m1kin.inverse_transf(tx, ty, rx, ry, rz)
    #     self.set_mirror_real(ry, tx, y1, y2, y3)

    # ? what are all possibilities of save during scan?
    # mirror: motor position, photocollector signal
    # dvf1: image, exposure time, acquisition time
    # dvf2: image, exposure time, acquisition time

    def mirror_positions(
            self,
            n: int = 100
            ) -> list:
        """."""
        # real or virtual motor
        # np.linspace(pos_min, pos_max, N) for each motor
        raise NotImplementedError


# ----- Slits ------- #

class CAXSlitMove:
    """Class to control slit scan of CAX beamline."""

    def __init__(
            self,
            caxctrl,
            devname: str = 'slit_A1'
            ):
        """Initialize the CAXSlitMove instance with a CAX controller."""
        self.cax        = caxctrl
        self.devname    = devname
        self.device     = getattr(self.cax, devname)
        self.dev_status = utils.snapshot_machine_state(self.cax)
        self.slit_image = self.dev_status['dvf_A1']['image']
        self.results    = []

    def device_status(self) -> dict:
        """Show initial status of slit."""
        # slit_descr = {
        #     'TOP'    : 'top blade position',
        #     'BOTTOM' : 'bottom blade position',
        #     'LEFT'   : 'left blade position',
        #     'RIGHT'  : 'right blade position',
        # }
        self.dev_status = utils.snapshot_machine_state(self.cax)
        for slit, vals in self.dev_status[self.devname].items():
            print(f" {slit.upper():<10}: {vals[0]:10.4f}"
                  f" [{vals[1]:10.4f}, {vals[2]:10.4f}]"
                  f" ({'enabled' if vals[3] else 'disabled'})")
        return self.dev_status

    def set_slit_pos(
            self,
            side: str,
            pos: float
            ):
        """."""
        side_func_dict = {
            'top'    : self.cax.slit_A1.move_robust_top,
            'bottom' : self.cax.slit_A1.move_robust_bottom,
            'left'   : self.cax.slit_A1.move_robust_left,
            'right'  : self.cax.slit_A1.move_robust_right
        }
        side_func = side_func_dict[side]
        side_func(value=pos)

    # The methods below convert pixel intervals observed by the DVF
    # into actual motor positions.
    def _top_pos_from_pixels(self, pixel : float) -> float:
        return -pixel * 0.01039 + 19.2

    def _bottom_pos_from_pixels(self, pixel : float) -> float:
        return (pixel - 460) * 0.01041 + 37.3

    def _left_pos_from_pixels(self, pixel : float) -> float:
        return -pixel * 0.007126 + 44.8

    def _right_pos_from_pixels(self, pixel : float) -> float:
        return (pixel - 174) * 0.007126 + 45.9

    def set_slit_all(
            self,
            top_pos: float,
            bottom_pos: float,
            left_pos: float,
            right_pos: float
            ):
        """Set positions of all slits."""
        # Calls robust_device_motor_move from _PVAccessor
        self.device.top    = top_pos
        self.device.bottom = bottom_pos
        self.device.left   = left_pos
        self.device.right  = right_pos

    def set_slit_all_from_pixels(
            self,
            top    : float,
            bottom : float,
            left   : float,
            right  : float
            ) -> None:
        """Set positions of all slits calculated from image pixels."""
        # Calls robust_device_motor_move from _PVAccessor
        self.device.top    = self._top_pos_from_pixels(top)
        self.device.bottom = self._bottom_pos_from_pixels(bottom)
        self.device.left   = self._left_pos_from_pixels(left)
        self.device.right  = self._right_pos_from_pixels(right)

    def slit_positions(
            self,
            m : int = 100,
            n : int = 100
            ) -> tuple:
        """."""
        # 2 arrays of slit center positions: x and y
        raise NotImplementedError

    def _step_update_and_save(
            self,
            h5file     : HDF5File,
            slit       : str,
            step_index : int,
            window     : tuple,
            step_type  : str
            ) -> dict:
        """Update step dict with current machine state and save to HDF5."""
        (i, j, winsize) = window
        step = {
            'time'        : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'scan_name'   : "slit",
            'scan_device' : slit,
            'step'        : step_index,
            'step_row'    : i,
            'step_col'    : j,
            'window_size' : winsize,
            'state'       : step_type,
        }
        step.update(utils.snapshot_machine_state(self.cax))
        self.results.append(step)
        utils.save_step(h5file, step)

        return step

    def device_scan(
            self,
            scanargs,
            h5file,
            do_return_to_initial=False
            ) -> list:
        """Scan slit positions and return collected data.

        Args:
            scanargs             : dict with 'slit' (device), 'xpositions',
                                  'ypositions', 'sqsize', 'dtime'.
            h5file               : HDF5File instance for per-step saving
                                 (None to skip).
            do_return_to_initial : bool, whether to return to initial slit
                                   positions after scan.

        Returns:
            list of dicts, one per grid point.
        """
        slit    = scanargs['slit']
        top     = scanargs['top_pos']
        bottom  = scanargs['bottom_pos']
        left    = scanargs['left_pos']
        right   = scanargs['right_pos']
        winsize = scanargs['winsize']

        self.results = []
        t0 = time.time()

        # Record initial machine state before any movement.
        self._step_update_and_save(h5file, slit, 0,
                                   (None, None, winsize),
                                   step_type='initial')

        step_idx = 1

        for j, topp in enumerate(top):
            for i, leftp in enumerate(left):
                print(f"Step: Row {i+1}/{len(left)},"
                      f" Col {j+1}/{len(top)} -"
                      f" slit center ({leftp:.3f}, {topp:.3f})")

                self.set_slit_all(topp, bottom[j], leftp, right[i])
                time.sleep(scanargs.get('dtime', 0))

                try:
                    self._step_update_and_save(h5file, slit, step_idx,
                                               (i, j, winsize),
                                               step_type='scanning')
                    print(f" Ended step Row {i+1}, Col {j+1}"
                          " -- snapshot saved. \n")
                except Exception as err:
                    print(
                        f" Could not save step Row {i+1}, Col {j+1}:"
                        f" \n {err}\n")
                    continue
                step_idx += 1

        # Return to initial slit positions after scan if requested.
        if do_return_to_initial:
            self.set_slit_all(*scanargs['slit_initial_status'])
        try:
            self._step_update_and_save(h5file, slit, step_idx,
                                       (None, None, winsize),
                                       step_type='final')
            print(" Ended final step -- snapshot saved. \n")
        except Exception as err:
            print(f" Could not save final step: \n {err}\n")

        elapsed = (time.time() - t0) / 60
        print(f'\nElapsed time [min]: {elapsed:.2f}')
        return self.results

# ----- caustic ------- #


class CAXCausticMove():
    """Class to control caustic scan of CAX beamline."""

    def __init__(self, caxctrl : CAXCtrl):
        """Initialize CAXCausticMove with a CAXCtrl instance."""
        self.cax     = caxctrl
        self.devname = 'CAX Caustic'
        self.results : list[dict] = []

    def device_status(self) -> dict:
        """Show initial statuts of caustic motor."""
        dev_status = {'caustic': [('Z', self.cax.dvf_B1.z_mon)]}
        return dev_status

    def set_detector_pos(self, pos) -> None:
        """Set the detector position (Z) for the caustic scan."""
        # this now uses _PVAccessor's robust moving methods
        self.cax.dvf_B1.z = pos
        # !: waiting time after setting

    def get_detector_pos(self) -> float:
        """Get the current detector position (Z) for the caustic scan."""
        return self.cax.dvf_B1.z_mon

    def _step_update_and_save(
            self,
            h5file : HDF5File,
            step_index : int,
            step_type : str,
            dwelltime : float = 1,
            snapshot : int = 0
            ) -> dict:
        """Update step dict with current machine state and save to HDF5."""
        step = {
            'step'        : step_index,
            'scan_name'   : 'caustic',
            'scan_device' : 'dvf_B1',
            'scan_motor'  : 'z_pos',
            'state'       : step_type,
            'dwell_time'  : dwelltime,
            'time'        : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        step.update(utils.snapshot_machine_state(self.cax))
        utils.save_step(h5file, step, snapshot=snapshot)
        self.results.append(step)

        return step

    def device_scan(
            self,
            scanargs : dict,
            h5file   : HDF5File,
            do_return_to_initial: bool = False
            ) -> list[dict]:
        """Scan detector z position (caustic) and return collected data.

        Args:
            scanargs             : dict with 'start', 'stop', 'nsteps',
                                     'dtime'.
            h5file               : HDF5File instance for per-step saving
                                   (None to skip).
            do_return_to_initial : bool, whether to return to initial position
                                  after scan.

        Returns:
            list of dicts, one per scan step.
        """
        # List for storing results of each step, to be returned at the end.
        self.results = []
        t0 = time.time()

        # Record initial machine state before any movement.
        step0 = self._step_update_and_save(
            h5file, 0, step_type='initial'
            )

        # Scan positions.
        positions = np.linspace(
            scanargs['start'], scanargs['stop'], int(scanargs['nsteps'])
        )

        for idx, pos in enumerate(positions):
            print(f"Step: {idx+1}/{len(positions)} -"
                  f" Moving detector to z = {pos:.3f}")
            self.set_detector_pos(pos)

            print()
            try:
                for isnap in range(scanargs['nsnapshots']):
                    time.sleep(scanargs.get('dtime', 0))
                    self._step_update_and_save(
                        h5file,
                        idx+1,
                        step_type='scanning',
                        dwelltime=scanargs.get('dtime', 1),
                        snapshot=isnap+1
                        )
                    print(f"\r Step {idx+1}: snapshot {isnap+1} saved.",
                          end='', flush=True)
            except Exception as err:
                print(f" Could not save step {idx+1}: \n {err}\n")
                continue
            print()

        # Return to initial position after scan.
        idx = len(positions)
        if do_return_to_initial:
            self._return_to_initial_position(step0, h5file, idx)

        print(f"\n* Ended scanning step {idx+1}:"
              f" {scanargs['nsnapshots']} snapshots saved.")

        elapsed = (time.time() - t0) / 60
        print(f'\nElapsed time [min]: {elapsed:.2f}')
        return self.results

    def _return_to_initial_position(
            self,
            step0  : dict,
            h5file : HDF5File,
            idx    : int):
        """Return detector to its initial position recorded in step0."""
        curr_pos = self.get_detector_pos()
        while np.abs(curr_pos - step0['dvf_B1']['z_pos'][0]) > 1e-3:
            self.set_detector_pos(step0['dvf_B1']['z_pos'][0])
            curr_pos = self.get_detector_pos()

        try:
            self._step_update_and_save(
                h5file,
                idx+2,
                step_type='final'
                )
        except Exception as err:
            print(f" Could not save final step: \n {err}\n")


# ------- lens -------- #

class CAXLensMove(_PVAccessor):
    """Class to control lens scan of CAX beamline."""

    def __init__(
            self,
            caxctrl          : CAXCtrl,
            positions_number : int = 100
            ):
        """Initialize CAXLensMove instance.

        Args:
            caxctrl: CAXCtrl instance to control the beamline.
            positions_number: Number of positions to scan.
        """
        self.cax             = caxctrl
        self.devname         = 'CAX Lens'
        self.position_number = positions_number
        self.results         = []

    def get_lens_pos(self) -> float:
        """Get current lens position."""
        return self.cax.dvf_B1.lens_mon

    def set_lens_pos(self, pos: float):
        """Set lens to specified position."""
        # this now uses _PVAccessor's robust moving methods
        self.cax.dvf_B1.lens = pos
        # !: waiting time after setting

    def _step_update_and_save(
            self,
            h5file     : HDF5File,
            step_index : int,
            step_type  : str):
        """Update step dict with current machine state and save to HDF5.

        Args:
            h5file     : HDF5File instance for saving the step.
            step_index : Index of the current step.
            step_type  : Type of the step ('initial', 'scanning', 'final').

        Returns:
            dict containing the step information.
        """
        step = {
            'step'        : step_index,
            'scan_name'   : 'lens',
            'scan_device' : 'dvf_B1',
            'scan_motor'  : 'lens_pos',
            'state'       : step_type,
            'time'        : datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        step.update(utils.snapshot_machine_state(self.cax))
        utils.save_step(h5file, step)
        self.results.append(step)

        return step

    def device_scan(
            self,
            scanargs : dict,
            h5file   : HDF5File,
            do_return_to_initial : bool = False
            ) -> list:
        """Scan lens position and return collected data.

        Args:
            scanargs   : dict with 'start', 'stop', 'nsteps', 'dtime'.
            h5file     : HDF5File instance for per-step saving (None to skip).
            do_return_to_initial : bool, whether to return to the initial
                             position after the scan.

        Returns:
            list of dicts, one per scan step.
        """
        positions = np.linspace(
            scanargs['start'], scanargs['stop'], int(scanargs['nsteps'])
        )
        self.results = []
        t0 = time.time()

        # Record initial machine state before any movement.
        step0 = self._step_update_and_save(
            h5file,
            0,
            step_type='initial'
            )

        for idx, pos in enumerate(positions):
            print(f"Step {idx+1}/{len(positions)} -"
                  f" Moving lens to {pos:.3f}")
            self.set_lens_pos(pos)
            time.sleep(scanargs.get('dtime', 0))

            try:
                self._step_update_and_save(h5file, idx+1,
                                           step_type='scanning')
                print(f" Ended step {idx+1} -- snapshot saved. \n")
            except Exception as err:
                print(f" Could not save step {idx+1}: \n {err}\n")
                continue

        # Return to initial position after scan if requested.
        idx = len(positions)
        if do_return_to_initial:
            self.set_lens_pos(step0['dvf_B1']['lens_pos'][0])
            try:
                self._step_update_and_save(h5file, idx+2,
                                           step_type='final')
                print(" Ended final step -- snapshot saved. \n")
            except Exception as err:
                print(f" Could not save final step: \n {err}\n")

        elapsed = (time.time() - t0) / 60
        print(f'\nElapsed time [min]: {elapsed:.2f}')

        return self.results


class ExpTime:
    """Adjust DVF exposure time based on peak intensity in the ROI."""
    # ROI size defined for evaluation of exposure time adjustment.
    ET_ROI = 8
    ET_MIN = 0.70
    ET_MAX = 0.75
    ET_HALF = 0.5 * (ET_MIN + ET_MAX)

    def __init__(self, caxctrl : CAXCtrl):
        """Initialize device with the given DVF image processor instance."""
        self.cax = caxctrl
        self.dvf = self.cax.dvf_B1

    def set_exposure_time(self) -> None:
        """Set the exposure time for the given DVF device."""
        # Get current snapshot of the DVF device: dictionary
        # which contains 'acq_time', 'expo_time' and 'image'.
        dvf_status = utils.snapshot_dvf(self.dvf, include_imgproc=False)
        # exptime    = dvf_status['expo_time']
        img        = dvf_status['image']

        cx = round(self.dvf.roix_fit_mean)
        cy = round(self.dvf.roiy_fit_mean)
        roi = img[
            cy - self.ET_ROI : cy + self.ET_ROI,
            cx - self.ET_ROI : cx + self.ET_ROI
            ]

        # Machine limits for the integer data type.
        maxval = np.iinfo(dvf_status['image'].dtype).max

        # Compute average instead of peak value to avoid outliers.
        peak = np.average(roi)

        # Guarantee image is not saturated.
        while peak > self.ET_MAX:
            self.dvf.exposure_time /= 2
            dvf_status = utils.snapshot_dvf(self.dvf, include_imgproc=False)
            img  = dvf_status['image']
            roi  = img[
                cy - self.ET_ROI : cy + self.ET_ROI,
                cx - self.ET_ROI : cx + self.ET_ROI
                ]
            peak = np.average(roi)

        # Adjust exposure time based on the average intensity in the ROI
        # within a given tolerance.
        time_peaks = [(self.dvf.exposure_time, peak)]
        while peak > self.ET_MAX * maxval or peak < self.ET_MIN * maxval:
            # Linear scaling based on current and maximum allowed intensity.
            # OBS.: not good yet, since it can oscillate around the target
            # interval.
            # self.dvf.exposure_time = exptime * (self.ET_MAX * maxval / peak)

            # Reduce exposure time to calculate linear fitting for exposure 
            # time adjustment.
            self.dvf.exposure_time *= 0.6
            dvf_status = utils.snapshot_dvf(self.dvf, include_imgproc=False)
            img  = dvf_status['image']
            roi  = img[
                cy - self.ET_ROI : cy + self.ET_ROI,
                cx - self.ET_ROI : cx + self.ET_ROI
                ]
            peak = np.average(roi)
            time_peaks.append((self.dvf.exposure_time, peak))

            coeffs = np.polyfit(
                [tp[1] for tp in time_peaks],
                [tp[0] for tp in time_peaks], 1
                )
            timefunc = np.poly1d(coeffs)
            self.dvf.exposure_time = timefunc(self.ET_HALF * maxval)

            # Wait briefly to allow the exposure time change to take effect.
            time.sleep(0.5)

            # Take a new snapshot and recompute values.
            dvf_status = utils.snapshot_dvf(self.dvf, include_imgproc=False)
            img  = dvf_status['image']
            roi  = img[
                cy - self.ET_ROI : cy + self.ET_ROI,
                cx - self.ET_ROI : cx + self.ET_ROI
                ]
            peak = np.average(roi)
