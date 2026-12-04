"""."""

from queue import Queue as _Queue
import time as _time
import warnings as _warnings

import numpy as _np
import pandas as _pd
import matplotlib.pyplot as _plt

import pyaccel
from pymodels import si as _si
from mathphys.functions import load as _load
from siriuspy.epics import CAThread as _Thread
from siriuspy.devices import SOFB, IVU, InjCtrl, BunchbyBunch
from apsuite.asparams import (
    SI_REV_FREQ as _SI_REV_FREQ,
    SI_BEAM_ENERGY as _SI_BEAM_ENERGY,
)

from apsuite.commisslib.meas_bpms_signals import (
    AcqBPMsSignals as _BaseAcq,
    AcqBPMsSignalsParams as _BaseParams,
)
from .bumps_scans import BumpScan as _Bump, BumpScanParams as _BumpParams
from apsuite.utils import ThreadedMeasBaseClass as _BaseThreaded


class _IVUDevices:
    """Supported IVU device names."""

    IVU18_08 = 'ivu18_08'
    IVU18_14 = 'ivu18_14'

    ALL = (IVU18_08, IVU18_14)


class ImpedanceIVUMeasAllBumpsParams(_BumpParams):
    """."""

    def __init__(self):
        """."""
        super().__init__()
        self.max_bump_to_inject = 600  # [um]
        self.target_curr = 1.4  # [mA]
        self.timeout_waiting_injection = 120  # [s]

    def __str__(self):
        """."""
        stg = f'max_bump_to_inject = {self.max_bump_to_inject} [um]\n'
        stg += f'target_curr = {self.target_curr} [mA]\n'
        stg += 'timeout_waiting_injection = '
        stg += f'{self.timeout_waiting_injection} [s]\n'
        stg += super().__str__()
        return stg


class ImpedanceIVUMeasAllBumps(_Bump):
    """Acquire and analyze a complete straight-section bump scan."""

    DEVICES = _IVUDevices

    _BUMP_ATOL = 0.05  # [mm]

    def __init__(self, *, isonline=True, analysis_target_name=None):
        """Initialize a straight-section bump-scan measurement object.

        The subsection in the scan parameters defines the bump and model
        response. The optional analysis target identifies plots and results.

        Args:
            isonline (bool): Whether to create and use online devices.
            analysis_target_name (str, optional): Name used to identify the
                scan in plots and summaries. If None, the subsection identifies
                the scan. Use 'IVU18' or the installed IVU name (e.g.
                'ivu18_08') to include the measured gap.
        """
        super().__init__(
            meas_func=self._do_meas,
            isonline=isonline,
            params=ImpedanceIVUMeasAllBumpsParams(),
        )

        self.ivu_imp_meas = ImpedanceIVUMeas(isonline=isonline)

        # Measurement control.
        self._thread_loop = None
        self._stop_loop = False

        self._reset_analysis(analysis_target_name)

    @property
    def analysis_target_name(self):
        """Optional name used to identify the scan in plots and summaries."""
        return self.analysis['info']['target_device_name']

    @analysis_target_name.setter
    def analysis_target_name(self, name):
        self.analysis['info']['target_device_name'] = name

    def _reset_analysis(self, target_device_name):
        """Initialize analysis information and per-plane results for one scan."""
        self.analysis = {
            'info': {
                'target_device_name': target_device_name,
                'file_name': None,
            },
            'prepared': False,
            'finished': False,
        }
        for key in (
            'acquisition_orbit_stats',
            'orbit_stats',
            'relative_kick_fit',
            'kperp_fit',
        ):
            self.analysis[key] = {'x': None, 'y': None}

    def __str__(self):
        """."""
        info = self.analysis['info']
        stg = 'ImpedanceIVUMeasAllBumps\n'
        if info['file_name'] is not None:
            stg += f'    Source file: {info["file_name"]}\n'
        if info['target_device_name'] is not None:
            stg += f'    Analysis target: {info["target_device_name"]}\n'

        if self.analysis['finished']:
            status = 'complete'
        elif self.analysis['prepared']:
            status = 'data prepared'
        else:
            status = 'not started'
        stg += f'    Analysis: {status}\n'
        if self.analysis['prepared']:
            stg += (
                f'    Scan: {info["n_bumps"]} bumps, '
                f'{info["n_acquisitions"]} acquisitions per bump, '
                f'{info["n_bpms"]} BPMs, '
                f'{info["n_turns"]} turns per acquisition\n'
            )

        stg += '\nImpedanceIVUMeasAllBumpsParams:\n'
        stg += ''.join(
            f'    {line}\n' for line in str(self.params).splitlines()
        )
        stg += f'\n{self.ivu_imp_meas.params}'
        return stg

    @classmethod
    def _get_ivu_name(cls, subsec):
        """Return the installed IVU name for a straight section."""
        _, section_nr = cls._subsec_2_sectype_nr(subsec)
        name = f'ivu18_{section_nr:02d}'
        if name not in cls.DEVICES.ALL:
            raise ValueError(f'No supported IVU in {subsec}.')
        return name

    def stop(self):
        """."""
        super().stop()
        self._stop_loop = True

    def do_inject(self):
        """."""
        injctrl = self.devices['injctrl']
        dic = {'timeout': self.params.timeout_waiting_injection}

        injctrl.target_current = self.params.target_curr
        injctrl.accum_state = True
        if not self._call_and_wait(injctrl.wait_accum_start, **dic):
            injctrl.accum_state = False
            return False
        if not self._call_and_wait(injctrl.wait_accum_finish, **dic):
            injctrl.accum_state = False
            self._call_and_wait(injctrl.wait_accum_finish, **dic)
            return False

        # Do bunch cleaning
        bbbv = self.devices['bbbv']
        bbbv.bunch_clean.state = True
        _time.sleep(2)
        bbbv.bunch_clean.state = False
        return True

    def loop_over_gaps(self, gaps, fname_fmt=None, timeout_move_gap=30):
        """Make measurements for several IVU gaps.

        The scan subsection selects the IVU.
        Each gap measurement results in an independent measurement file.

        Args:
            gaps (list|numpy.ndarray, (N, )): gaps for which measurements will
                be made.
            fname_fmt (callable, optional): String format for the file name.
                Should be a callable that accepts two strings as arguments,
                the `ivu_name` and a string representation of the gap, and
                returns a string. Defaults to `None`. A value of `None` means
                :func:`'{:s}_gap_{:s}.pickle'.format`.
            timeout_move_gap (float, optional): Timeout for waiting for the
                IVU to reach the desired gap. Defaults to 30 seconds.

        Raises:
            ValueError: If the subsection has no supported IVU.
            TypeError: If 'fname_fmt' is not callable.
            RuntimeError: If another gap scan is already in progress.
        """
        ivu_name = self._get_ivu_name(self.params.subsec)
        fname_fmt = fname_fmt or '{:s}_gap_{:s}.pickle'.format
        if not callable(fname_fmt):
            raise TypeError('`fname_fmt` is not callable.')

        if self._thread_loop is None or not self._thread_loop.is_alive():
            self._thread_loop = _Thread(
                target=self._loop_over_gaps_thread,
                args=(ivu_name, gaps, fname_fmt, timeout_move_gap),
                daemon=True,
            )
            self._thread_loop.start()
        else:
            raise RuntimeError('A measurement is already in progress.')

    def _loop_over_gaps_thread(
        self, ivu_name, gaps, fname_fmt, timeout_move_gap
    ):
        ivu = self.ivu_imp_meas.devices[ivu_name]
        sofb = self.devices['sofb']
        for i, gap in enumerate(gaps):
            print('#' * 70)
            print(f'{i + 1:02d}/{len(gaps):02d} Gap: {gap:.3f}')
            print('    Moving IVU...')
            ivu.set_gap(gap)
            ivu.cmd_move_start()
            ivu.wait_move_start(timeout=3)
            if not ivu.wait_move_finish(timeout=timeout_move_gap):
                print('Error: IVU did not reach the desired gap.')
                return
            print('    IVU reached the desired gap.')
            print('    Injecting ...')
            self.do_inject()
            print('    Done! Correcting Orbit...')
            sofb.correct_orbit_manually(nr_iters=5, residue=4)
            print('    Done! Starting measurement...')
            self.start()
            while True:
                if self.wait_measurement(0.5):
                    if self._stop_loop:
                        self._stop_loop = False
                        print('    User Interruption. Exiting.')
                        return
                    break
            print('    Done! Saving file ...')
            gap_stg = f'{gap:.3f}'.replace('.', 'p')
            self.save_data(fname_fmt(ivu_name, gap_stg), overwrite=True)
            print('#' * 70)

    # ---------------------- auxiliary methods ----------------------

    def _create_devices(self):
        super()._create_devices()
        self.devices['injctrl'] = InjCtrl()
        self.devices['bbbv'] = BunchbyBunch(BunchbyBunch.DEVICES.V)

    def _do_meas(self, **bump):
        if self._stopevt.is_set():
            return dict()
        if abs(bump['psy']) <= self.params.max_bump_to_inject:
            print('Injecting...')
            if not self.do_inject():
                print('Injection Failed.')
            else:
                print('Injection Finished.')
        else:
            print('Bump too high. Skipping injection.')

        self.ivu_imp_meas.start()
        while True:
            if self._stopevt.is_set():
                self.ivu_imp_meas.stop()
            if self.ivu_imp_meas.wait_measurement(timeout=0.5):
                break
        return self.ivu_imp_meas.to_dict()

    def _call_meas_func(self, **bump):
        """."""
        return self.meas_func(**bump)

    def _call_and_wait(self, func, timeout=None):
        """."""
        t0_ = _time.time()
        while _time.time() - t0_ < timeout:
            if self._stopevt.is_set():
                return False
            if func(timeout=0.5):
                return True
        return False

    # --------------------------- analysis ---------------------------

    def _do_scan(self):
        """Start a bump scan with fresh analysis state."""
        self._reset_analysis(self.analysis['info']['target_device_name'])
        self.analysis['info']['subsec'] = self.params.subsec
        super()._do_scan()

    def from_dict(self, info):
        """Restore one scan and clear results from the previous scan."""
        params = info['params']
        params = params if isinstance(params, dict) else params.to_dict()
        if 'subsec' not in params:
            raise ValueError('The saved scan parameters are missing subsec.')
        result = super().from_dict(info)
        self._reset_analysis(self.analysis['info']['target_device_name'])
        self.analysis['info']['subsec'] = self.params.subsec
        return result

    def load_and_apply(self, fname):
        """Load measurement data and store the source file path."""
        result = super().load_and_apply(fname)
        self.analysis['info']['file_name'] = fname
        return result

    def _get_analysis_target(self):
        """Resolve the optional device label for the measured subsection."""
        info = self.analysis['info']
        target = info['target_device_name']
        if target is None or not target.lower().startswith('ivu'):
            return target

        subsec = info.get('subsec', self.params.subsec)
        name = self._get_ivu_name(subsec)
        if target.lower() not in (name, name.split('_')[0]):
            raise ValueError(f'IVU target {target!r} does not match {subsec}.')
        return name

    def get_measured_ivu_gap(self):
        """Return the first acquisition's gap readback for the scan IVU [mm]."""
        info = self.analysis['info']
        subsec = info.get('subsec', self.params.subsec)
        name = self._get_ivu_name(subsec)
        if isinstance(self.data, dict):
            bumps = self.data.get('bumps_data', [])
            first = bumps[0]['meas_data'] if bumps else {}
        else:
            first = self.data[0] if self.data else {}
        acquisitions = first.get('data', [])
        key = f'{name}_gap'
        if not acquisitions or key not in acquisitions[0]:
            raise ValueError(f'No measured gap for {name}.')
        return float(acquisitions[0][key])

    def _get_plot_label(self):
        """Return the scan identifier used in figure titles."""
        target = self._get_analysis_target()
        if target is None:
            return self.analysis['info'].get('subsec', self.params.subsec)
        if target.lower().startswith('ivu'):
            return (
                f'{target.upper()}, gap = {self.get_measured_ivu_gap():.2f} mm'
            )
        return target

    def _organize_bump_data(self):
        """Organize the loaded scan as one measurement dictionary per bump.

        The original saved-file 'data' attribute is replaced by a direct list
        of bump measurements. Prescribed bump settings are stored separately.
        """
        bumps_data = self.data['bumps_data']
        self.analysis['bump_settings'] = [bump['bump'] for bump in bumps_data]
        self.data = [bump['meas_data'] for bump in bumps_data]

    def _calculate_currents_and_charges(self):
        """Calculate bunch currents and charges for each acquisition.

        The BPM and turn dimensions of each bunch sum signal are averaged.
        The stored beam current is then divided between the two bunches
        according to their relative mean sum signals. The corresponding
        charges are calculated using the Sirius revolution frequency.

        Stored quantities and units:

            b1_sum_mean, b2_sum_mean, bt_sum_mean
                Mean BPM sum signals [a.u.].

            b1_curr, b2_curr, delta_curr
                Bunch currents and their difference [mA].

            b1_charge, b2_charge, delta_charge
                Bunch charges and their difference [nC].
        """
        for bump_data in self.data:
            for data_acq in bump_data['data']:
                b1_sum_mean = _np.mean(data_acq['b1_sum'])
                b2_sum_mean = _np.mean(data_acq['b2_sum'])
                bt_sum_mean = b1_sum_mean + b2_sum_mean

                stored_current = data_acq['stored_current']  # [mA]

                b1_curr = b1_sum_mean * stored_current / bt_sum_mean

                b2_curr = b2_sum_mean * stored_current / bt_sum_mean

                data_acq['b1_sum_mean'] = float(b1_sum_mean)
                data_acq['b2_sum_mean'] = float(b2_sum_mean)
                data_acq['bt_sum_mean'] = float(bt_sum_mean)

                data_acq['b1_curr'] = float(b1_curr)
                data_acq['b2_curr'] = float(b2_curr)
                data_acq['delta_curr'] = float(b1_curr - b2_curr)

                # Currents are stored in mA. The factor 1e6 converts
                # I/f_rev to nanocoulombs.
                b1_charge = 1e6 * data_acq['b1_curr'] / _SI_REV_FREQ
                b2_charge = 1e6 * data_acq['b2_curr'] / _SI_REV_FREQ

                data_acq['b1_charge'] = float(b1_charge)
                data_acq['b2_charge'] = float(b2_charge)
                data_acq['delta_charge'] = float(b1_charge - b2_charge)

    @staticmethod
    def _join_bpm_groups(
        array1, array2, bpm_indices1, bpm_indices2, return_list=False
    ):
        """Join two complementary BPM datasets in global BPM order.

        The first dimension of each input must correspond to the respective
        BPM-index array. The remaining dimensions, if present, are preserved.

        Example with numerical BPM data:

            array1.shape = (80, n_turns)
            array2.shape = (80, n_turns)

        produces:

            joined_data.shape = (160, n_turns)

        One-dimensional sequences, such as BPM-name lists, can also be
        joined and optionally returned as a Python list.

        Args:
            array1 (array-like): Data from the first BPM group.
            array2 (array-like): Data from the second BPM group.
            bpm_indices1 (array-like): Global indices of the BPMs corresponding
                to array1.
            bpm_indices2 (array-like): Global indices of the BPMs corresponding
                to array2.
            return_list (bool): Whether to return the joined data as a Python
                list instead of a NumPy array.

        Returns:
            joined_data (numpy.ndarray or list): Data from both BPM groups,
                ordered by global BPM index.

        Raises:
            ValueError: If the first dimension of one of the arrays does not
                match the corresponding number of BPM indices.
        """
        array1 = _np.asarray(array1)
        array2 = _np.asarray(array2)

        bpm_indices1 = _np.asarray(bpm_indices1, dtype=int)

        bpm_indices2 = _np.asarray(bpm_indices2, dtype=int)

        if array1.shape[0] != len(bpm_indices1):
            raise ValueError(
                'The first dimension of array1 must match '
                'the number of indices in bpm_indices1.'
            )

        if array2.shape[0] != len(bpm_indices2):
            raise ValueError(
                'The first dimension of array2 must match '
                'the number of indices in bpm_indices2.'
            )

        bpm_indices = _np.concatenate([bpm_indices1, bpm_indices2])

        joined_data = _np.concatenate([array1, array2], axis=0)

        joined_data_ordered = joined_data[_np.argsort(bpm_indices)]

        if return_list:
            return joined_data_ordered.tolist()

        return joined_data_ordered

    def _join_odd_even_acquisitions(self):
        """Join odd/even acquisition pairs into full-BPM acquisitions.

        This operation is applied only to bump measurements acquired with the
        'odd/even' strategy. Consecutive acquisitions are interpreted as
        complementary BPM groups belonging to the same physical acquisition.

        BPM-resolved arrays are concatenated and reordered by global BPM index.
        Scalar quantities calculated separately for the two BPM groups are
        averaged. Intermediate antenna-signal arrays are discarded because they
        are not used by the subsequent analysis.

        After joining, each bump data contains half as many acquisitions, with
        every acquisition containing the complete ordered BPM set. The
        acquisition metadata are updated to indicate the joined representation.

        Raises:
            ValueError: If an odd/even measurement contains an odd number of
                acquisitions and therefore cannot be paired completely.
        """
        bpm_acquisition_keys = (
            'b1_posx',
            'b1_posy',
            'b2_posx',
            'b2_posy',
        )  # Sum arrays are no longer needed after current inferences.

        scalar_keys = (
            'stored_current',
            'rf_frequency',
            'tunex',
            'tuney',
            'b1_sum_mean',
            'b2_sum_mean',
            'bt_sum_mean',
            'b1_curr',
            'b2_curr',
            'delta_curr',
            'b1_charge',
            'b2_charge',
            'delta_charge',
        )

        # Keys not explicitly joined are assumed to be:
        # - metadata
        # - quantities already containing all BPMs
        # They are copied from one of the odd/even acq.'s

        for bump_data in self.data:
            params = bump_data['params']

            if params['acq_strategy'] != 'odd/even':
                continue

            acquisitions = bump_data['data']
            joined_acquisitions = []

            if len(acquisitions) % 2 != 0:
                raise ValueError(
                    'Odd/even acquisition strategy requires '
                    'an even number of acquisitions.'
                )

            for i in range(0, len(acquisitions), 2):
                acq1 = acquisitions[i]
                acq2 = acquisitions[i + 1]

                bpm_indices1 = _np.asarray(acq1['bpm_indcs'], dtype=int)

                bpm_indices2 = _np.asarray(acq2['bpm_indcs'], dtype=int)

                # Unlisted quantities are copied from the first
                # half-acquisition.
                joined_acq = acq1.copy()

                for key in bpm_acquisition_keys:
                    joined_acq[key] = self._join_bpm_groups(
                        acq1[key], acq2[key], bpm_indices1, bpm_indices2
                    )

                joined_acq['bpm_names'] = self._join_bpm_groups(
                    acq1['bpm_names'],
                    acq2['bpm_names'],
                    bpm_indices1,
                    bpm_indices2,
                    return_list=True,
                )

                joined_acq['bpm_indcs'] = _np.sort(
                    _np.concatenate([bpm_indices1, bpm_indices2])
                )

                # Both halves correspond to the same physical acquisition.
                # Their separately estimated scalar values are averaged.
                for key in scalar_keys:
                    if key in acq1 and key in acq2:
                        joined_acq[key] = (acq1[key] + acq2[key]) / 2

                joined_acq.pop('acq_group', None)

                # Turn-by-turn sum and antenna-signal arrays are no longer
                # needed.
                for key in (
                    'b1_sum',
                    'b2_sum',
                    'bt_sum',
                    'b1_sigs',
                    'b2_sigs',
                ):
                    joined_acq.pop(key, None)

                joined_acquisitions.append(joined_acq)

            bump_data['data'] = joined_acquisitions

            params['num_acquisitions'] = len(joined_acquisitions)
            params['acquisition_mode'] = 'odd_even_joined'

    def _set_scan_metadata(self):
        """Set the common scan dimensions and BPM metadata.

        After the odd/even groups are joined, every bump must contain the
        same number of acquisitions, and every acquisition must use the
        same BPMs, in the same order, with the same number of turns.

        The BPM indices and names are taken from the measurement data.
        Their longitudinal positions are obtained from the Sirius model.

        Raises:
            ValueError: If the bumps do not share the same number of
                acquisitions, BPM-by-turn dimensions, or ordered BPM indices.
        """
        info = self.analysis['info']

        first_acq = self.data[0]['data'][0]

        info['n_bumps'] = len(self.data)
        info['n_acquisitions'] = len(self.data[0]['data'])

        first_orbit = _np.asarray(first_acq['b1_posy'])

        info['n_bpms'], info['n_turns'] = first_orbit.shape

        info['bpm_indices'] = _np.asarray(first_acq['bpm_indcs'], dtype=int)

        info['bpm_names'] = list(first_acq['bpm_names'])

        expected_shape = (info['n_bpms'], info['n_turns'])

        for bump_data in self.data:
            if len(bump_data['data']) != info['n_acquisitions']:
                raise ValueError(
                    'All bumps must contain the same number of acquisitions.'
                )

            for data_acq in bump_data['data']:
                if _np.asarray(data_acq['b1_posy']).shape != expected_shape:
                    raise ValueError(
                        'All acquisitions must have the same '
                        'BPM-by-turn shape.'
                    )

                if not _np.array_equal(
                    data_acq['bpm_indcs'], info['bpm_indices']
                ):
                    raise ValueError(
                        'All acquisitions must use the same BPM '
                        'indices in the same order.'
                    )

        model = _si.create_accelerator()

        spos = pyaccel.lattice.find_spos(model, indices='open')

        model_bpm_indices = pyaccel.lattice.find_indices(
            model, 'fam_name', 'BPM'
        )

        model_spos_bpms = _np.asarray(spos[model_bpm_indices], dtype=float)

        info['spos_bpms'] = model_spos_bpms[info['bpm_indices']]

    def _calculate_bump_values(self):
        """Calculate the measured vertical bump values.

        The two BPMs most affected by the bump scan are identified from the
        SOFB reference orbits. The measured SOFB orbit at those BPMs is then
        averaged over acquisitions for each bump configuration.

        The configuration whose mean measured orbit is closest to zero is
        used as the reference. All bump values are calculated relative to
        that configuration.

        SOFB orbit values are stored in micrometers. The resulting bump
        values are stored in millimeters.
        """
        # One SOFB reference orbit per bump configuration.
        sofb_refs = _np.asarray([
            bump_data['data'][0]['sofb_refy'] for bump_data in self.data
        ])

        # Use the first configuration as a temporary reference to identify
        # the two BPMs that respond most strongly to the bump scan.
        ref_difference = sofb_refs - sofb_refs[0]

        mean_reference_change = _np.mean(_np.abs(ref_difference), axis=0)

        bump_bpm_indices = _np.argsort(mean_reference_change)[-2:]

        # Keep the two selected BPMs in their global SOFB order.
        bump_bpm_indices = _np.sort(bump_bpm_indices)

        # For each bump, average the measured SOFB orbit over acquisitions
        # at the two selected BPMs.
        sofb_orbits = _np.asarray([
            _np.mean(
                [
                    data_acq['sofb_orby'][bump_bpm_indices]
                    for data_acq in bump_data['data']
                ],
                axis=0,
            )
            for bump_data in self.data
        ])

        # Identify the configuration whose mean orbit at the two bump BPMs
        # is closest to zero.
        mean_sofb_orbit = _np.mean(sofb_orbits, axis=1)

        reference_bump = int(_np.argmin(_np.abs(mean_sofb_orbit)))

        # Express every measured bump orbit relative to the zero-bump
        # configuration.
        bump_orbits = sofb_orbits - sofb_orbits[reference_bump]

        # Average the two BPM readings and convert from micrometers
        # to millimeters.
        self.analysis['y0'] = _np.mean(bump_orbits, axis=1) * 1e-3

        self.analysis['bump_info'] = {
            'bpm_indices': bump_bpm_indices,
            'reference_bump': reference_bump,
            'sofb_refs': sofb_refs,
            'sofb_orbits': sofb_orbits,
            'bump_orbits': bump_orbits,
        }

    def _set_mean_charge_differences(self):
        """Set the mean bunch charge difference for each bump.

        The charge difference is averaged over the joined acquisitions
        belonging to each bump configuration.

        The resulting values are stored in nanocoulombs.
        """
        self.analysis['delta_charge'] = _np.asarray([
            _np.mean([
                data_acq['delta_charge'] for data_acq in bump_data['data']
            ])
            for bump_data in self.data
        ])

    def prepare_analysis_data(self):
        """Prepare the loaded bump-scan measurement for analysis.

        Raises:
            RuntimeError: If no measurement data have been loaded.
        """
        if not self.data:
            raise RuntimeError(
                'Load measurement data before starting the analysis.'
            )

        if not self.analysis['prepared']:
            self.analysis['info'].setdefault('subsec', self.params.subsec)
            self._organize_bump_data()
            self._calculate_currents_and_charges()
            self._join_odd_even_acquisitions()
            self._set_scan_metadata()
            self._calculate_bump_values()
            self._set_mean_charge_differences()

            self.analysis['prepared'] = True

    def _calculate_orbit_statistics(self, plane='y'):
        """Calculate bunch-to-bunch orbit differences and statistics.

        The turn-by-turn orbit difference is calculated as the position of
        bunch 1 minus the position of bunch 2. The resulting temporary array
        has shape

            (n_bumps, n_acquisitions, n_bpms, n_turns).

        Acquisition-level statistics are calculated over turns and have shape

            (n_bumps, n_acquisitions, n_bpms).

        Final bump-level statistics are calculated over acquisitions and turns
        and have shape

            (n_bumps, n_bpms).

        The standard error of the final mean uses

            n_samples = n_acquisitions * n_turns.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Raises:
            ValueError: If the transverse plane is invalid.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        bunch1_key = f'b1_pos{plane}'
        bunch2_key = f'b2_pos{plane}'

        delta_orbit = _np.asarray([
            [
                data_acq[bunch1_key] - data_acq[bunch2_key]
                for data_acq in bump_data['data']
            ]
            for bump_data in self.data
        ])

        # Statistics for each acquisition, calculated over turns.
        acquisition_mean = _np.mean(delta_orbit, axis=3)

        acquisition_std = _np.std(delta_orbit, axis=3)

        info = self.analysis['info']
        acquisition_sem = acquisition_std / _np.sqrt(info['n_turns'])

        self.analysis['acquisition_orbit_stats'][plane] = {
            'mean': acquisition_mean,
            'std': acquisition_std,
            'sem': acquisition_sem,
        }

        # Final statistics for each bump, calculated over acquisitions
        # and turns.
        orbit_mean = _np.mean(delta_orbit, axis=(1, 3))

        orbit_std = _np.std(delta_orbit, axis=(1, 3))

        n_samples = info['n_acquisitions'] * info['n_turns']

        orbit_sem = orbit_std / _np.sqrt(n_samples)

        self.analysis['orbit_stats'][plane] = {
            'mean': orbit_mean,
            'std': orbit_std,
            'sem': orbit_sem,
            'n_samples': n_samples,
        }

    def get_acquisition_orbit_stats(self, plane='y', normalized=False):
        """Get orbit statistics for each acquisition.

        The statistics are calculated over turns while preserving the bump,
        acquisition and BPM dimensions. If requested, they are normalized by
        the mean bunch charge difference of each bump.

        Args:
            plane (str): Transverse plane, either "x" or "y".
            normalized (bool): Whether to normalize the orbit statistics by
                the mean bunch charge difference.

        Returns:
            stats (dict): Acquisition-level orbit statistics. The ``mean``,
                ``std`` and ``sem`` arrays have shape
                ``(n_bumps, n_acquisitions, n_bpms)``. Orbit units are
                micrometers if ``normalized`` is False and micrometers per
                nanocoulomb otherwise.

        Raises:
            ValueError: If the transverse plane is invalid.
            RuntimeError: If the acquisition statistics have not been
                calculated.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        stats = self.analysis['acquisition_orbit_stats'][plane]

        if stats is None:
            raise RuntimeError(
                f'Calculate the {plane}-plane orbit statistics first.'
            )

        if not normalized:
            return stats

        charge_scale = self.analysis['delta_charge'][:, None, None]

        return {
            'mean': stats['mean'] / charge_scale,
            'std': stats['std'] / _np.abs(charge_scale),
            'sem': stats['sem'] / _np.abs(charge_scale),
        }

    def get_orbit_stats(self, plane='y', normalized=False):
        """Get the final orbit-difference statistics.

        The statistics are calculated over acquisitions and turns for each
        bump and BPM. If requested, they are normalized by the mean bunch
        charge difference of each bump.

        Args:
            plane (str): Transverse plane, either "x" or "y".
            normalized (bool): Whether to normalize the orbit statistics by
                the mean bunch charge difference.

        Returns:
            stats (dict): Orbit-difference statistics. The ``mean``, ``std``
                and ``sem`` arrays have shape ``(n_bumps, n_bpms)``.
                Orbit units are micrometers if ``normalized`` is False and
                micrometers per nanocoulomb otherwise.

        Raises:
            ValueError: If the transverse plane is invalid.
            RuntimeError: If the orbit statistics have not been calculated.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        stats = self.analysis['orbit_stats'][plane]

        if stats is None:
            raise RuntimeError(
                f'Calculate the {plane}-plane orbit statistics first.'
            )

        if not normalized:
            return stats

        charge_scale = self.analysis['delta_charge'][:, None]

        return {
            'mean': stats['mean'] / charge_scale,
            'std': stats['std'] / _np.abs(charge_scale),
            'sem': stats['sem'] / _np.abs(charge_scale),
            'n_samples': stats['n_samples'],
        }

    def _discard_turn_by_turn_data(self):
        """Discard raw turn-by-turn arrays after storing orbit statistics."""
        turn_by_turn_keys = (
            'b1_posx',
            'b1_posy',
            'b2_posx',
            'b2_posy',
            'b1_sum',
            'b2_sum',
            'bt_sum',
            'b1_sigs',
            'b2_sigs',
        )

        for bump_data in self.data:
            for data_acq in bump_data['data']:
                for key in turn_by_turn_keys:
                    data_acq.pop(key, None)

    @staticmethod
    def _get_kick_indices(model, subsec):
        """Find the nearest finite-length element on each side of the center."""
        _, section_nr = _Bump._subsec_2_sectype_nr(subsec)
        centers = sorted(
            index
            for family in ('mia', 'mib', 'mip')
            for index in pyaccel.lattice.find_indices(
                model, 'fam_name', family
            )
        )
        if len(centers) != 20:
            raise ValueError(
                'Expected 20 straight-section centers in the model.'
            )

        center = centers[section_nr - 1]
        indices = []
        for direction in (-1, 1):
            for offset in range(1, len(model)):
                index = (center + direction * offset) % len(model)
                if model[index].length:
                    indices.append(index)
                    break
        if len(set(indices)) != 2:
            raise ValueError(
                f'Expected two finite-length elements at {subsec}.'
            )
        return indices

    @staticmethod
    def _set_element_kicks(model, kick_indices, vertical_kick):
        """Set a distributed vertical kick in the two selected elements.

        Both elements use the straight-multipole pass in the response model,
        with half the total vertical kick applied to each.

        Args:
            model: Sirius accelerator model.
            kick_indices (sequence of int): Model indices of the two elements.
            vertical_kick (float): Total vertical kick applied to the pair [rad].
        """
        kick_per_element = vertical_kick / len(kick_indices)

        for index in kick_indices:
            model[index].pass_method = 'str_mpole_symplectic4_pass'
            model[index].vkick_polynom = kick_per_element

    def _calculate_response(self, delta_vkick=5e-6):
        """Calculate the straight-section orbit response at the measured BPMs.

        The nearest finite-length elements upstream and downstream of the
        section center (mia, mib or mip) each receive half the total kick.
        The orbit response is evaluated around zero kick using the centered
        finite difference

            [orbit(+delta_vkick/2) - orbit(-delta_vkick/2)] / delta_vkick.

        The resulting horizontal and vertical orbit-response vectors are
        restricted to the BPMs used in the measurement.

        Args:
            delta_vkick (float): Difference between the positive and negative
                model kicks [rad].

        Raises:
            ValueError: If the section center or kick pair cannot be identified.
        """
        model = _si.create_accelerator()

        bpm_model_indices = pyaccel.lattice.find_indices(
            model, 'fam_name', 'BPM'
        )

        subsec = self.analysis['info']['subsec']
        kick_indices = self._get_kick_indices(model, subsec)

        try:
            self._set_element_kicks(model, kick_indices, +delta_vkick / 2)

            orbit_positive = pyaccel.tracking.find_orbit4(
                model, indices='open'
            )

            self._set_element_kicks(model, kick_indices, -delta_vkick / 2)

            orbit_negative = pyaccel.tracking.find_orbit4(
                model, indices='open'
            )

        finally:
            self._set_element_kicks(model, kick_indices, 0.0)

        orbit_difference = (
            orbit_positive[:, bpm_model_indices]
            - orbit_negative[:, bpm_model_indices]
        )

        response_x = orbit_difference[0] / delta_vkick

        response_y = orbit_difference[2] / delta_vkick

        bpm_indices = self.analysis['info']['bpm_indices']
        self.analysis['response'] = {
            'x': _np.asarray(response_x[bpm_indices], dtype=float),
            'y': _np.asarray(response_y[bpm_indices], dtype=float),
        }
        self.analysis['response_info'] = {
            'kick_indices': _np.asarray(kick_indices, dtype=int),
            'delta_vkick': float(delta_vkick),
        }

    def _fit_relative_kicks(self, plane='y'):
        """Fit the relative charge-normalized kicks.

        The charge-normalized orbit model is

            y_i = M*theta_i + background + epsilon_i,

        where one kick value is fitted for each bump configuration and the
        BPM-resolved background is common to the complete scan.

        Since a response-shaped constant can be transferred between the kicks
        and the common background, the exact identification constraint

            sum(theta_i) = 0

        is imposed through a Lagrange multiplier.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Raises:
            ValueError: If the transverse plane is invalid.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        stats = self.get_orbit_stats(plane=plane, normalized=True)

        n_bumps = self.analysis['info']['n_bumps']
        n_bpms = self.analysis['info']['n_bpms']

        orbit = stats['mean']
        orbit_error = stats['sem']
        response = self.analysis['response'][plane]

        # Stack the orbit observations from all bumps.
        values = orbit.ravel()
        sigma = orbit_error.ravel()
        weights = 1.0 / sigma**2

        # One independent response column for each bump:
        #
        # [ M  0  0 ... ]
        # [ 0  M  0 ... ]
        # [ 0  0  M ... ]
        kick_block = _np.kron(_np.eye(n_bumps), response[:, None])

        # One common BPM-resolved background:
        #
        # [ I ]
        # [ I ]
        # [ I ]
        background_block = _np.tile(_np.eye(n_bpms), (n_bumps, 1))

        # Parameter order:
        #
        # p = [theta_1, ..., theta_N, b_1, ..., b_B]
        design_matrix = _np.column_stack([kick_block, background_block])

        n_parameters = design_matrix.shape[1]

        # Exact constraint:
        #
        # theta_1 + ... + theta_N = 0
        constraint = _np.zeros((1, n_parameters))
        constraint[0, :n_bumps] = 1.0

        # Weighted normal equations.
        normal_matrix = design_matrix.T @ (weights[:, None] * design_matrix)

        normal_vector = design_matrix.T @ (weights * values)

        # Equality-constrained weighted least-squares system:
        #
        # [ A.T W A   L.T  ] [p     ] = [A.T W y]
        # [ L         0    ] [lambda]   [   0   ]
        kkt_matrix = _np.block([
            [normal_matrix, constraint.T],
            [constraint, _np.zeros((1, 1))],
        ])

        kkt_rhs = _np.concatenate([normal_vector, _np.zeros(1)])

        solution = _np.linalg.solve(kkt_matrix, kkt_rhs)

        parameters = solution[:-1]
        lagrange_multiplier = solution[-1]

        theta = parameters[:n_bumps]
        background = parameters[n_bumps:]

        # Fitted orbit model and residuals.
        model = (design_matrix @ parameters).reshape(n_bumps, n_bpms)

        residual = orbit - model

        residual_rms = _np.sqrt(_np.mean(residual**2, axis=1))

        chi2_by_bump = _np.sum((residual / orbit_error) ** 2, axis=1)

        chi2 = float(_np.sum(chi2_by_bump))

        # Independent parameters:
        #
        # n_bumps kicks + n_bpms backgrounds - one constraint.
        n_independent_parameters = n_bumps + n_bpms - 1

        dof = n_bumps * n_bpms - n_independent_parameters

        reduced_chi2 = chi2 / dof

        # Uniform diagnostic allocation of the global degrees of freedom
        # among the bump configurations.
        dof_per_bump = dof / n_bumps

        reduced_chi2_by_bump = chi2_by_bump / dof_per_bump

        # The upper-left parameter block of the inverse KKT matrix is the
        # formal constrained covariance.
        kkt_inverse = _np.linalg.inv(kkt_matrix)

        covariance_formal = kkt_inverse[:n_parameters, :n_parameters]

        theta_covariance_formal = covariance_formal[:n_bumps, :n_bumps]

        theta_err_formal = _np.sqrt(
            _np.maximum(0.0, _np.diag(theta_covariance_formal))
        )

        # Inflate each marginal kick uncertainty according to the residual
        # disagreement of its bump configuration.
        inflation_by_bump = _np.sqrt(_np.maximum(1.0, reduced_chi2_by_bump))

        theta_err = theta_err_formal * inflation_by_bump

        inflation_matrix = _np.diag(inflation_by_bump)

        theta_covariance = (
            inflation_matrix @ theta_covariance_formal @ inflation_matrix
        )

        self.analysis['relative_kick_fit'][plane] = {
            # Relative charge-normalized kicks [urad/nC].
            'theta': theta,
            'theta_err': theta_err,
            'theta_err_formal': theta_err_formal,
            'theta_covariance': theta_covariance,
            'theta_covariance_formal': theta_covariance_formal,
            # Charge-normalized common BPM background [um/nC].
            'background': background,
            # Orbit model and residuals [um/nC].
            'model': model,
            'residual': residual,
            'residual_rms': residual_rms,
            # Goodness-of-fit diagnostics.
            'chi2_by_bump': chi2_by_bump,
            'dof_per_bump': dof_per_bump,
            'reduced_chi2_by_bump': reduced_chi2_by_bump,
            'inflation_by_bump': inflation_by_bump,
            'chi2': chi2,
            'dof': dof,
            'reduced_chi2': reduced_chi2,
            # Constraint information.
            'lagrange_multiplier': lagrange_multiplier,
            'constraint_residual': float(_np.sum(theta)),
        }

    def _fit_kperp(self, plane='y'):
        """Fit the transverse kick factor directly from the orbit data.

        The charge-normalized orbit model is

            y_i = M*a*y0_i + background + epsilon_i,

        where 'a' is the charge-normalized kick slope versus measured
        vertical bump (y0_i) and the BPM-resolved background is common to
        the complete scan.

        The transverse kick factor is obtained from

            k_perp = (E/e) * a,

        with the appropriate unit conversions applied in the implementation.
        Orbit SEM values are used as the fit uncertainties.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Raises:
            ValueError: If the transverse plane is invalid.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        stats = self.get_orbit_stats(plane=plane, normalized=True)

        n_bumps = self.analysis['info']['n_bumps']
        n_bpms = self.analysis['info']['n_bpms']
        y0 = self.analysis['y0']

        orbit = stats['mean']
        orbit_error = stats['sem']
        response = self.analysis['response'][plane]

        # Stack all bump and BPM observations.
        values = orbit.ravel()
        sigma = orbit_error.ravel()
        weights = 1.0 / sigma**2

        # Response-shaped orbit contribution for every measured bump:
        #
        # [ y0_1*M ]
        # [ y0_2*M ]
        # [   ...  ]
        slope_column = (y0[:, None] * response[None, :]).ravel()

        # One common BPM-resolved background:
        #
        # [ I ]
        # [ I ]
        # [ I ]
        background_block = _np.tile(_np.eye(n_bpms), (n_bumps, 1))

        # Parameter order:
        #
        # p = [a, b_1, ..., b_B]
        design_matrix = _np.column_stack([slope_column, background_block])

        normal_matrix = design_matrix.T @ (weights[:, None] * design_matrix)

        normal_vector = design_matrix.T @ (weights * values)

        parameters = _np.linalg.solve(normal_matrix, normal_vector)

        slope = parameters[0]
        background = parameters[1:]

        # Fitted orbit model and residuals.
        model = (design_matrix @ parameters).reshape(n_bumps, n_bpms)

        residual = orbit - model

        residual_rms = _np.sqrt(_np.mean(residual**2, axis=1))

        chi2_by_bump = _np.sum((residual / orbit_error) ** 2, axis=1)

        chi2 = float(_np.sum(chi2_by_bump))

        # One slope and one background value per BPM.
        n_parameters = n_bpms + 1

        dof = n_bumps * n_bpms - n_parameters

        reduced_chi2 = chi2 / dof

        # Formal covariance of [slope, background].
        covariance_formal = _np.linalg.inv(normal_matrix)

        slope_err_formal = _np.sqrt(max(0.0, covariance_formal[0, 0]))

        # Inflate the complete covariance when the global residual
        # disagreement exceeds the orbit uncertainties.
        inflation = _np.sqrt(max(1.0, reduced_chi2))

        covariance = inflation**2 * covariance_formal

        slope_err = slope_err_formal * inflation

        # slope units: urad/(nC mm)
        # k_perp units: V/(pC m)

        # SI_BEAM_ENERGY is given in GeV. The factor 1e9 converts
        # E/e from GeV to volts, while 1e-6 accounts for the slope units.
        voltage_conversion = 1e-6 * 1e9 * _SI_BEAM_ENERGY

        kperp = voltage_conversion * slope
        kperp_err_formal = voltage_conversion * slope_err_formal
        kperp_err = voltage_conversion * slope_err

        # Represent the direct-fit line in the mean-zero convention used
        # by the relative-kick fit.
        y0_centered = y0 - _np.mean(y0)

        theta_relative_model = slope * y0_centered

        self.analysis['kperp_fit'][plane] = {
            # Direct slope [urad/(nC mm)].
            'slope': slope,
            'slope_err': slope_err,
            'slope_err_formal': slope_err_formal,
            # Relative kick line [urad/nC].
            'y0_centered': y0_centered,
            'theta_relative_model': theta_relative_model,
            # Charge-normalized common BPM background [um/nC].
            'background': background,
            # Orbit model and residuals [um/nC].
            'model': model,
            'residual': residual,
            'residual_rms': residual_rms,
            # Complete covariance of [slope, background].
            'covariance': covariance,
            'covariance_formal': covariance_formal,
            # Goodness-of-fit diagnostics.
            'chi2_by_bump': chi2_by_bump,
            'chi2': chi2,
            'dof': dof,
            'reduced_chi2': reduced_chi2,
            'inflation': inflation,
            # Transverse kick factor [V/(pC m)].
            'kperp': kperp,
            'kperp_err': kperp_err,
            'kperp_err_formal': kperp_err_formal,
        }

    def analyze(self, plane='y'):
        """Run the complete analysis of one loaded bump scan.

        The analysis is performed for the requested transverse plane(s). Raw
        turn-by-turn arrays are discarded after all requested statistics and
        fit results have been calculated. Consequently, the analysis can be
        performed only once, meaning any desired planes must be selected in
        this initial call.

        Args:
            plane (str): Transverse plane to analyze. Options are "x", "y", or
                "both". Use "both" to analyze the horizontal and vertical
                planes in the same call. Defaults to "y".

        Raises:
            ValueError: If the transverse-plane option is invalid.
        """
        if plane not in ('x', 'y', 'both'):
            raise ValueError("plane must be 'x', 'y', or 'both'.")

        if self.analysis['finished']:
            return

        planes = ('x', 'y') if plane == 'both' else (plane,)

        self.prepare_analysis_data()

        for plane_i in planes:
            self._calculate_orbit_statistics(plane=plane_i)

        self._calculate_response()

        for plane_i in planes:
            self._fit_relative_kicks(plane=plane_i)

            self._fit_kperp(plane=plane_i)

        self._discard_turn_by_turn_data()

        self.analysis['finished'] = True

    # ----------------------- plots and helpers -----------------------

    def _get_bump_index(self, bump, bump_atol=None):
        """Get the index of a measured bump configuration.

        Args:
            bump (float): Requested vertical bump value [mm].
            bump_atol (float, optional): Absolute tolerance used to match the
                requested value to the measured bump values [mm]. If None,
                use the class default.

        Returns:
            bump_index (int): Index of the matching bump configuration.

        Raises:
            ValueError: If the requested value does not identify exactly one
                measured bump configuration.
        """
        y0 = self.analysis['y0']

        if bump_atol is None:
            bump_atol = self._BUMP_ATOL

        matches = _np.flatnonzero(
            _np.isclose(y0, float(bump), rtol=0.0, atol=bump_atol)
        )

        if len(matches) != 1:
            raise ValueError(
                f'Expected one measured bump near {bump:.3f} mm, '
                f'but found {len(matches)}.'
            )

        return int(matches[0])

    def plot_currents_vs_acquisition(
        self, bumps=None, bump_atol=None, axes=None
    ):
        """Plot mean bunch currents versus acquisition index.

        Args:
            bumps (float or sequence of float, optional): Measured bump values
                to plot [mm]. If None, plot every bump configuration.
            bump_atol (float, optional): Absolute tolerance used to match
                requested and measured bump values [mm].
            axes (sequence of matplotlib.axes.Axes, optional): Two axes for
                bunches 1 and 2. If None, create a new figure.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            axes (numpy.ndarray): Axes for bunches 1 and 2.
        """
        y0 = self.analysis['y0']

        if bumps is None:
            bump_indices = _np.argsort(y0)

        else:
            if _np.isscalar(bumps):
                bumps = [bumps]

            bump_indices = [
                self._get_bump_index(bump, bump_atol=bump_atol)
                for bump in bumps
            ]

        if axes is None:
            fig, axes = _plt.subplots(1, 2, figsize=(13, 5), sharex=True)
        else:
            axes = _np.asarray(axes)
            fig = axes[0].figure

        for bump_index in bump_indices:
            acquisitions = self.data[bump_index]['data']
            acquisition_indices = _np.arange(len(acquisitions))

            label = rf'$y_{{\mathrm{{bump}}}}$ = {y0[bump_index]:.2f} mm'

            color = None

            for bunch, ax in enumerate(axes, start=1):
                currents = _np.asarray([
                    data_acq[f'b{bunch}_curr'] for data_acq in acquisitions
                ])

                (line,) = ax.plot(
                    acquisition_indices,
                    currents,
                    '.-',
                    color=color,
                    label=label,
                )

                # Use the same bump color in both panels.
                color = line.get_color()

        for bunch, ax in enumerate(axes, start=1):
            ax.set_title(f'Bunch {bunch}')
            ax.set_xlabel('Acquisition index')
            ax.set_ylabel('Current [mA]')
            ax.grid()

        fig.suptitle(
            f'Mean bunch currents per acquisition\n{self._get_plot_label()}'
        )

        axes[1].legend(loc='center left', bbox_to_anchor=(1.02, 0.5))

        fig.tight_layout()

        return fig, axes

    def plot_acquisition_means(
        self,
        bump,
        acquisitions=None,
        plane='y',
        normalized=False,
        error='sem',
        bump_atol=None,
        ax=None,
    ):
        """Plot mean orbit-difference profiles for selected acquisitions.

        The bump configuration is selected by its measured bump value. Each
        acquisition profile is the bunch-to-bunch orbit difference averaged
        over turns.

        Args:
            bump (float): Measured bump value to use for the plot [mm].
            acquisitions (int or sequence of int, optional): Acquisition
                indices to plot. If None, plot every acquisition.
            plane (str): Transverse plane, either "x" or "y".
            normalized (bool): Whether to normalize the orbit profiles by the
                mean bunch charge difference.
            error (str, optional): Error bars to display. Use "std", "sem",
                or None.
            bump_atol (float, optional): Absolute tolerance used to match the
                requested and measured bump values [mm].
            ax (matplotlib.axes.Axes, optional): Axes in which to draw. If
                None, create a new figure and axes.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            ax (matplotlib.axes.Axes): Plot axes.

        Raises:
            ValueError: If the plane or uncertainty type is invalid.
            IndexError: If an acquisition index is outside the valid range.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        if error not in (None, 'std', 'sem'):
            raise ValueError("error must be None, 'std', or 'sem'.")

        bump_index = self._get_bump_index(bump, bump_atol=bump_atol)

        stats = self.get_acquisition_orbit_stats(
            plane=plane, normalized=normalized
        )

        n_acquisitions = self.analysis['info']['n_acquisitions']
        spos_bpms = self.analysis['info']['spos_bpms']
        y0 = self.analysis['y0']

        if acquisitions is None:
            acquisitions = range(n_acquisitions)
        elif _np.isscalar(acquisitions):
            acquisitions = [int(acquisitions)]
        else:
            acquisitions = list(acquisitions)

        invalid_acquisitions = [
            acq for acq in acquisitions if not 0 <= acq < n_acquisitions
        ]

        if invalid_acquisitions:
            raise IndexError(
                'Acquisition indices outside the valid range: '
                f'{invalid_acquisitions}.'
            )

        if ax is None:
            fig, ax = _plt.subplots(figsize=(10, 5))
        else:
            fig = ax.figure

        for acq in acquisitions:
            mean = stats['mean'][bump_index, acq]

            if error is None:
                ax.plot(
                    spos_bpms,
                    mean,
                    '.-',
                    alpha=0.6,
                    label=f'Acquisition {acq}',
                )

            else:
                ax.errorbar(
                    spos_bpms,
                    mean,
                    yerr=stats[error][bump_index, acq],
                    marker='.',
                    linestyle='-',
                    capsize=2,
                    alpha=0.6,
                    label=f'Acquisition {acq}',
                )

        plane_name = {'x': 'Horizontal', 'y': 'Vertical'}[plane]

        unit = r'$\mu$m/nC' if normalized else r'$\mu$m'

        ax.set_title(
            f'{plane_name} orbit difference by acquisition\n'
            f'{self._get_plot_label()}, '
            rf'$y_{{\mathrm{{bump}}}}$ = {y0[bump_index]:.2f} mm'
        )

        ax.set_xlabel('BPM longitudinal position [m]')

        ax.set_ylabel(
            rf'$\langle\Delta {plane}\rangle_{{\rm turns}}$ '
            f'[{unit}]'
        )

        ax.grid()

        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

        fig.tight_layout()

        return fig, ax

    def plot_mean_orbits(
        self,
        bumps=None,
        ref_bump=None,
        plane='y',
        normalized=False,
        error='sem',
        bump_atol=None,
        ax=None,
    ):
        """Plot mean orbit-difference profiles for selected bumps.

        The profiles are averaged over acquisitions and turns. If a reference
        bump is provided, its mean orbit profile is subtracted from every
        selected bump profile.

        Args:
            bumps (float or sequence of float, optional): Measured bump values
                to plot [mm]. If None, plot every bump configuration.
            ref_bump (float, optional): Measured bump value of the reference
                configuration [mm]. If None, plot the absolute mean profiles.
            plane (str): Transverse plane, either "x" or "y".
            normalized (bool): Whether to normalize the orbit statistics by
                the mean bunch charge difference.
            error (str, optional): Error bars to display. Use "std", "sem",
                or None.
            bump_atol (float, optional): Absolute tolerance used to match the
                requested and measured bump values [mm].
            ax (matplotlib.axes.Axes, optional): Axes in which to draw. If
            None, create a new figure and axes.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            ax (matplotlib.axes.Axes): Plot axes.

        Raises:
            ValueError: If the plane or uncertainty type is invalid.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        if error not in (None, 'std', 'sem'):
            raise ValueError("error must be None, 'std', or 'sem'.")

        stats = self.get_orbit_stats(plane=plane, normalized=normalized)

        spos_bpms = self.analysis['info']['spos_bpms']
        y0 = self.analysis['y0']

        if bumps is None:
            bump_indices = _np.argsort(y0)

        else:
            if _np.isscalar(bumps):
                bumps = [bumps]

            bump_indices = [
                self._get_bump_index(bump, bump_atol=bump_atol)
                for bump in bumps
            ]

        if ref_bump is None:
            ref_index = None

        else:
            ref_index = self._get_bump_index(ref_bump, bump_atol=bump_atol)

            mean_ref = stats['mean'][ref_index]

            if error is not None:
                error_ref = stats[error][ref_index]

        if ax is None:
            fig, ax = _plt.subplots(figsize=(10, 5))
        else:
            fig = ax.figure

        for bump_index in bump_indices:
            mean = stats['mean'][bump_index]

            if error is not None:
                orbit_error = stats[error][bump_index]

            if ref_index is None:
                mean_plot = mean

                if error is not None:
                    error_plot = orbit_error

            else:
                mean_plot = mean - mean_ref

                if error is not None:
                    if bump_index == ref_index:
                        error_plot = _np.zeros_like(orbit_error)
                    else:
                        error_plot = _np.sqrt(orbit_error**2 + error_ref**2)

            label = rf'$y_{{\mathrm{{bump}}}}$ = {y0[bump_index]:.2f} mm'

            if error is None:
                ax.plot(spos_bpms, mean_plot, '.-', alpha=0.7, label=label)

            else:
                ax.errorbar(
                    spos_bpms,
                    mean_plot,
                    yerr=error_plot,
                    marker='.',
                    linestyle='-',
                    capsize=2,
                    alpha=0.7,
                    label=label,
                )

        plane_name = {'x': 'Horizontal', 'y': 'Vertical'}[plane]

        unit = r'$\mu$m/nC' if normalized else r'$\mu$m'

        if ref_index is None:
            title = (
                f'{plane_name} mean orbit difference between bunches\n'
                f'{self._get_plot_label()}'
            )

            ylabel = (
                rf'$\langle\Delta {plane}\rangle_'
                rf'{{\rm acqs,turns}}$ [{unit}]'
            )

        else:
            title = (
                f'{plane_name} reference-subtracted orbit difference\n'
                f'{self._get_plot_label()}, '
                rf'$y_{{\mathrm{{bump}},\mathrm{{ref}}}}$ = '
                f'{y0[ref_index]:.2f} mm'
            )

            ylabel = (
                rf'$\langle\Delta {plane}\rangle'
                rf'-\langle\Delta {plane}\rangle_'
                rf'{{\rm ref}}$ [{unit}]'
            )

        ax.set_title(title)
        ax.set_xlabel('BPM longitudinal position [m]')
        ax.set_ylabel(ylabel)
        ax.grid()

        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)

        fig.tight_layout()

        return fig, ax

    def plot_theta_fit(self, plane='y', ax=None):
        """Plot the relative kicks and the direct kick-factor model.

        The points are the relative charge-normalized kicks obtained from
        the constrained fit, where their sum is fixed to zero.

        The line is obtained from the direct orbit fit and is represented
        using the same mean-zero convention:

            theta_model = slope * (y0 - mean(y0)).

        Args:
            plane (str): Transverse plane, either "x" or "y".
            ax (matplotlib.axes.Axes, optional): Axes in which to draw.
                If None, create a new figure and axes.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            ax (matplotlib.axes.Axes): Plot axes.

        Raises:
            ValueError: If the transverse plane is invalid.
            RuntimeError: If the relative-kick or direct kick-factor fit
                has not been calculated.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        relative_fit = self.analysis['relative_kick_fit'][plane]
        global_fit = self.analysis['kperp_fit'][plane]

        if relative_fit is None:
            raise RuntimeError(f'Fit the {plane}-plane relative kicks first.')

        if global_fit is None:
            raise RuntimeError(f'Fit the {plane}-plane kick factor first.')

        y0 = self.analysis['y0']

        theta = relative_fit['theta']
        theta_err = relative_fit['theta_err']

        slope = global_fit['slope']
        slope_err = global_fit['slope_err']

        y0_mean = _np.mean(y0)

        y0_fit = _np.linspace(_np.min(y0), _np.max(y0), 200)

        y0_fit_centered = y0_fit - y0_mean

        theta_model = slope * y0_fit_centered

        # Uncertainty propagated from the fitted slope.
        theta_model_err = _np.abs(y0_fit_centered) * slope_err

        if ax is None:
            fig, ax = _plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure

        ax.errorbar(
            y0,
            theta,
            yerr=theta_err,
            marker='o',
            linestyle='none',
            markersize=6,
            capsize=4,
            label='Relative kick estimates',
        )

        ax.plot(
            y0_fit,
            theta_model,
            '-',
            linewidth=1.8,
            label='Direct kick-factor fit',
        )

        ax.fill_between(
            y0_fit,
            theta_model - theta_model_err,
            theta_model + theta_model_err,
            alpha=0.2,
            label=r'Fit uncertainty ($1\sigma$)',
        )

        ax.axhline(0, color='black', linestyle='--', linewidth=1.0)

        plane_name = {'x': 'Horizontal', 'y': 'Vertical'}[plane]

        ax.set_title(
            f'{plane_name} relative kick fit\n'
            f'{self._get_plot_label()}, '
            rf'$k_\perp$ = {global_fit["kperp"]:.2f}'
            rf'$\pm${global_fit["kperp_err"]:.2f} V/(pC m)'
        )

        ax.set_xlabel(r'Measured bump $y_{{\mathrm{{bump}}}}$ [mm]')

        ax.set_ylabel(
            rf'Relative $\hat{{\theta}}_{plane}$ '
            r'[$\mu$rad/nC]'
        )

        ax.grid()
        ax.legend()

        fig.tight_layout()

        return fig, ax

    def plot_orbit_fit(
        self,
        bump,
        ref_bump=0.0,
        plane='y',
        normalized=False,
        model='global',
        error='sem',
        bump_atol=None,
        ax=None,
    ):
        """Plot a reference-subtracted orbit and its fitted model.

        The measured orbit of the reference bump is subtracted from the
        selected bump orbit. The resulting orbit difference is compared with
        either the relative kick estimates or the direct kick-factor model.

        Args:
            bump (float): Measured bump value to plot [mm].
            ref_bump (float): Measured bump value used as reference [mm].
                Defaults to 0.0.
            plane (str): Transverse plane, either "x" or "y".
            normalized (bool): Whether to plot charge-normalized orbit
                differences. If True, orbit units are micrometers per
                nanocoulomb. Otherwise, orbit units are micrometers.
            model (str): Model used to predict the kick-induced orbit. Use
                "relative" or "global".
            error (str): Orbit uncertainty to display, either "std" or "sem".
            bump_atol (float, optional): Absolute tolerance used to match the
                requested and measured bump values [mm].
            ax (matplotlib.axes.Axes, optional): Axes in which to draw. If
                None, create a new figure and axes.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            ax (matplotlib.axes.Axes): Plot axes.

        Raises:
            ValueError: If the plane, model or uncertainty type is invalid.
            RuntimeError: If the requested fit has not been calculated.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        if model not in ('relative', 'global'):
            raise ValueError("model must be 'relative' or 'global'.")

        if error not in ('std', 'sem'):
            raise ValueError("error must be 'std' or 'sem'.")

        bump_index = self._get_bump_index(bump, bump_atol=bump_atol)

        ref_index = self._get_bump_index(ref_bump, bump_atol=bump_atol)

        stats = self.get_orbit_stats(plane=plane, normalized=False)

        spos_bpms = self.analysis['info']['spos_bpms']
        y0 = self.analysis['y0']

        orbit = stats['mean'][bump_index]
        orbit_ref = stats['mean'][ref_index]

        orbit_error = stats[error][bump_index]
        orbit_error_ref = stats[error][ref_index]

        charge = self.analysis['delta_charge'][bump_index]
        charge_ref = self.analysis['delta_charge'][ref_index]

        if normalized:
            orbit_plot = orbit / charge - orbit_ref / charge_ref

            error_plot = _np.sqrt(
                (orbit_error / _np.abs(charge)) ** 2
                + (orbit_error_ref / _np.abs(charge_ref)) ** 2
            )

            orbit_unit = r'$\mu$m/nC'
            kick_unit = r'$\mu$rad/nC'

        else:
            # Scale the reference measurement to the charge difference
            # of the selected bump before subtraction.
            charge_scale = charge / charge_ref

            orbit_plot = orbit - charge_scale * orbit_ref

            error_plot = _np.sqrt(
                orbit_error**2 + (charge_scale * orbit_error_ref) ** 2
            )

            orbit_unit = r'$\mu$m'
            kick_unit = r'$\mu$rad'

        if model == 'relative':
            fit = self.analysis['relative_kick_fit'][plane]

            if fit is None:
                raise RuntimeError(
                    f'Fit the {plane}-plane relative kicks first.'
                )

            theta = fit['theta']
            theta_covariance = fit['theta_covariance']

            # Relative kicks are already normalized by charge.
            theta_difference = theta[bump_index] - theta[ref_index]

            # Variance of theta_i - theta_ref, including their covariance.
            theta_difference_var = (
                theta_covariance[bump_index, bump_index]
                + theta_covariance[ref_index, ref_index]
                - 2.0 * theta_covariance[bump_index, ref_index]
            )

            theta_difference_err = _np.sqrt(max(0.0, theta_difference_var))

            model_label = 'Relative-kick model'

        else:
            fit = self.analysis['kperp_fit'][plane]

            if fit is None:
                raise RuntimeError(f'Fit the {plane}-plane kick factor first.')

            delta_y0 = y0[bump_index] - y0[ref_index]

            theta_difference = fit['slope'] * delta_y0

            theta_difference_err = _np.abs(delta_y0) * fit['slope_err']

            model_label = 'Direct kick-factor model'

        if normalized:
            theta_model = theta_difference
            theta_model_err = theta_difference_err

        else:
            theta_model = charge * theta_difference

            theta_model_err = _np.abs(charge) * theta_difference_err

        fitted_orbit = theta_model * self.analysis['response'][plane]

        if ax is None:
            fig, ax = _plt.subplots(figsize=(10, 5))
        else:
            fig = ax.figure

        ax.errorbar(
            spos_bpms,
            orbit_plot,
            yerr=error_plot,
            marker='.',
            linestyle='none',
            capsize=2,
            alpha=0.6,
            label='Reference-subtracted measurement',
        )

        ax.plot(
            spos_bpms,
            fitted_orbit,
            '-',
            linewidth=1.8,
            label=(
                rf'{model_label}: '
                rf'$\Delta\theta={theta_model:.3f}'
                rf'\pm{theta_model_err:.3f}$ '
                f'{kick_unit}'
            ),
        )

        ax.axhline(0.0, color='black', linestyle='--', linewidth=1.0)

        plane_name = {'x': 'Horizontal', 'y': 'Vertical'}[plane]

        ax.set_title(
            f'{plane_name} measured and fitted orbit difference\n'
            f'{self._get_plot_label()}, '
            rf'$y_{{\mathrm{{bump}}}}$ = {y0[bump_index]:.2f} mm, '
            rf'$y_{{\mathrm{{bump}},\mathrm{{ref}}}}$ = '
            f'{y0[ref_index]:.2f} mm'
        )

        ax.set_xlabel('BPM longitudinal position [m]')

        ax.set_ylabel(
            rf'Reference-subtracted $\Delta {plane}$ '
            f'[{orbit_unit}]'
        )

        ax.grid()
        ax.legend()

        fig.tight_layout()

        return fig, ax

    def get_analysis_summary(self, plane='y'):
        """Return the main results of the analyzed bump scan.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Returns:
            summary (dict): Measurement identification, scan dimensions and
                principal fit results.

        Raises:
            ValueError: If the transverse plane is invalid.
            RuntimeError: If the requested plane was not analyzed.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        relative_fit = self.analysis['relative_kick_fit'][plane]
        kperp_fit = self.analysis['kperp_fit'][plane]

        if relative_fit is None or kperp_fit is None:
            raise RuntimeError(f'The {plane}-plane analysis is not available.')

        relative_error = (
            _np.abs(kperp_fit['kperp_err'] / kperp_fit['kperp'])
            if not _np.isclose(kperp_fit['kperp'], 0.0)
            else _np.nan
        )

        info = self.analysis['info']
        identity = {'subsec': info['subsec'], 'file_name': info['file_name']}
        target = self._get_analysis_target()
        if target is not None:
            identity['target_device_name'] = target
            if target.lower().startswith('ivu'):
                identity['gap [mm]'] = self.get_measured_ivu_gap()

        return {
            **identity,
            'plane': plane,
            'n_bumps': info['n_bumps'],
            'n_acquisitions': info['n_acquisitions'],
            'n_bpms': info['n_bpms'],
            'n_turns': info['n_turns'],
            'slope [urad/(nC mm)]': kperp_fit['slope'],
            'slope error [urad/(nC mm)]': kperp_fit['slope_err'],
            'slope formal error [urad/(nC mm)]': (
                kperp_fit['slope_err_formal']
            ),
            'kperp [V/(pC m)]': kperp_fit['kperp'],
            'kperp error [V/(pC m)]': kperp_fit['kperp_err'],
            'kperp formal error [V/(pC m)]': (kperp_fit['kperp_err_formal']),
            'relative error [%]': 100.0 * relative_error,
            'error inflation factor': kperp_fit['inflation'],
            'chi2': kperp_fit['chi2'],
            'reduced chi2': kperp_fit['reduced_chi2'],
            'dof': kperp_fit['dof'],
            'relative-kick reduced chi2': (relative_fit['reduced_chi2']),
            'kick-constraint residual [urad/nC]': (
                relative_fit['constraint_residual']
            ),
        }


class ImpedanceIVUMeasParams(_BaseParams):
    """."""

    ADC_NSAMPLES_PER_TURN = 382
    HARM_NUM = 864

    def __init__(self):
        """."""
        super().__init__()
        self.acq_strategy = 'odd/even'  # 'all' or 'odd/even'
        self.num_acquisitions = 10
        self.save_raw_data = False
        self.num_buckets_to_process = 2
        self._nrturns = 0
        self.nrturns = 1000
        self.bucket_hi_charge = 1
        self.bucket_lo_charge = 530
        self.acq_rate = 'ADCSwp'
        self.signals2acq = 'ABCD'
        self.timeout = 10
        self.do_pulse_evg = True
        self.event_mode = 'External'
        self.timing_event = 'Study'

    def __str__(self):
        """."""
        stg = 'AcqBPMsSignalsParams:\n'
        stg += ''.join([f'    {l}\n' for l in super().__str__().splitlines()])
        stg += '\nImpedanceIVUMeasParams:\n'
        stg += f'    acq_strategy = {self.acq_strategy}   '
        stg += "('all', 'odd/even')\n"
        stg += f'    num_acquisitions = {self.num_acquisitions}\n'
        stg += f'    save_raw_data = {self.save_raw_data}\n'
        stg += f'    num_buckets_to_process = {self.num_buckets_to_process}\n'
        stg += f'    nrturns = {self.nrturns}\n'
        stg += '\n    RF buckets used to locate the two bunches during'
        stg += ' analysis:\n'
        stg += f'    bucket_hi_charge = {self.bucket_hi_charge}\n'
        stg += f'    bucket_lo_charge = {self.bucket_lo_charge}\n'
        return stg

    @property
    def nrturns(self):
        """."""
        return self._nrturns

    @nrturns.setter
    def nrturns(self, val):
        self._nrturns = int(val)
        self.nrpoints_after = self.nrturns * self.ADC_NSAMPLES_PER_TURN
        self.nrpoints_before = 0


class ImpedanceIVUMeas(_BaseThreaded, _BaseAcq):
    """."""

    # position, in ADC samples, to put the max. amplitude of the first bunch:
    BUN1_OFFSET = 50
    # Window, in ADC samples, where RMS to estimate bunch ampl. is calculated.
    # These values were determined during machine studies, by looking at the
    # typical antenna waveform induced by a single bunch.
    WINDOW_RMS = (-10, 20)

    def __init__(self, isonline=True):
        """."""
        _BaseThreaded.__init__(self, isonline=isonline, target=self._measure)
        _BaseAcq.__init__(self, isonline=self.isonline)
        self.params = ImpedanceIVUMeasParams()
        self._data_to_proc = _Queue()
        self._data_processed = []
        self._thread_proc_data = None

    def create_devices(self, bpmnames=None):
        """."""
        _BaseAcq.create_devices(self, bpmnames=bpmnames)
        self.devices['sofb'] = SOFB(SOFB.DEVICES.SI)
        self.devices['ivu18_08'] = IVU(IVU.DEVICES.IVU18_08SB)
        self.devices['ivu18_14'] = IVU(IVU.DEVICES.IVU18_14SB)

    def get_data(self):
        """."""
        data = super().get_data()
        data['bpm_names'] = [b.devname for b in self.devices['fambpms'].bpms]
        bns = self.devices['fambpms'].bpm_names
        data['bpm_indcs'] = _np.array([
            bns.index(b) for b in data['bpm_names']
        ])
        data['sofb_refx'] = self.devices['sofb'].refx
        data['sofb_refy'] = self.devices['sofb'].refy
        data['sofb_orbx'] = self.devices['sofb'].orbx
        data['sofb_orby'] = self.devices['sofb'].orby
        data['sofb_bpmxenbl'] = self.devices['sofb'].bpmxenbl
        data['sofb_bpmyenbl'] = self.devices['sofb'].bpmyenbl
        data['sofb_nr_points'] = self.devices['sofb'].nr_points
        data['sofb_kickch'] = self.devices['sofb'].kickch
        data['sofb_kickcv'] = self.devices['sofb'].kickcv
        data['sofb_kickrf'] = self.devices['sofb'].kickrf
        data['ivu18_08_gap'] = self.devices['ivu18_08'].gap
        data['ivu18_14_gap'] = self.devices['ivu18_14'].gap
        return data

    def load_and_apply(self, fname: str):
        """."""
        return _BaseThreaded.load_and_apply(self, fname)

    load_and_apply.__doc__ = _BaseThreaded.load_and_apply.__doc__

    def process_data(self, idcs_to_discard=None):
        """."""
        idcs_to_discard = idcs_to_discard or []
        data = self.data
        if isinstance(data, dict):
            data = [data]
        for i, dt in enumerate(data):
            if i in idcs_to_discard:
                continue
            dic = self._proc_single_data(dt)
            dt.update(dic)

    def calc_delta_orbit_2_bunches(self):
        """Calculate orbit variation between the two stored bunches.

        Returns:
            dorb: orbit deviation between the two stored bunches.
            orb1: orbit of the first stored bunch.
            orb2: orbit of the second stored bunch.

        Raises:
            RuntimeError: If there is no data acquired.
            RuntimeError: If data is not processed yet.
        """
        if not self.data:
            raise RuntimeError('Get data First.')
        orb1, orb2 = [], []
        for dt in self.data:
            if 'b1_posx' not in dt or 'b2_posx' not in dt:
                raise RuntimeError(
                    'Missing bunch positions in data. Process data first.'
                )
            orb1.append(_np.vstack([dt['b1_posx'], dt['b1_posy']]))
            orb2.append(_np.vstack([dt['b2_posx'], dt['b2_posy']]))
        orb1 = _np.array(orb1)
        orb2 = _np.array(orb2)
        dorb = orb1 - orb2
        return dorb, orb1, orb2

    def calc_current_2_bunches(self):
        """Calculate current of the two stored bunches.

        Returns:
            curr1: current of the first stored bunch.
            curr2: current of the second stored bunch.

        Raises:
            RuntimeError: If there is no data acquired.
            RuntimeError: If data is not processed yet.

        """
        if not self.data:
            raise RuntimeError('Get data First.')
        curr1, curr2 = [], []
        for dt in self.data:
            if 'b1_curr' not in dt or 'b2_curr' not in dt:
                raise RuntimeError(
                    'Missing bunch currents in data. Process data first.'
                )
            curr1.append(dt['b1_curr'])
            curr2.append(dt['b2_curr'])
        curr1 = _np.array(curr1)
        curr2 = _np.array(curr2)
        return curr1, curr2

    def calc_sum_signal_2_bunches(self):
        """Calculate the sum signal of the two stored bunches.

        Returns:
            sumt: sum signal of the two bunches.
            sum1: sum signal of the first stored bunch.
            sum2: sum signal of the second stored bunch.

        Raises:
            RuntimeError: If there is no data acquired.
            RuntimeError: If data is not processed yet.

        """
        if not self.data:
            raise RuntimeError('Get data First.')
        sumt, sum1, sum2 = [], [], []
        for dt in self.data:
            if 'b1_sum' not in dt or 'b2_sum' not in dt:
                raise RuntimeError(
                    'Missing sum signals in data. Process data first.'
                )
            sumt.append(dt['bt_sum'])
            sum1.append(dt['b1_sum'])
            sum2.append(dt['b2_sum'])
        sumt = _np.array(sumt)
        sum1 = _np.array(sum1)
        sum2 = _np.array(sum2)
        return sumt, sum1, sum2

    def calc_sofb_orbit(self, isref=False):
        """Calculate the SOFB orbit.

        Returns:
            orb: The SOFB orbit.

        Raises:
            RuntimeError: If there is no data acquired.
            RuntimeError: If data is not processed yet.
        """
        if not self.data:
            raise RuntimeError('Get data First.')
        orb = []
        prop = 'sofb_' + ('ref' if isref else 'orb')
        for dt in self.data:
            orb.append(_np.hstack([dt[prop + 'x'], dt[prop + 'y']]))
        return _np.vstack(orb).T

    # ---------------------- private methods ----------------------

    def _measure(self):
        fambpms = self.devices['fambpms']
        bpms = fambpms.bpms
        grp_slcs = [slice(None, None)]
        if self.params.acq_strategy.startswith('odd'):
            print(
                "Acquisition strategy 'odd/even' identified. "
                'Breaking BPMs in two groups.'
            )
            grp_slcs = [slice(0, None, 2), slice(1, None, 2)]

        self._data_processed = []
        self._thread_proc_data = _Thread(
            target=self._process_data_in_thread, daemon=True
        )
        self._thread_proc_data.start()

        try:
            for i in range(self.params.num_acquisitions):
                print(
                    'Acquisition '
                    f'{i + 1:02d}/{self.params.num_acquisitions:02d}'
                )
                if self._stopevt.is_set():
                    break
                for grp, slc in enumerate(grp_slcs):
                    if len(grp_slcs) > 1:
                        print(f'    acquiring BPMs group {grp}...')
                    fambpms.bpms = bpms[slc]
                    if self._stopevt.is_set():
                        break
                    self.acquire_data()
                    self.data['acq_group'] = grp
                    self._data_to_proc.put(self.data)
        except Exception:
            fambpms.bpms = bpms
            print('Problem with acquisition. Interrupting!')
            return
        fambpms.bpms = bpms
        print('Acquisitions ended. Processing data...')
        self._data_to_proc.put(None)
        self._thread_proc_data.join()
        self.data = self._data_processed
        print('Finished!')

    def _process_data_in_thread(self):
        while not self._stopevt.is_set():
            dtm = self._data_to_proc.get()
            if not dtm:
                break
            prc = self._proc_single_data(dtm)
            self._filter_data_to_save(dtm)
            dtm.update(prc)
            self._data_processed.append(dtm)

    def _filter_data_to_save(self, dtm):
        if self.params.save_raw_data:
            return
        for ant in 'abcd':
            dtm.pop('ampl' + ant)

    def _proc_single_data(self, data):
        """."""
        of1 = self.BUN1_OFFSET
        winn, winp = self.WINDOW_RMS
        nbuc2proc = self.params.num_buckets_to_process
        bhigh = self.params.bucket_hi_charge
        blow = self.params.bucket_lo_charge
        nsamp_pturn = ImpedanceIVUMeasParams.ADC_NSAMPLES_PER_TURN
        hnum = ImpedanceIVUMeasParams.HARM_NUM

        of2 = int(abs(blow - bhigh) / hnum * nsamp_pturn) + of1
        slcs = [slice(of1 + winn, of1 + winp), slice(of2 + winn, of2 + winp)]

        raw_arrays = [data[f'ampl{ant}'] for ant in 'abcd']

        nsamp2keep, nbpms = raw_arrays[0].shape
        nturns, _ = divmod(nsamp2keep, nsamp_pturn)
        turn_start = _np.arange(nturns, dtype=_np.intp) * nsamp_pturn

        # Create the bases of the windows to select data.
        window_bases = []
        for slc in slcs[:nbuc2proc]:
            window_pos = _np.arange(*slc.indices(nsamp_pturn), dtype=_np.intp)
            window_bases.append(turn_start[:, None] + window_pos[None, :])

        bpm_idx = _np.arange(nbpms)[..., None, None]
        bucket_sigs = [[] for _ in range(nbuc2proc)]

        for raw in raw_arrays:
            # raw has shape (samples, BPMs).
            ant_amax = _np.abs(raw[:nsamp_pturn]).argmax(axis=0)
            shift = ant_amax.astype(_np.intp, copy=False) - of1

            for sigs, base in zip(bucket_sigs, window_bases):
                # Shape: (BPMs, turns, window_size).
                sample_idx = base[None, :, :] + shift[:, None, None]
                # in-place to avoid extra array of indices.
                _np.remainder(sample_idx, nsamp2keep, out=sample_idx)
                sigs.append(raw[sample_idx, bpm_idx].std(axis=-1))

        dic = {}
        bucket_sums = []
        for i, sigs in enumerate(bucket_sigs, start=1):
            # Shape: (4, BPMs, turns).
            b_sigs = _np.stack(sigs, axis=0)

            b_posx, b_posy = ImpedanceIVUMeas.calc_positions_from_amplitudes(
                b_sigs, is_adcswap_rate=True
            )
            b_sum = b_sigs.sum(axis=0)

            dic[f'b{i}_posx'] = b_posx
            dic[f'b{i}_posy'] = b_posy
            dic[f'b{i}_sum'] = b_sum
            dic[f'b{i}_sigs'] = b_sigs
            bucket_sums.append(b_sum)

        bt_sum = sum(bucket_sums)
        dic['bt_sum'] = bt_sum

        curr = data['stored_current']
        for i, b_sum in enumerate(bucket_sums, start=1):
            dic[f'b{i}_curr'] = b_sum * curr / bt_sum

        return dic


class ImpedanceIVUMultiGapAnalysis:
    """Analyze results from several IVU bump-scan measurements."""

    DEVICES = _IVUDevices

    def __init__(self, ivu_name):
        """Initialize a multi-gap IVU analysis.

        Args:
            ivu_name (str): IVU device name. Use one of the values defined
                in ``DEVICES``.
        """
        if ivu_name not in self.DEVICES.ALL:
            raise ValueError(
                f"Invalid IVU name '{ivu_name}'. "
                f'Valid options are: {list(self.DEVICES.ALL)}'
            )

        self.ivu_name = ivu_name

        self.measurements = []
        self.reference_results = {}

        self.kperp_vs_gap_fit = {'x': None, 'y': None}

    def __str__(self):
        """."""
        stg = 'ImpedanceIVUMultiGapAnalysis:\n'
        stg += f'    ivu_name = {self.ivu_name}\n'
        stg += f'    n_measurements = {len(self.measurements)}\n'

        if self.measurements:
            gaps = [meas.get_measured_ivu_gap() for meas in self.measurements]

            gap_stg = ', '.join([f'{gap:.3f}' for gap in gaps])

            stg += f'    gaps = [{gap_stg}] [mm]\n'
        else:
            stg += '    gaps = []\n'

        if self.reference_results:
            labels = ', '.join(self.reference_results)
            stg += f'    reference_results = [{labels}]\n'
        else:
            stg += '    reference_results = []\n'

        fitted_planes = [
            plane
            for plane, fit in self.kperp_vs_gap_fit.items()
            if fit is not None
        ]

        if fitted_planes:
            planes_stg = ', '.join(fitted_planes)
            stg += f'    fitted_planes = [{planes_stg}]\n'
        else:
            stg += '    fitted_planes = []\n'

        return stg

    def load_measurements(self, file_paths, plane='y'):
        """Load, analyze and append several bump-scan measurements.

        Existing measurements are preserved. Each file is loaded, analyzed
        and compacted before the next file is processed.

        Args:
            file_paths (str or sequence of str): Measurement files to load.
            plane (str): Transverse plane analysis. Use "x", "y", or "both".
        """
        if isinstance(file_paths, str):
            file_paths = [file_paths]

        for file_path in file_paths:
            measurement = ImpedanceIVUMeasAllBumps(
                isonline=False, analysis_target_name=self.ivu_name
            )

            measurement.load_and_apply(file_path)
            measurement._get_analysis_target()
            measurement.analyze(plane=plane)

            self.add_measurement(measurement)

    def add_measurement(self, measurement):
        """Add one analyzed bump-scan impedance measurement.

        Measurements remain independent, including measurements performed
        at the same IVU gap.

        Args:
            measurement (ImpedanceIVUMeasAllBumps): Analyzed measurement
                object.

        Raises:
            ValueError: If the measurement belongs to another IVU or its
                analysis is incomplete.
        """
        if not measurement.analysis['finished']:
            raise ValueError('Analyze the measurement before adding it.')

        info = measurement.analysis['info']
        target = measurement._get_analysis_target()
        scan_ivu = measurement._get_ivu_name(info['subsec'])
        if scan_ivu != self.ivu_name or target not in (None, self.ivu_name):
            raise ValueError('The measurement belongs to a different IVU.')
        measurement.get_measured_ivu_gap()
        info['target_device_name'] = self.ivu_name

        self.measurements.append(measurement)
        self._reset_gap_fits()

    def remove_measurement(self, index):
        """Remove one measurement from the collection.

        Args:
            index (int): Index of the measurement in ``self.measurements``.

        Returns:
            measurement (ImpedanceIVUMeasAllBumps): Removed measurement.
        """
        measurement = self.measurements.pop(index)

        self._reset_gap_fits()

        return measurement

    def get_measurements_at_gap(self, gap, gap_atol=1e-3):
        """Return measurements performed near one IVU gap."""
        return [
            measurement
            for measurement in self.measurements
            if _np.isclose(
                measurement.get_measured_ivu_gap(),
                gap,
                rtol=0.0,
                atol=gap_atol,
            )
        ]

    def get_results_table(self, plane='y'):
        """Create a summary table with one row per measurement.

        Measurements remain independent even when their IVU gaps are equal.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Returns:
            results (pandas.DataFrame): Combined measurement results.
        """
        rows = []

        for index, measurement in enumerate(self.measurements):
            row = measurement.get_analysis_summary(plane=plane).copy()

            row['measurement index'] = index
            row['ivu_name'] = row['target_device_name']
            row['source file'] = row['file_name']

            rows.append(row)

        results = _pd.DataFrame(rows)

        return results.sort_values('gap [mm]')

    def add_reference_results(self, label, gaps, kperp):
        """Add theoretical or numerical kick-factor results.

        Reference labels are arbitrary and are used directly in plot legends.

        Args:
            label (str): Label identifying the reference dataset.
            gaps (array-like): IVU gap values [mm].
            kperp (array-like): Kick-factor values [V/(pC m)].
        """
        self.reference_results[label] = {
            'gap': _np.asarray(gaps, dtype=float),
            'kperp': _np.asarray(kperp, dtype=float),
        }

    def remove_reference_results(self, label):
        """Remove one reference dataset.

        Args:
            label (str): Label of the reference dataset to remove.
        """
        self.reference_results.pop(label)

    def clear_reference_results(self):
        """Remove every reference dataset."""
        self.reference_results.clear()

    def _reset_gap_fits(self):
        """Clear fits that depend on the measurement collection."""
        self.kperp_vs_gap_fit = {'x': None, 'y': None}

    def fit_kperp_vs_gap(self, plane='y'):
        """Fit an offset plus inverse-cubic gap dependence.

        The fitted model is

            k_perp(gap) = offset + amplitude / gap**3.

        Every measurement is treated as an independent observation,
        including repeated measurements at the same gap. Measurement
        uncertainties are used as fit weights.

        Args:
            plane (str): Transverse plane, either "x" or "y".

        Returns:
            fit (dict): Gap-dependence fit results.

        Raises:
            ValueError: If the transverse plane is invalid or the
                measurements do not provide enough gap variation.
        """
        if plane not in ('x', 'y'):
            raise ValueError("plane must be 'x' or 'y'.")

        results = self.get_results_table(plane=plane)

        gaps = results['gap [mm]'].to_numpy(dtype=float)

        kperp = results['kperp [V/(pC m)]'].to_numpy(dtype=float)

        kperp_error = results['kperp error [V/(pC m)]'].to_numpy(dtype=float)

        if len(gaps) < 3 or len(_np.unique(gaps)) < 2:
            raise ValueError(
                'At least three measurements at two distinct gaps '
                'are required for the gap fit.'
            )

        inverse_cubic_gap = 1.0 / gaps**3

        # Parameter order:
        #
        # p = [offset, amplitude]
        design_matrix = _np.column_stack([
            _np.ones_like(gaps),
            inverse_cubic_gap,
        ])

        weights = 1.0 / kperp_error**2

        normal_matrix = design_matrix.T @ (weights[:, None] * design_matrix)

        normal_vector = design_matrix.T @ (weights * kperp)

        parameters = _np.linalg.solve(normal_matrix, normal_vector)

        offset, amplitude = parameters

        model = design_matrix @ parameters
        residual = kperp - model

        chi2 = float(_np.sum((residual / kperp_error) ** 2))

        dof = len(gaps) - 2
        reduced_chi2 = chi2 / dof

        covariance_formal = _np.linalg.inv(normal_matrix)

        inflation = _np.sqrt(max(1.0, reduced_chi2))

        covariance = inflation**2 * covariance_formal

        offset_err, amplitude_err = _np.sqrt(_np.diag(covariance))

        fit = {
            'offset': offset,
            'offset_err': offset_err,
            'amplitude': amplitude,
            'amplitude_err': amplitude_err,
            'covariance': covariance,
            'covariance_formal': covariance_formal,
            'model': model,
            'residual': residual,
            'chi2': chi2,
            'dof': dof,
            'reduced_chi2': reduced_chi2,
            'inflation': inflation,
            'n_measurements': len(gaps),
        }

        self.kperp_vs_gap_fit[plane] = fit

        return fit

    def plot_kperp_vs_gap(
        self, plane='y', show_references=True, show_fit=False, ax=None
    ):
        """Plot the measured transverse kick factor versus IVU gap.

        Args:
            plane (str): Transverse plane, either "x" or "y".
            show_references (bool): Whether to display all stored reference
                datasets.
            show_fit (bool): Whether to display the stored inverse-cubic gap
            fit.
            ax (matplotlib.axes.Axes, optional): Axes in which to draw.
                If None, create a new figure and axes.

        Returns:
            fig (matplotlib.figure.Figure): Plot figure.
            ax (matplotlib.axes.Axes): Plot axes.

        Raises:
            RuntimeError: If the gap fit is requested but has not been
                calculated.
        """
        results = self.get_results_table(plane=plane)

        gaps = results['gap [mm]'].to_numpy(dtype=float)

        kperp = results['kperp [V/(pC m)]'].to_numpy(dtype=float)

        kperp_err = results['kperp error [V/(pC m)]'].to_numpy(dtype=float)

        if ax is None:
            fig, ax = _plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure

        ax.errorbar(
            gaps,
            kperp,
            yerr=kperp_err,
            marker='o',
            linestyle='none',
            capsize=4,
            label='Measurements',
        )

        if show_references:
            reference_markers = ('^', 's', 'D', 'v')

            for i, (label, reference) in enumerate(
                self.reference_results.items()
            ):
                marker = reference_markers[i % len(reference_markers)]

                ax.plot(
                    reference['gap'],
                    reference['kperp'],
                    marker=marker,
                    linestyle='none',
                    markersize=7,
                    label=label,
                )

        if show_fit:
            fit = self.kperp_vs_gap_fit[plane]

            if fit is None:
                raise RuntimeError('Calculate the kick-factor gap fit first.')

            gap_fit = _np.linspace(_np.min(gaps), _np.max(gaps), 300)

            kperp_fit = fit['offset'] + fit['amplitude'] / gap_fit**3

            ax.plot(
                gap_fit,
                kperp_fit,
                '-',
                linewidth=1.8,
                label=(r'Fit: $offset + A/gap^3$'),
            )

        ax.set_title(
            f'Transverse kick factor versus gap ({self.ivu_name.upper()})'
        )

        ax.set_xlabel('IVU gap [mm]')
        ax.set_ylabel(r'$k_{⟂}$ [V/(pC m)]')

        ax.grid()
        ax.legend()

        fig.tight_layout()

        return fig, ax
