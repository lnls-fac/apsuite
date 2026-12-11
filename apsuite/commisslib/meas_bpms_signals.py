"""."""

import time as _time

import numpy as _np
import scipy.fft as _sp_fft
import scipy.signal as _sp_sig
from siriuspy.devices import (
    CurrInfoSI,
    Event,
    EVG,
    FamBPMs,
    RFGen,
    Trigger,
    Tune,
)
from siriuspy.search import HLTimeSearch as _HLTimeSearch

from ..utils import (
    MeasBaseClass as _BaseClass,
    ParamsBaseClass as _ParamsBaseClass,
)


class AcqBPMsSignalsParams(_ParamsBaseClass):
    """."""

    def __init__(self):
        """."""
        self.trigbpm_delay_raw = None
        self.trigbpm_nrpulses = 1
        self.do_pulse_evg = True
        self._timing_event = 'Study'
        self.event_delay_raw = None
        self.event_mode = 'External'
        self.timeout = 40
        self.nrpoints_before = 0
        self.nrpoints_after = 20000
        self.acq_rate = 'FAcq'
        self.acq_repeat = False
        self.signals2acq = 'XY'

    def __str__(self):
        """."""
        ftmp = '{0:26s} = {1:9.6f}  {2:s}\n'.format
        dtmp = '{0:26s} = {1:9d}  {2:s}\n'.format
        stmp = '{0:26s} = {1:9}  {2:s}\n'.format
        stg = ''
        dly = self.trigbpm_delay_raw
        if dly is None:
            stg += stmp(
                'trigbpm_delay_raw',
                'same',
                '(current value will not be changed)',
            )
        else:
            stg += dtmp('trigbpm_delay_raw', int(dly), '')
        stg += dtmp('trigbpm_nrpulses', self.trigbpm_nrpulses, '')
        stg += stmp('do_pulse_evg', str(self.do_pulse_evg), '')
        stg += stmp('timing_event', self.timing_event, '')
        dly = self.event_delay_raw
        if dly is None:
            stg += stmp(
                'event_delay_raw',
                'same',
                '(current value will not be changed)',
            )
        else:
            stg += dtmp('event_delay_raw', int(dly), '')
        stg += stmp('event_mode', self.event_mode, '')
        stg += ftmp('timeout', self.timeout, '[s]')
        stg += dtmp('nrpoints_before', self.nrpoints_before, '')
        stg += dtmp('nrpoints_after', self.nrpoints_after, '')
        stg += stmp('acq_rate', self.acq_rate, '')
        stg += dtmp('acq_repeat', self.acq_repeat, '')
        stg += stmp('signals2acq', str(self.signals2acq), '')
        return stg

    @property
    def timing_event(self):
        """."""
        return self._timing_event

    @timing_event.setter
    def timing_event(self, value):
        if value not in _HLTimeSearch.get_hl_events():
            return
        self._timing_event = value

    def from_dict(self, params_dict):
        """."""
        dic = dict()
        for key, val in params_dict.items():
            if key.startswith('orbit_'):  # compatibility with old data
                key = key.replace('orbit_', '')
            dic[key] = val
        return super().from_dict(dic)


class AcqBPMsSignals(_BaseClass):
    """."""

    BPM_TRIGGER = 'SI-Fam:TI-BPM'
    PSM_TRIGGER = 'SI-Fam:TI-BPM-PsMtm'

    def __init__(
        self, isonline=True, ispost_mortem=False, bpmnames=None, params=None
    ):
        """."""
        params = AcqBPMsSignalsParams() if params is None else params
        super().__init__(params=params, isonline=isonline)
        self._ispost_mortem = ispost_mortem

        if self.isonline:
            self.create_devices(bpmnames=bpmnames)

    calc_positions_from_amplitudes = staticmethod(
        FamBPMs.calc_positions_from_amplitudes
    )
    calc_positions_from_amplitudes.__doc__ = (
        FamBPMs.calc_positions_from_amplitudes.__doc__
    )

    def load_and_apply(self, fname: str):
        """Load and apply `data` and `params` from pickle or HDF5 file.

        Args:
            fname (str): name of the pickle file. If extension is not provided,
                '.pickle' will be added and a pickle file will be assumed.
                If provided, must be '.pickle' for pickle files or
                {'.h5', '.hdf5', '.hdf', '.hd5'} for HDF5 files.

        """
        ret = super().load_and_apply(fname)
        data = dict()
        for key, val in self.data.items():
            if key.startswith('bpms_'):  # compatibility with old data
                key = key.replace('bpms_', '')
            data[key] = val
        self.data = data
        return ret

    def create_devices(self, bpmnames=None):
        """."""
        self.devices['currinfo'] = CurrInfoSI()
        self.devices['fambpms'] = FamBPMs(
            devname=FamBPMs.DEVICES.SI,
            bpmnames=bpmnames,
            ispost_mortem=self._ispost_mortem,
            props2init='acq',
        )
        self.devices['tune'] = Tune(Tune.DEVICES.SI)
        trigname = self.BPM_TRIGGER
        if self._ispost_mortem:
            trigname = self.PSM_TRIGGER
        self.devices['trigbpm'] = Trigger(trigname)
        self.devices['evt_study'] = Event('Study')
        self.devices['evg'] = EVG()
        self.devices['rfgen'] = RFGen()

    def get_timing_state(self):
        """."""
        trigbpm = self.devices['trigbpm']

        state = dict()
        state['trigbpm_source'] = trigbpm.source_str
        state['trigbpm_nrpulses'] = trigbpm.nr_pulses
        state['trigbpm_delay_raw'] = trigbpm.delay_raw
        if self.params.do_pulse_evg:
            state['evg_nrpulses'] = self.devices['evg'].nrpulses

        evt = self._get_event(self.params.timing_event)
        if evt is not None:
            state['event_delay_raw'] = evt.delay_raw
            state['event_mode'] = evt.mode_str
        return state

    def recover_timing_state(self, state):
        """."""
        self.prepare_timing(state)

    def prepare_timing(self, state=None):
        """."""
        state = dict() if state is None else state

        trigbpm = self.devices['trigbpm']
        dly = state.get('trigbpm_delay_raw', self.params.trigbpm_delay_raw)
        if dly is not None:
            trigbpm.delay_raw = dly

        trigbpm.nr_pulses = state.get(
            'trigbpm_nrpulses', self.params.trigbpm_nrpulses
        )
        src = state.get('trigbpm_source', self.params.timing_event)
        trigbpm.source = src

        evt = self._get_event(self.params.timing_event)
        if evt is not None:
            dly = state.get('event_delay_raw', self.params.event_delay_raw)
            if dly is not None:
                evt.delay_raw = dly
            evt.mode = state.get('event_mode', self.params.event_mode)

            if self.params.event_mode != 'External':
                nrpul = 1 if self.params.do_pulse_evg else None
                nrpul = state.get('evg_nrpulses', nrpul)
                if nrpul is not None:
                    self.devices['evg'].set_nrpulses(nrpul)

            self.devices['evg'].cmd_update_events()

    def trigger_timing_signal(self):
        """."""
        if not self.params.do_pulse_evg:
            print('Waiting for trigger event to be fired.')
            return
        evt = self._get_event(self.params.timing_event)
        if evt is not None and evt.mode_str == 'External':
            evt.cmd_external_trigger()
        else:
            self.devices['evg'].cmd_turn_on_injection()

    def prepare_bpms_acquisition(self):
        """."""
        fambpms = self.devices['fambpms']
        prms = self.params
        fambpms.mturn_signals2acq = self.params.signals2acq
        return fambpms.config_mturn_acquisition(
            nr_points_after=prms.nrpoints_after,
            nr_points_before=prms.nrpoints_before,
            acq_rate=prms.acq_rate,
            repeat=prms.acq_repeat,
        )

    def acquire_data(self):
        """."""
        fambpms = self.devices['fambpms']
        ret = self.prepare_bpms_acquisition()
        tag = self._bpm_tag(idx=abs(int(ret)) - 1)
        if ret < 0:
            print(tag + ' did not finish last acquisition.')
        elif ret > 0:
            print(tag + ' is not ready for acquisition.')

        fambpms.reset_mturn_initial_state()

        self.trigger_timing_signal()

        time0 = _time.time()
        ret = fambpms.wait_update_mturn(timeout=self.params.timeout)
        print(f'it took {_time.time() - time0:02f}s to update bpms')
        if ret != 0:
            print('There was a problem with acquisition')
            if ret > 0:
                tag = self._bpm_tag(idx=int(ret) - 1)
                pos = fambpms.mturn_signals2acq[int((ret % 1) * 10) - 1]
                print('This BPM did not update: ' + tag + ', signal ' + pos)
            elif ret == -1:
                print('Initial timestamps were not defined')
            elif ret == -2:
                print('Signals size changed.')
            return
        self.data = self.get_data()

    def get_data(self):
        """Get Orbit and auxiliary data."""
        fbpms = self.devices['fambpms']
        mturn_orbit = fbpms.get_mturn_signals()

        data = dict()
        data['ispost_mortem'] = self._ispost_mortem
        data['timestamp'] = _time.time()
        rf_freq = self.devices['rfgen'].frequency
        data['rf_frequency'] = rf_freq
        data['stored_current'] = self.devices['currinfo'].current

        if list(self.params.signals2acq) != list(fbpms.mturn_signals2acq):
            raise ValueError('signals2acq was not configured properly.')
        elif len(mturn_orbit) != len(fbpms.mturn_signals2acq):
            raise ValueError(
                'Lenght of signals2acq does not match signals acquired.'
            )
        for i, sig in enumerate(self.params.signals2acq):
            sig = sig.lower()
            name = 'sumdata'
            if sig in 'xy':
                name = 'orb' + sig
            elif sig in 'abcd':
                name = 'ampl' + sig
            elif sig == 'q':
                name = 'posq'
            data[name] = mturn_orbit[i]

        tune = self.devices['tune']
        data['tunex'], data['tuney'] = tune.tunex, tune.tuney
        bpm0 = fbpms.devices[0]
        data['acq_rate'] = bpm0.acq_channel_str
        data['sampling_frequency'] = fbpms.get_sampling_frequency(rf_freq)
        data['nrsamples_pre'] = bpm0.acq_nrsamples_pre
        data['nrsamples_post'] = bpm0.acq_nrsamples_post
        data['trig_delay_raw'] = self.devices['trigbpm'].delay_raw
        data['switching_mode'] = bpm0.switching_mode_str
        data['switching_frequency'] = fbpms.get_switching_frequency(rf_freq)
        data['tunex_acq_enable'] = tune.acquisition_enabledx
        data['tuney_acq_enable'] = tune.acquisition_enabledy
        data['tunex_exc_enable'] = tune.excitation_enabledx
        data['tuney_exc_enable'] = tune.excitation_enabledy
        data['timing_state'] = self.get_timing_state()
        return data

    @staticmethod
    def filter_data_frequencies(
        orb, fmin, fmax, fsampling, keep_within_range=True
    ):
        """Filter acquisition matrix considering a frequency range.

        Args:
            orb (numpy.ndarray): 2D array with timesamples along rows and
            BPMs indices along columns.
            fmin (float): minimum frequency in range.
            fmax (float): maximum frequency in range.
            fsampling (float): sampling frequency on matrix
            keep_within_range (bool, optional): Defaults to True.

        Returns:
            filtered matrix (numpy.array): same structure as matrix.

        """
        dft = _sp_fft.rfft(orb, axis=0)
        freq = _sp_fft.rfftfreq(orb.shape[0], d=1 / fsampling)
        if keep_within_range:
            idcs = (freq < fmin) | (freq > fmax)
            dft[idcs] = 0
        else:
            idcs = (freq > fmin) & (freq < fmax)
            dft[idcs] = 0
        return _sp_fft.irfft(dft, axis=0)

    @staticmethod
    def filter_switching_cycles(orb, freq_sampling, freq_switching, axis=0):
        """Filter out switching perturbation on orbit data.

        Args:
            orb (numpy.ndarray): Input signal.
            freq_sampling (float): Sampling frequency of the input signal.
            freq_switching (float): Switching frequency to be filtered out.
            axis (int): axis where to perform filtering. Defaults to 0.

        Returns:
            numpy.ndarray: Signal with the switching frequency removed, same
            shape as the input.

        """
        # Move to last axis just to make indexing simpler:
        orbm = _np.moveaxis(orb, axis, -1)

        # Calculate the number of samples per switching cycle
        sw_sample_size = round(freq_sampling / freq_switching)
        osiz = orbm.shape[-1]
        nr_sws, remain = divmod(osiz, sw_sample_size)
        siz = nr_sws * sw_sample_size

        # Divide data into another dimension with switching cycles
        orbm = orbm[..., :siz].reshape(
            *orbm.shape[:-1], nr_sws, sw_sample_size
        )

        # Average to get the switching signature
        sw_sig = orbm.mean(axis=-2)

        tile_shape = [1] * sw_sig.ndim
        tile_shape[-1] = nr_sws
        sw_fil = _np.tile(sw_sig, tile_shape)
        if remain > 0:
            sw_fil = _np.concatenate([sw_fil, sw_sig[..., :remain]], axis=-1)
        sw_fil = _np.moveaxis(sw_fil, -1, axis)
        return orb - sw_fil + orb.mean(axis=axis, keepdims=True)

    @staticmethod
    def filter_switching_fofb_like(orb):
        """Filter out switching perturbation on orbit data (FOFB rate only).

        This method is specific for FOFB acquisition rate. It applies two IIR
        filters in series to data, identical to filters that the Fast Orbit
        Feedback System applies in run time. Each filter eliminates
        frequencies related to the main harmonic and the second harmonic of
        the switching frequency. The filters applied are:

        sos1 = [2, 2, 0, 1, 0.6682, 0]
        gain1 = 0.4170

        sos2 = [2, -4.4409e-16, 2.0000, 1, -1.1148e-16, 0.8207]
        gain2 = 0.4552

        Args:
            orb (numpy.ndarray): Input signal of shape (Nsamples, Nbpms).

        Returns:
            numpy.ndarray: Signal with the switching frequency removed, same
            shape as the input.

        """
        sos1 = _np.array([2, 2, 0, 1, 0.6682, 0])
        gain = 0.4170
        sos1[:3] *= gain

        sos2 = _np.array([2, -4.4409e-16, 2.0000, 1, -1.1148e-16, 0.8207])
        gain = 0.4552
        sos2[:3] *= gain

        orb = _sp_sig.sosfilt(sos1, orb, axis=0)
        orb = _sp_sig.sosfilt(sos2, orb, axis=0)
        return orb

    @staticmethod
    def simulate_data_decimation(orb, downsampling=12 * 8):
        """Simulate data decimation by application of moving average filter.

        Args:
            orb (numpy.ndarray, (Nsamples, Nbpms)): Target matrix.
            downsampling (int, optional): Size of the decimation filter.
                Defaults to 12*8 (from TbT to FAcq).

        Returns:
            orb (numpy.ndarray, (Nsamples, Nbpms)): Input matrix filtered
                along rows.

        """
        ds = downsampling
        fil = _np.ones(ds) / ds
        return _sp_sig.convolve(orb, fil[:, None], mode='same')

    @staticmethod
    def calc_normalized_dft(data, fs=1.0, axis=0):
        """Calculate the real DFT of data using scipy.fft.rfft.

        Args:
            data (numpy.ndarray): Target array.
            fs (float, optional): Sampling frequency of data. Defaults to 1.0.
            axis (int, optional): Axis along which the DFT will be calculated.
                Defaults to 0.

        Returns:
            dft (numpy.ndarray): The complex values of the real DFT of `data`.
            freq (numpy.ndarray): Frequency for which the DFT was calculated.

        """
        spec = _sp_fft.rfft(data, axis=axis) / data.shape[axis]
        freq = _sp_fft.rfftfreq(data.shape[axis], d=1 / fs)
        return spec, freq

    @staticmethod
    def calc_spectrum_welch(data, **kwargs):
        """Calculate spectrun density via Welch's method.

        Call scipy.signal.welch to calculate the spectrum density.

        Args:
            data (numpy.ndarray): Target array.
            kwargs (dict): Keyword arguments for scipy.signal.welch.

        Returns:
            psd (numpy.ndarray): Power spectral density.
            freq (numpy.ndarray): Frequency for which the DFT was calculated.

        """
        freq, psd = _sp_sig.welch(data, **kwargs)
        return psd, freq

    @staticmethod
    def calc_svd(data, full_matrices=False):
        """Calculate SVD decomposition of matrix using numpy.linalg.svd.

        Args:
            data (numpy.ndarray): Target matrix.
            full_matrices (bool, optional): Whether or not to return full
                matrices. Defaults to False.

        Returns:
            U (numpy.ndarray): Left singular vectors.
            S (numpy.ndarray): Singular values
            Vt (numpy.ndarray): Right singular vectors.

        """
        return _np.linalg.svd(data, full_matrices=full_matrices)

    @staticmethod
    def calc_hilbert_transform(data, axis=0):
        """Calculate the Hilbert Transform using scipy.signal.hilbert.

        Args:
            data (numpy.ndarray): Target matrix.
            axis (int, optional): Dimension index of data along which the
                transform will be calculated. Defaults to 0.

        Returns:
            data (numpy.ndarray): Complex Hilbert transform of data.

        """
        return _sp_sig.hilbert(data, axis=axis)

    def _bpm_tag(self, idx):
        name = self.devices['fambpms'].bpms[idx].devname
        return f'{name:s} (idx={idx:d})'

    def _get_event(self, evtname):
        if evtname not in _HLTimeSearch.get_configurable_hl_events():
            print('WARN:Event is not configurable.')
            return None
        stg = f'evt_{evtname.lower():s}'
        evt = self.devices.get(stg, Event(evtname))
        if evt.wait_for_connection(timeout=10):
            self.devices[stg] = evt
        else:
            print('ERR:Event not connected.')
            return None
        return evt
