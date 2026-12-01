//! Short-time Fourier transform over complex samples (two-sided): forward
//! [`ComplexStft`] and inverse [`ComplexIstft`].

use crate::batch::{frame_count, pad_signal, Spectrogram};
use crate::config::PadMode;
use crate::error::StftError;
use crate::istft::{IstftBuilder, Wola};
use crate::sample::{cast, Sample};
use crate::stft::{apply_scale, fill_frame, FrameGeometry, StftBuilder};
use crate::window::Window;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use num_complex::Complex;
use realfft::FftNum;
use rustfft::{Fft, FftPlanner};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// A streaming forward short-time Fourier transform over complex samples.
///
/// Use it for complex baseband (IQ) signals, where positive and negative
/// frequencies carry different information. Each column holds all `fft_size`
/// bins in FFT order: DC, the positive frequencies, then the negative ones.
/// [`freqs`](ComplexStft::freqs) returns the matching signed frequencies, and
/// [`fftshift`](crate::spectrum::fftshift) reorders a column (or the
/// frequencies) into ascending order.
///
/// The API mirrors [`Stft`](crate::Stft); build one with
/// [`ComplexStft::builder`] and [`StftBuilder::build_complex`].
///
/// ```
/// use ruststft::{spectrum, Complex, ComplexStft, Window};
///
/// // A complex tone at -1 kHz, sampled at 8 kHz.
/// let fs = 8_000.0;
/// let signal: Vec<Complex<f64>> = (0..4_096)
///     .map(|n| Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * 1_000.0 * n as f64 / fs))
///     .collect();
///
/// let mut stft = ComplexStft::builder()
///     .window(Window::<f64>::hann(256))
///     .hop_size(64)
///     .build_complex()
///     .unwrap();
///
/// let spec = stft.spectrogram(&signal);
/// assert_eq!(spec.n_freqs(), 256);
///
/// let power = spectrum::power(spec.column(0));
/// let peak = (0..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b])).unwrap();
/// assert_eq!(stft.freqs(fs)[peak], -1_000.0);
/// ```
pub struct ComplexStft<T: Sample + FftNum> {
    window: Window<T>,
    frame_len: usize,
    hop: usize,
    fft_size: usize,
    scale: T,
    center: bool,
    pad_mode: PadMode,
    fft: Arc<dyn Fft<T>>,
    buffer: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    ring: VecDeque<Complex<T>>,
}

impl<T: Sample + FftNum> ComplexStft<T> {
    /// Start building a [`ComplexStft`]. Finish with
    /// [`build_complex`](StftBuilder::build_complex).
    pub fn builder() -> StftBuilder<T> {
        StftBuilder::default()
    }

    /// Plan the FFT for an already validated configuration.
    pub(crate) fn new(
        window: Window<T>,
        geometry: FrameGeometry,
        scale: T,
        center: bool,
        pad_mode: PadMode,
    ) -> Self {
        let FrameGeometry {
            frame_len,
            hop,
            fft_size,
        } = geometry;
        let fft = FftPlanner::<T>::new().plan_fft_forward(fft_size);
        let zero = Complex::new(T::zero(), T::zero());
        let scratch = vec![zero; fft.get_inplace_scratch_len()];
        Self {
            window,
            frame_len,
            hop,
            fft_size,
            scale,
            center,
            pad_mode,
            fft,
            buffer: vec![zero; fft_size],
            scratch,
            ring: VecDeque::new(),
        }
    }

    /// Number of frequency bins per column: `fft_size`.
    #[must_use]
    pub fn n_freqs(&self) -> usize {
        self.fft_size
    }

    /// The frame (window) length.
    #[must_use]
    pub fn frame_len(&self) -> usize {
        self.frame_len
    }

    /// The hop size.
    #[must_use]
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// The FFT size.
    #[must_use]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// The multiplicative scaling factor applied to each coefficient.
    #[must_use]
    pub fn scale(&self) -> T {
        self.scale
    }

    /// The analysis window.
    #[must_use]
    pub fn window(&self) -> &Window<T> {
        &self.window
    }

    /// The signed bin center frequencies for a sample rate `fs`, in FFT order.
    ///
    /// Bin `k` maps to `k·fs / fft_size` for `k < (fft_size + 1) / 2` and to
    /// `(k - fft_size)·fs / fft_size` otherwise, matching NumPy's `fftfreq`.
    /// For an even `fft_size` the Nyquist bin is reported as `-fs / 2`.
    #[must_use]
    pub fn freqs(&self, fs: f64) -> Vec<T> {
        let n = self.fft_size;
        (0..n)
            .map(|k| cast(signed_bin(k, n) as f64 * fs / n as f64))
            .collect()
    }

    /// Append samples to the internal ring buffer.
    pub fn append(&mut self, samples: &[Complex<T>]) {
        self.ring.extend(samples.iter().copied());
    }

    /// Number of buffered samples awaiting processing.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.ring.len()
    }

    /// Whether a full frame is available to process.
    #[must_use]
    pub fn ready(&self) -> bool {
        self.ring.len() >= self.frame_len
    }

    /// Clear the internal ring buffer.
    pub fn reset(&mut self) {
        self.ring.clear();
    }

    /// Compute the current column into `out` without advancing.
    ///
    /// # Errors
    /// Returns [`StftError::LengthMismatch`] if `out.len() != n_freqs`, or
    /// [`StftError::NotEnoughData`] if fewer than `frame_len` samples are
    /// buffered.
    pub fn process_into(&mut self, out: &mut [Complex<T>]) -> Result<(), StftError> {
        if out.len() != self.fft_size {
            return Err(StftError::LengthMismatch {
                expected: self.fft_size,
                got: out.len(),
            });
        }
        if self.ring.len() < self.frame_len {
            return Err(StftError::NotEnoughData {
                needed: self.frame_len,
                available: self.ring.len(),
            });
        }
        self.compute_from_ring();
        out.copy_from_slice(&self.buffer);
        Ok(())
    }

    /// Drop `hop` samples from the front of the ring buffer.
    pub fn step(&mut self) {
        let drop = self.hop.min(self.ring.len());
        self.ring.drain(..drop);
    }

    /// Iterate over spectrogram columns, advancing by `hop` after each, until
    /// fewer than `frame_len` samples remain buffered.
    pub fn columns(&mut self) -> ComplexColumns<'_, T> {
        ComplexColumns { stft: self }
    }

    /// Compute the full two-sided spectrogram of `signal` in one call.
    ///
    /// Resets the internal streaming buffer. With
    /// [`center`](StftBuilder::center) enabled the signal is padded by
    /// `frame_len / 2` on each side using the configured [`PadMode`]. With the
    /// `rayon` feature the frames are computed in parallel.
    #[must_use]
    pub fn spectrogram(&mut self, signal: &[Complex<T>]) -> Spectrogram<T> {
        self.reset();
        let (pad, n_frames) = frame_count(signal.len(), self.frame_len, self.hop, self.center);
        let (n_freqs, frame_len, hop, scale) =
            (self.fft_size, self.frame_len, self.hop, self.scale);

        let padded = pad_signal(signal, pad, self.pad_mode);
        let zero = Complex::new(T::zero(), T::zero());
        let mut data = vec![zero; n_frames * n_freqs];

        let fft = &self.fft;
        let win = self.window.coefficients();
        let process = |scratch: &mut Vec<Complex<T>>,
                       (frame_idx, col): (usize, &mut [Complex<T>])| {
            let start = frame_idx * hop;
            fill_frame(col, win, padded[start..start + frame_len].iter().copied());
            fft.process_with_scratch(col, scratch);
            apply_scale(col, scale);
        };

        #[cfg(feature = "rayon")]
        data.par_chunks_mut(n_freqs)
            .enumerate()
            .for_each_init(|| vec![zero; fft.get_inplace_scratch_len()], process);

        #[cfg(not(feature = "rayon"))]
        data.chunks_mut(n_freqs)
            .enumerate()
            .for_each(|item| process(&mut self.scratch, item));

        Spectrogram::from_flat(data, n_frames, n_freqs)
    }

    /// Window the front `frame_len` samples of the ring into `self.buffer`,
    /// zero-pad, then run the FFT in place and apply the scaling.
    fn compute_from_ring(&mut self) {
        fill_frame(
            &mut self.buffer,
            self.window.coefficients(),
            self.ring.iter().copied(),
        );
        self.fft
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        apply_scale(&mut self.buffer, self.scale);
    }
}

/// An inverse short-time Fourier transform that reconstructs a complex signal
/// from two-sided spectrogram columns using weighted overlap-add.
///
/// It inverts [`ComplexStft`]: each column holds all `fft_size` bins in FFT
/// order. Build one with [`ComplexStft::inverse`], or with
/// [`IstftBuilder::build_complex`] for a hand-made configuration. The API
/// mirrors [`Istft`](crate::Istft).
///
/// ```
/// use ruststft::{Complex, ComplexStft, Window};
///
/// let signal: Vec<Complex<f64>> = (0..1_000)
///     .map(|n| Complex::new((n as f64 * 0.1).sin(), (n as f64 * 0.03).cos()))
///     .collect();
///
/// let mut stft = ComplexStft::builder()
///     .window(Window::<f64>::hann(128))
///     .hop_size(32)
///     .center(true)
///     .build_complex()
///     .unwrap();
/// let spec = stft.spectrogram(&signal);
/// let recon = stft.inverse().unwrap().reconstruct(&spec).unwrap();
///
/// // Centered framing reconstructs every sample the frames reach.
/// assert!(recon.len() > 950);
/// assert!(recon.iter().zip(&signal).all(|(a, b)| (a - b).norm() < 1e-9));
/// ```
pub struct ComplexIstft<T: Sample + FftNum> {
    fft_size: usize,
    inv_scale: T,
    fft: Arc<dyn Fft<T>>,
    buffer: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    wola: Wola<T, Complex<T>>,
}

impl<T: Sample + FftNum> ComplexIstft<T> {
    /// Start building a [`ComplexIstft`]. Finish with
    /// [`build_complex`](IstftBuilder::build_complex).
    pub fn builder() -> IstftBuilder<T> {
        IstftBuilder::default()
    }

    /// Plan the inverse FFT for an already validated configuration.
    pub(crate) fn new(wola: Wola<T, Complex<T>>, fft_size: usize, inv_scale: T) -> Self {
        let fft = FftPlanner::<T>::new().plan_fft_inverse(fft_size);
        let zero = Complex::new(T::zero(), T::zero());
        let scratch = vec![zero; fft.get_inplace_scratch_len()];
        Self {
            fft_size,
            inv_scale,
            fft,
            buffer: vec![zero; fft_size],
            scratch,
            wola,
        }
    }

    /// Number of frequency bins expected per column: `fft_size`.
    #[must_use]
    pub fn n_freqs(&self) -> usize {
        self.fft_size
    }

    /// Number of columns processed so far.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.wola.frames()
    }

    /// Overlap-add one two-sided spectrogram column (FFT order).
    ///
    /// # Errors
    /// Returns [`StftError::LengthMismatch`] if `column.len() != n_freqs`.
    pub fn process_column(&mut self, column: &[Complex<T>]) -> Result<(), StftError> {
        if column.len() != self.fft_size {
            return Err(StftError::LengthMismatch {
                expected: self.fft_size,
                got: column.len(),
            });
        }

        self.buffer.copy_from_slice(column);
        self.fft
            .process_with_scratch(&mut self.buffer, &mut self.scratch);
        self.wola.add_frame(&self.buffer, self.inv_scale);
        Ok(())
    }

    /// Overlap-add an entire [`Spectrogram`] and return the reconstructed
    /// signal.
    ///
    /// The output covers only the samples that the frames reach. It can be up
    /// to `hop - 1` samples shorter than the analyzed signal. Use
    /// [`reconstruct_with_len`](ComplexIstft::reconstruct_with_len) to get an
    /// exact length.
    ///
    /// # Errors
    /// Propagates errors from [`process_column`](ComplexIstft::process_column).
    pub fn reconstruct(
        mut self,
        spectrogram: &Spectrogram<T>,
    ) -> Result<Vec<Complex<T>>, StftError> {
        for column in spectrogram.columns() {
            self.process_column(column)?;
        }
        Ok(self.finish())
    }

    /// Like [`reconstruct`](ComplexIstft::reconstruct), but return exactly
    /// `len` samples: zero-pad or truncate the end.
    ///
    /// # Errors
    /// Propagates errors from [`process_column`](ComplexIstft::process_column).
    pub fn reconstruct_with_len(
        self,
        spectrogram: &Spectrogram<T>,
        len: usize,
    ) -> Result<Vec<Complex<T>>, StftError> {
        let mut output = self.reconstruct(spectrogram)?;
        output.resize(len, Complex::new(T::zero(), T::zero()));
        Ok(output)
    }

    /// Move all samples that no later column can change into `out`. Returns
    /// the number of samples appended; see
    /// [`Istft::drain_ready`](crate::Istft::drain_ready).
    pub fn drain_ready(&mut self, out: &mut Vec<Complex<T>>) -> usize {
        self.wola.drain_ready(out)
    }

    /// Finish reconstruction: normalize by the accumulated window energy and
    /// return the signal, trimming centered padding if configured.
    #[must_use]
    pub fn finish(self) -> Vec<Complex<T>> {
        self.wola.finish()
    }
}

impl<T: Sample + FftNum> ComplexStft<T> {
    /// Build a [`ComplexIstft`] that exactly inverts this forward transform
    /// (same window, hop, FFT size, scaling and centering).
    ///
    /// # Errors
    /// Returns [`StftError`] if the mirrored configuration is invalid.
    pub fn inverse(&self) -> Result<ComplexIstft<T>, StftError> {
        IstftBuilder::default()
            .window(self.window.clone())
            .hop_size(self.hop)
            .fft_size(self.fft_size)
            .forward_scale(self.scale)
            .center(self.center)
            .build_complex()
    }
}

/// The signed frequency index of FFT bin `k` out of `n`: `k` for the lower
/// half (`k < ⌈n/2⌉`), `k - n` above it.
///
/// `k < n` and `n` is a buffer length (at most `isize::MAX`), so the casts are
/// lossless.
fn signed_bin(k: usize, n: usize) -> isize {
    if k < n.div_ceil(2) {
        k as isize
    } else {
        k as isize - n as isize
    }
}

/// Iterator over spectrogram columns produced by [`ComplexStft::columns`].
pub struct ComplexColumns<'a, T: Sample + FftNum> {
    stft: &'a mut ComplexStft<T>,
}

impl<T: Sample + FftNum> Iterator for ComplexColumns<'_, T> {
    type Item = Vec<Complex<T>>;

    fn next(&mut self) -> Option<Self::Item> {
        if !self.stft.ready() {
            return None;
        }
        self.stft.compute_from_ring();
        let column = self.stft.buffer.clone();
        self.stft.step();
        Some(column)
    }
}

/// Kani proofs for the signed bin mapping behind [`ComplexStft::freqs`].
#[cfg(kani)]
mod verification {
    use super::signed_bin;

    /// Every bin maps into `-(n/2)..=(n-1)/2` without overflow, over the full
    /// range of buffer lengths.
    #[kani::proof]
    fn signed_bin_in_range() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        kani::assume(n >= 1 && n <= isize::MAX.unsigned_abs());
        kani::assume(k < n);

        let r = signed_bin(k, n);
        let n_i = n as isize;

        assert!(r >= -(n_i / 2));
        assert!(r <= (n_i - 1) / 2);
    }

    /// The mapping is the bin index modulo `n`, so together with
    /// `signed_bin_in_range` it is a bijection onto `-(n/2)..=(n-1)/2`.
    ///
    /// `n` is bounded to `2^10` to keep the modulo tractable for the solver.
    #[kani::proof]
    fn signed_bin_is_index_mod_n() {
        let n: usize = kani::any();
        let k: usize = kani::any();
        kani::assume(n >= 1 && n <= 1 << 10);
        kani::assume(k < n);

        let r = signed_bin(k, n);
        let n_i = n as isize;

        assert_eq!(r.rem_euclid(n_i).unsigned_abs(), k);
    }
}
