//! Two-sided STFT over complex input (`ComplexStft`).

use ruststft::{spectrum, Complex, ComplexStft, PadMode, Scaling, Stft, Window};
use std::f64::consts::PI;

const FS: f64 = 8_000.0;

/// A unit complex tone `exp(j·2π·f·n/fs)`.
fn tone(f: f64, len: usize) -> Vec<Complex<f64>> {
    (0..len)
        .map(|n| Complex::from_polar(1.0, 2.0 * PI * f * n as f64 / FS))
        .collect()
}

/// Build a Hann-windowed complex STFT with frame 256, hop 64.
fn complex_stft() -> ComplexStft<f64> {
    ComplexStft::builder()
        .window(Window::hann(256))
        .hop_size(64)
        .build_complex()
        .unwrap()
}

/// Frequency of the strongest bin in the first column.
fn peak_freq(stft: &mut ComplexStft<f64>, signal: &[Complex<f64>]) -> f64 {
    let spec = stft.spectrogram(signal);
    let power = spectrum::power(spec.column(0));
    let peak = (0..power.len())
        .max_by(|&a, &b| power[a].total_cmp(&power[b]))
        .unwrap();
    stft.freqs(FS)[peak]
}

/// A negative-frequency tone peaks in a negative bin, a positive one in a
/// positive bin.
#[test]
fn tone_sign_is_preserved() {
    let mut stft = complex_stft();
    assert_eq!(peak_freq(&mut stft, &tone(-1_000.0, 2_048)), -1_000.0);
    assert_eq!(peak_freq(&mut stft, &tone(1_500.0, 2_048)), 1_500.0);
}

/// Real input promoted to complex matches the real STFT on the non-negative
/// half, and the negative half is its conjugate mirror.
#[test]
fn real_input_matches_real_stft() {
    let real: Vec<f64> = (0..3_000).map(|n| (n as f64 * 0.37).sin() + 0.1).collect();
    let promoted: Vec<Complex<f64>> = real.iter().map(|&x| Complex::new(x, 0.0)).collect();

    for fft_size in [256, 300] {
        let configure = || {
            Stft::builder()
                .window(Window::<f64>::hann(256))
                .hop_size(100)
                .fft_size(fft_size)
                .scaling(Scaling::Magnitude)
                .center(true)
                .pad_mode(PadMode::Reflect)
        };
        let real_spec = configure().build().unwrap().spectrogram(&real);
        let complex_spec = configure().build_complex().unwrap().spectrogram(&promoted);

        assert_eq!(real_spec.n_frames(), complex_spec.n_frames());
        assert_eq!(complex_spec.n_freqs(), fft_size);
        for (r, c) in real_spec.columns().zip(complex_spec.columns()) {
            for (k, a) in r.iter().enumerate() {
                assert!((a - c[k]).norm() < 1e-9, "bin {k}");
                if k > 0 {
                    assert!((a.conj() - c[fft_size - k]).norm() < 1e-9, "bin -{k}");
                }
            }
        }
    }
}

/// Streaming columns equal the batch spectrogram.
#[test]
fn streaming_matches_batch() {
    let signal = tone(700.0, 1_000);
    let mut stft = complex_stft();
    let batch = stft.spectrogram(&signal);

    stft.append(&signal[..333]);
    stft.append(&signal[333..]);
    let mut out = vec![Complex::new(0.0, 0.0); stft.n_freqs()];
    stft.process_into(&mut out).unwrap();
    assert_eq!(out, batch.column(0));

    let streamed: Vec<_> = stft.columns().collect();
    assert_eq!(streamed.len(), batch.n_frames());
    for (s, b) in streamed.iter().zip(batch.columns()) {
        assert_eq!(s.as_slice(), b);
    }
    assert!(stft.process_into(&mut out).is_err());
}

/// `freqs` follows NumPy's `fftfreq`; `fftshift` makes it ascending.
#[test]
fn signed_freqs_and_fftshift() {
    for (fft_size, expected) in [
        (4, vec![0.0, 1.0, -2.0, -1.0]),
        (5, vec![0.0, 1.0, 2.0, -2.0, -1.0]),
    ] {
        let stft = ComplexStft::<f64>::builder()
            .window(Window::rectangular(fft_size))
            .build_complex()
            .unwrap();
        let mut freqs = stft.freqs(fft_size as f64);
        assert_eq!(freqs, expected);

        spectrum::fftshift(&mut freqs);
        assert!(freqs.windows(2).all(|w| w[0] < w[1]));
        spectrum::ifftshift(&mut freqs);
        assert_eq!(freqs, expected);
    }
}

/// Accessors report the configuration, and the ring buffer tracks appends,
/// steps and resets. Exactly `frame_len` buffered samples suffice.
#[test]
fn accessors_and_ring_buffer() {
    let mut stft = ComplexStft::builder()
        .window(Window::<f64>::hann(8))
        .hop_size(3)
        .fft_size(12)
        .scaling(Scaling::Magnitude)
        .build_complex()
        .unwrap();
    assert_eq!(
        (
            stft.frame_len(),
            stft.hop(),
            stft.fft_size(),
            stft.n_freqs()
        ),
        (8, 3, 12, 12)
    );
    assert_eq!(stft.window().len(), 8);
    assert_eq!(stft.scale(), 1.0 / Window::<f64>::hann(8).sum());

    let mut out = vec![Complex::new(0.0, 0.0); 12];
    let signal = tone(500.0, 8);
    stft.append(&signal[..7]);
    assert_eq!(stft.buffered(), 7);
    assert!(!stft.ready());
    assert!(stft.process_into(&mut out).is_err());

    stft.append(&signal[7..]);
    assert_eq!(stft.buffered(), 8);
    assert!(stft.process_into(&mut out).is_ok());
    assert!(stft.process_into(&mut out[..11]).is_err());

    stft.step();
    assert_eq!(stft.buffered(), 5);
    stft.reset();
    assert_eq!(stft.buffered(), 0);
}

/// Draining between columns yields the same signal as `reconstruct`, and the
/// inverse rejects one-sided columns.
#[test]
fn inverse_drain_matches_reconstruct() {
    let signal = tone(-300.0, 777);
    for center in [false, true] {
        let mut stft = ComplexStft::builder()
            .window(Window::<f64>::hann(64))
            .hop_size(16)
            .fft_size(80)
            .center(center)
            .build_complex()
            .unwrap();
        let spec = stft.spectrogram(&signal);
        let whole = stft
            .inverse()
            .unwrap()
            .reconstruct_with_len(&spec, signal.len())
            .unwrap();
        // Uncentered edges sit under the window's zeros; check the interior.
        let interior = 64..signal.len() - 64;
        assert!(whole[interior.clone()]
            .iter()
            .zip(&signal[interior])
            .all(|(a, b)| (a - b).norm() < 1e-9));

        let mut istft = stft.inverse().unwrap();
        assert_eq!(istft.n_freqs(), 80);
        assert!(istft.process_column(&spec.column(0)[..41]).is_err());
        let mut streamed = Vec::new();
        for column in spec.columns() {
            istft.process_column(column).unwrap();
            let before = streamed.len();
            let drained = istft.drain_ready(&mut streamed);
            assert_eq!(drained, streamed.len() - before);
        }
        assert_eq!(istft.frames(), spec.n_frames());
        assert!(!streamed.is_empty(), "draining must move samples out");
        // Only the last frame's unfinished tail stays buffered: past the next
        // frame start (`hop`), minus the end padding `finish` trims.
        let tail = istft.finish();
        assert_eq!(tail.len(), if center { 64 - 16 - 32 } else { 64 - 16 });
        streamed.extend(tail);
        assert!(streamed
            .iter()
            .zip(&whole)
            .all(|(a, b)| (a - b).norm() < 1e-12));
    }
}
