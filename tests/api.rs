//! Accessors, error display and builder validation of the public API.

use ruststft::{
    Complex, Istft, Scaling, Spectrogram, Stft, StftError, Symmetry, Window, WindowFunction,
};

/// `Spectrogram` reports its shape and slices columns frame-major.
#[test]
fn spectrogram_shape_and_columns() {
    let data: Vec<Complex<f64>> = (0..6).map(|i| Complex::new(f64::from(i), 0.0)).collect();
    let spec = Spectrogram::from_flat(data, 3, 2);

    assert_eq!((spec.n_frames(), spec.n_freqs()), (3, 2));
    assert!(!spec.is_empty());
    assert_eq!(
        spec.column(2),
        &[Complex::new(4.0, 0.0), Complex::new(5.0, 0.0)]
    );
    assert_eq!(spec.as_flat().len(), 6);
    assert_eq!(spec.clone().into_flat(), spec.as_flat());
    assert!(Spectrogram::<f64>::from_flat(Vec::new(), 0, 2).is_empty());
}

/// Every error variant has a non-empty message that names its values.
#[test]
fn error_messages() {
    let cases = [
        (StftError::MissingWindow, "window"),
        (StftError::InvalidFrameLength, "frame length"),
        (
            StftError::InvalidHopSize {
                hop: 7,
                frame_len: 4,
            },
            "hop size 7",
        ),
        (
            StftError::InvalidFftSize {
                fft_size: 3,
                frame_len: 4,
            },
            "fft size 3",
        ),
        (
            StftError::LengthMismatch {
                expected: 5,
                got: 6,
            },
            "expected 5, got 6",
        ),
        (StftError::MissingSampleRate, "sample rate"),
        (
            StftError::NotEnoughData {
                needed: 8,
                available: 2,
            },
            "needed 8, have 2",
        ),
        (StftError::InvalidWindow, "NaN or infinite"),
        (StftError::InvalidScale, "scale factor"),
        (StftError::Fft, "FFT"),
    ];

    for (error, needle) in cases {
        let message = error.to_string();
        assert!(
            message.contains(needle),
            "{message:?} does not contain {needle:?}"
        );
    }
}

/// Both builders default the hop to `frame_len / 4`, at least 1, and reject a
/// hop of 0 or a hop longer than the frame.
#[test]
fn builders_default_and_validate_hop() {
    let stft = |frame: usize, hop: Option<usize>| {
        let builder = Stft::builder().window(Window::<f64>::hann(frame));
        match hop {
            Some(h) => builder.hop_size(h).build(),
            None => builder.build(),
        }
    };
    let istft = |hop: usize| {
        Istft::builder()
            .window(Window::<f64>::hann(8))
            .hop_size(hop)
            .build()
    };

    assert_eq!(stft(8, None).unwrap().hop(), 2);
    assert_eq!(stft(2, None).unwrap().hop(), 1);
    for hop in [0, 9] {
        let expected = StftError::InvalidHopSize { hop, frame_len: 8 };
        assert_eq!(stft(8, Some(hop)).err(), Some(expected.clone()));
        assert_eq!(istft(hop).err(), Some(expected));
    }

    assert!(istft(8).is_ok());
}

/// The default ISTFT hop is `frame_len / 4`, so it inverts a default STFT.
#[test]
fn istft_default_hop_inverts_default_stft() {
    let signal: Vec<f64> = (0..64).map(|i| (f64::from(i) * 0.3).sin()).collect();
    let mut stft = Stft::builder()
        .window(Window::<f64>::hann(16))
        .build()
        .unwrap();
    let spec = stft.spectrogram(&signal);

    let istft = Istft::builder()
        .window(Window::<f64>::hann(16))
        .build()
        .unwrap();
    let recon = istft.reconstruct(&spec).unwrap();

    assert_eq!(recon.len(), (spec.n_frames() - 1) * 4 + 16);
    for i in 16..48 {
        assert!((recon[i] - signal[i]).abs() < 1e-9, "sample {i}");
    }
}

/// Density scaling divides by `sqrt(fs · Σw²)`.
#[test]
fn density_scale_value() {
    let stft = Stft::builder()
        .window(Window::<f64>::rectangular(4))
        .scaling(Scaling::Density)
        .sample_rate(2.0)
        .build()
        .unwrap();

    assert!((stft.scale() - 1.0 / 8.0f64.sqrt()).abs() < 1e-15);
}

/// `process_into` checks the output length and the buffered sample count.
#[test]
fn process_into_errors() {
    let mut stft = Stft::builder()
        .window(Window::<f64>::hann(8))
        .hop_size(4)
        .build()
        .unwrap();
    let mut out = vec![Complex::new(0.0, 0.0); stft.n_freqs()];
    let mut short = vec![Complex::new(0.0, 0.0); stft.n_freqs() - 1];

    stft.append(&[1.0; 6]);
    assert_eq!(stft.buffered(), 6);
    assert_eq!(
        stft.process_into(&mut short),
        Err(StftError::LengthMismatch {
            expected: 5,
            got: 4
        })
    );
    assert_eq!(
        stft.process_into(&mut out),
        Err(StftError::NotEnoughData {
            needed: 8,
            available: 6
        })
    );

    stft.append(&[1.0; 2]);
    assert_eq!(stft.process_into(&mut out), Ok(()));
    assert!(
        (out[0].re - 4.0).abs() < 1e-12,
        "DC of a Hann(8) over ones is 4"
    );

    stft.reset();
    assert_eq!(stft.buffered(), 0);
    assert!(!stft.ready());
}

/// `Istft` counts frames and accepts imaginary parts in the DC and Nyquist
/// bins, for even and odd FFT sizes.
#[test]
fn istft_frames_and_real_bins() {
    for fft_size in [8, 9] {
        let mut istft = Istft::builder()
            .window(Window::<f64>::hann(8))
            .hop_size(4)
            .fft_size(fft_size)
            .build()
            .unwrap();
        let column = vec![Complex::new(1.0, 0.5); istft.n_freqs()];

        assert_eq!(istft.process_column(&column), Ok(()));
        assert_eq!(istft.process_column(&column), Ok(()));
        assert_eq!(istft.frames(), 2);
        assert_eq!(istft.finish().len(), 12);
    }
}

/// `to_array2` transposes to the librosa `[n_freqs, n_frames]` layout.
#[cfg(feature = "ndarray")]
#[test]
fn spectrogram_to_array2_layout() {
    let data: Vec<Complex<f64>> = (0..6).map(|i| Complex::new(f64::from(i), 0.0)).collect();
    let array = Spectrogram::from_flat(data, 3, 2).to_array2();

    assert_eq!(array.dim(), (2, 3));
    assert_eq!(array[[1, 2]], Complex::new(5.0, 0.0));
    assert_eq!(array[[0, 1]], Complex::new(2.0, 0.0));
}

/// Centered `finish` trims `frame_len / 2` samples from each end, and returns
/// an empty signal when there is less output than padding.
#[test]
fn istft_center_trim_edges() {
    let build = |frame: usize| {
        Istft::builder()
            .window(Window::<f64>::rectangular(frame))
            .hop_size(frame)
            .center(true)
            .build()
            .unwrap()
    };

    assert!(build(7).finish().is_empty());

    let mut istft = build(2);
    istft.process_column(&[Complex::new(2.0, 0.0); 2]).unwrap();
    assert!(istft.finish().is_empty());
}

/// A scale factor that is not finite or is zero is an error, not NaN output.
#[test]
fn builders_reject_invalid_scale() {
    // A symmetric Hann window of length 2 is `[0, 0]` and sums to zero.
    let zero_sum = Window::<f64>::new(WindowFunction::Hann, 2, Symmetry::Symmetric);
    let magnitude = Stft::builder()
        .window(zero_sum)
        .hop_size(1)
        .scaling(Scaling::Magnitude)
        .build();
    assert_eq!(magnitude.err(), Some(StftError::InvalidScale));

    for fs in [0.0, -8_000.0, f64::NAN, f64::INFINITY] {
        let density = Stft::builder()
            .window(Window::<f64>::hann(8))
            .scaling(Scaling::Density)
            .sample_rate(fs)
            .build();
        assert_eq!(density.err(), Some(StftError::InvalidScale), "fs = {fs}");
    }

    for scale in [0.0, f64::NAN, f64::INFINITY] {
        let inverse = Istft::builder()
            .window(Window::<f64>::hann(8))
            .forward_scale(scale)
            .build();
        assert_eq!(
            inverse.err(),
            Some(StftError::InvalidScale),
            "scale = {scale}"
        );
    }
}

/// A window with a NaN coefficient is rejected by both builders.
#[test]
fn builders_reject_non_finite_window() {
    // A Gaussian with zero standard deviation has a `0 / 0` center sample.
    let window = Window::<f64>::gaussian(4, 0.0);
    assert!(window.coefficients().iter().any(|c| c.is_nan()));

    let forward = Stft::builder().window(window.clone()).build();
    assert_eq!(forward.err(), Some(StftError::InvalidWindow));
    let inverse = Istft::builder().window(window).build();
    assert_eq!(inverse.err(), Some(StftError::InvalidWindow));
}

/// `from_flat` rejects zero frequency bins up front, with a clear message.
#[test]
#[should_panic(expected = "at least one frequency bin")]
fn from_flat_rejects_zero_bins() {
    let _ = Spectrogram::<f64>::from_flat(Vec::new(), 0, 0);
}

/// A test signal of `n` samples.
fn test_signal(n: usize) -> Vec<f64> {
    (0..n).map(|i| (i as f64 * 0.3).sin()).collect()
}

/// `reconstruct_with_len` returns the analyzed length, even when the signal
/// does not end on a hop boundary.
#[test]
fn reconstruct_with_len_matches_input_length() {
    let signal = test_signal(103);
    let mut stft = Stft::builder()
        .window(Window::<f64>::hann(16))
        .hop_size(4)
        .center(true)
        .build()
        .unwrap();
    let spec = stft.spectrogram(&signal);

    let short = stft.inverse().unwrap().reconstruct(&spec).unwrap();
    assert!(short.len() < signal.len());

    let exact = stft
        .inverse()
        .unwrap()
        .reconstruct_with_len(&spec, signal.len())
        .unwrap();
    assert_eq!(exact.len(), signal.len());
    assert_eq!(&exact[..short.len()], &short[..]);
}

/// A window with a negative sum gives a negative magnitude scale. That scale is
/// valid, and the inverse transform still reconstructs the signal.
#[test]
fn negative_sum_window_round_trips() {
    let window = Window::<f64>::from_coefficients(vec![-1.0; 8]);
    let signal = test_signal(64);
    let mut stft = Stft::builder()
        .window(window)
        .hop_size(4)
        .scaling(Scaling::Magnitude)
        .build()
        .unwrap();
    assert!(stft.scale() < 0.0);

    let spec = stft.spectrogram(&signal);
    let recon = stft.inverse().unwrap().reconstruct(&spec).unwrap();
    for (a, b) in recon.iter().zip(&signal) {
        assert!((a - b).abs() < 1e-12);
    }
}

/// Draining after every column (twice, to check that a repeated drain adds
/// nothing) gives the same signal as one `finish`, for every hop up to the
/// frame length and with and without centered framing.
#[test]
fn drain_ready_matches_finish() {
    let signal = test_signal(500);
    for center in [false, true] {
        for hop in [8, 16, 24, 32] {
            let mut stft = Stft::builder()
                .window(Window::<f64>::hann(32))
                .hop_size(hop)
                .center(center)
                .build()
                .unwrap();
            let spec = stft.spectrogram(&signal);
            let whole = stft.inverse().unwrap().reconstruct(&spec).unwrap();

            let mut istft = stft.inverse().unwrap();
            let mut streamed = Vec::new();
            for column in spec.columns() {
                istft.process_column(column).unwrap();
                let before = streamed.len();
                let drained = istft.drain_ready(&mut streamed);
                assert_eq!(drained, streamed.len() - before);
                assert_eq!(istft.drain_ready(&mut streamed), 0);
            }
            assert!(!streamed.is_empty(), "draining must move samples out");
            streamed.extend(istft.finish());

            assert_eq!(
                streamed.len(),
                whole.len(),
                "center = {center}, hop = {hop}"
            );
            for (a, b) in streamed.iter().zip(&whole) {
                assert!((a - b).abs() < 1e-12, "center = {center}, hop = {hop}");
            }
        }
    }
}
