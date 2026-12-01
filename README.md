# ruststft

[![CI](https://github.com/sunsided/stft/actions/workflows/ci.yml/badge.svg)](https://github.com/sunsided/stft/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ruststft.svg)](https://crates.io/crates/ruststft)
[![docs.rs](https://img.shields.io/docsrs/ruststft)](https://docs.rs/ruststft)
[![MSRV](https://img.shields.io/badge/MSRV-1.85-blue.svg)](https://www.rust-lang.org)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-success.svg)](https://github.com/rust-secure-code/safety-dance/)
![license](https://img.shields.io/crates/l/ruststft.svg)

A complete [short-time Fourier transform](https://en.wikipedia.org/wiki/Short-time_Fourier_transform)
toolkit for Rust: forward **and** inverse STFT, a rich window library, batch and
streaming APIs, and optional mel spectrograms / MFCCs.

- **Forward STFT** over real signals, streaming or batch, backed by
  [`realfft`](https://crates.io/crates/realfft) (≈2× faster and half the memory
  of a full complex FFT on real input).
- **Complex-input STFT** (`ComplexStft`) for IQ / baseband signals: all
  `fft_size` bins, signed frequencies and `fftshift`, so the sign of a Doppler
  shift survives. `ComplexIstft` inverts it.
- **Inverse STFT** with weighted overlap-add (WOLA) for perfect reconstruction,
  streaming or batch.
- **Windows**: rectangular, Hann, Hamming, Blackman, Blackman-Harris, Nuttall,
  flat-top, Bartlett, triangular, Welch, cosine, Tukey, Kaiser, Gaussian -
  periodic (spectral-analysis) or symmetric (filter-design).
- **Spectrum helpers**: magnitude, power, phase, decibel conversions, and
  `fftshift`/`ifftshift`.
- **Mel & MFCC** (`mel` feature): librosa-compatible filterbank, mel scales and
  an orthonormal DCT-II.
- **`#![forbid(unsafe_code)]`** - 100% safe Rust.
- **`no_std`** (with `alloc`) for the window, spectrum and mel math.

## Install

```toml
[dependencies]
ruststft = "0.4"
```

Minimum supported Rust version: **1.85**.

## Batch spectrogram

```rust
use ruststft::{Stft, Window};

let fs = 8_000.0;
let signal: Vec<f64> = (0..8_000)
    .map(|n| (2.0 * std::f64::consts::PI * 1_000.0 * n as f64 / fs).sin())
    .collect();

let mut stft = Stft::builder()
    .window(Window::<f64>::hann(1024))
    .hop_size(256)
    .center(true)
    .build()
    .unwrap();

let spec = stft.spectrogram(&signal);
assert_eq!(spec.n_freqs(), 1024 / 2 + 1); // includes the Nyquist bin
```

## Perfect reconstruction (STFT → ISTFT)

```rust
use ruststft::{Stft, Window};

let signal: Vec<f64> = (0..8_000).map(|n| (n as f64 * 0.01).sin()).collect();

let mut stft = Stft::builder()
    .window(Window::<f64>::hann(1024))
    .hop_size(256)       // 75% overlap: Hann is COLA-compliant
    .center(true)
    .build()
    .unwrap();

let spec = stft.spectrogram(&signal);
let recon = stft
    .inverse()
    .unwrap()
    .reconstruct_with_len(&spec, signal.len())
    .unwrap();
assert_eq!(recon.len(), signal.len());
// recon matches `signal` in the interior to ~machine precision.
```

`reconstruct` without a length returns only the samples the frames reach,
which can be up to `hop - 1` fewer than the input.

## Streaming

```rust
use ruststft::{Complex, Stft, Window};

let mut stft = Stft::builder()
    .window(Window::<f32>::hann(1024))
    .hop_size(512)
    .build()
    .unwrap();

let mut column = vec![Complex::new(0.0f32, 0.0); stft.n_freqs()];
let chunk: Vec<f32> = (0..3000).map(|x| x as f32).collect();

stft.append(&chunk);
while stft.ready() {
    stft.process_into(&mut column).unwrap();
    // ... use `column` ...
    stft.step();
}
```

The inverse streams too: feed columns with `process_column` and collect the
finished samples with `drain_ready`, so memory stays bounded on long signals.

```rust
use ruststft::{Stft, Window};

let mut stft = Stft::builder()
    .window(Window::<f32>::hann(1024))
    .hop_size(256)
    .build()
    .unwrap();
let mut istft = stft.inverse().unwrap();

let chunk: Vec<f32> = (0..3000).map(|x| (x as f32 * 0.01).sin()).collect();
let mut output = Vec::new();

stft.append(&chunk);
for column in stft.columns() {
    istft.process_column(&column).unwrap();
    istft.drain_ready(&mut output); // ... use the new samples in `output` ...
}
output.extend(istft.finish());
```

## Complex input (IQ)

`ComplexStft` takes complex samples and keeps all `fft_size` bins, so
negative and positive frequencies stay apart (for example, approaching vs.
receding targets in radar micro-Doppler). `freqs` gives signed frequencies in
FFT order; `spectrum::fftshift` sorts bins into ascending order.

```rust
use ruststft::{spectrum, Complex, ComplexStft, Window};

// A complex tone at -1 kHz, sampled at 8 kHz.
let fs = 8_000.0;
let signal: Vec<Complex<f64>> = (0..4_096)
    .map(|n| Complex::from_polar(1.0, -2.0 * std::f64::consts::PI * 1_000.0 * n as f64 / fs))
    .collect();

let mut stft = ComplexStft::builder()
    .window(Window::<f64>::hann(256))
    .hop_size(64)
    .build_complex()
    .unwrap();
let spec = stft.spectrogram(&signal);

let mut freqs = stft.freqs(fs); // -4000 Hz .. +3968.75 Hz after the shift
let mut column = spec.column(0).to_vec();
spectrum::fftshift(&mut freqs);
spectrum::fftshift(&mut column);

let power = spectrum::power(&column);
let peak = (0..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b])).unwrap();
assert_eq!(freqs[peak], -1_000.0);

// `inverse()` reconstructs the complex signal.
let recon = stft.inverse().unwrap().reconstruct(&spec).unwrap();
assert!((recon[1_000] - signal[1_000]).norm() < 1e-9);
```

## Examples

Runnable programs live in [`examples/`](examples):

```sh
cargo run --example spectrogram         # chirp -> magnitude spectrogram in dB
cargo run --example roundtrip           # STFT -> ISTFT perfect reconstruction
cargo run --example mfcc --features mel # power -> mel -> dB -> MFCCs
```

## Feature flags

| Feature   | Default | Description                                              |
|-----------|:-------:|----------------------------------------------------------|
| `std`     |   yes   | FFT-backed processors (`Stft`, `Istft`, batch). Required for the transforms. |
| `mel`     |   no    | Mel filterbank, mel scales, and DCT-II for MFCCs.        |
| `ndarray` |   no    | `Spectrogram::to_array2` (`[n_freqs, n_frames]`).        |
| `rayon`   |   no    | Parallel per-frame batch spectrograms.                   |
| `serde`   |   no    | (De)serialize configuration and window descriptions.     |
| `wasm_simd` | no    | WASM `simd128` FFT kernels (implies `std`; build with `-C target-feature=+simd128`). |

Without the default `std` feature the crate builds as `no_std` (with `alloc`),
exposing the window library, the [`spectrum`](https://docs.rs/ruststft/latest/ruststft/spectrum/)
helpers and the [`mel`](https://docs.rs/ruststft/latest/ruststft/mel/) math. The
FFT processors require `std` because the FFT backend does.

## Migrating from 0.3

`0.4` is a breaking redesign. Rough mapping:

| 0.3                                   | 0.4                                            |
|---------------------------------------|------------------------------------------------|
| `STFT::new(WindowType::Hanning, w, s)`| `Stft::builder().window(Window::hann(w)).hop_size(s).build()?` |
| `WindowType::Hanning` (etc.)          | `Window::hann(len)` / `WindowFunction::Hann`   |
| `stft.append_samples(x)`              | `stft.append(x)`                               |
| `stft.contains_enough_to_compute()`   | `stft.ready()`                                 |
| `stft.compute_complex_column(&mut c)` | `stft.process_into(&mut c)?`                   |
| `stft.move_to_next_column()`          | `stft.step()`                                  |
| `stft.output_size()` (= `fft/2`)      | `stft.n_freqs()` (= `fft/2 + 1`, fixes Nyquist)|
| `compute_magnitude_column` / `compute_column` | `spectrum::magnitude` / `power_to_db` on a column |
| (no inverse)                          | `stft.inverse()?.reconstruct(&spec)?`          |

See [`CHANGELOG.md`](CHANGELOG.md) for details.

## [Contributing](contributing.md)

Licensed under either of [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at
your option.
