use std::{f32::consts::PI, io::Cursor};

use anyhow::{Context, Result};
use ndarray::{Array1, Array2, Array4, Axis};
use realfft::RealFftPlanner;
use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use symphonia::core::{audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymphoniaError, formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint};

// const parameters for audio preparation
const TARGET_SAMPLE_RATE: usize = 48_000;
const DURATION_SECS: usize = 10;
const TARGET_SAMPLES: usize = TARGET_SAMPLE_RATE * DURATION_SECS;
const N_FFT: usize = 1024;
const HOP_LENGTH: usize = 480;
const N_MELS: usize = 64;
const F_MIN: f32 = 50.0;
const F_MAX: f32 = 14_000.0;

pub fn decode_to_mono(audio_bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let cursor = Cursor::new(audio_bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());

    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("File format not recignized")?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .context("No default path")?;

    let src_sample_rate = track
        .codec_params
        .sample_rate
        .context("Unknown sample frequency")?;
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Audio decoder error")?;

    let mut mono_samples = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(err.into()),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = decoder.decode(&packet)?;
        let spec = *decoded.spec();
        let channels = spec.channels.count();

        let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sample_buf.copy_interleaved_ref(decoded);

        for frame in sample_buf.samples().chunks(channels) {
            let avg = frame.iter().sum::<f32>() / channels as f32;
            mono_samples.push(avg);
        }
    }

    Ok((mono_samples, src_sample_rate))
}

pub fn prepare_waveform(samples: Vec<f32>, src_sample_rate: u32) -> Result<Vec<f32>> {
    let mut resampled = if src_sample_rate as usize != TARGET_SAMPLE_RATE {
        let chunk_size = 1024;
        let params = SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        };

        let ratio = TARGET_SAMPLE_RATE as f64 / src_sample_rate as f64;
        let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)?;

        let mut output = Vec::with_capacity(
            (samples.len() as f64 * ratio).ceil() as usize + chunk_size,
        );

        for chunk in samples.chunks(chunk_size) {
            let mut input_chunk = chunk.to_vec();
            if input_chunk.len() < chunk_size {
                input_chunk.resize(chunk_size, 0.0);
            }
            let out = resampler.process(&[input_chunk], None)?;
            output.extend_from_slice(&out[0]);
        }
        output
    } else {
        samples
    };

    resampled.truncate(TARGET_SAMPLES);
    if resampled.len() < TARGET_SAMPLES {
        resampled.resize(TARGET_SAMPLES, 0.0);
    }

    Ok(resampled)
}

pub fn compute_log_mel(waveform: &[f32]) -> Result<Array4<f32>> {
    let pad = N_FFT / 2;
    let mut padded = Vec::with_capacity(waveform.len() + 2 * pad);
    padded.resize(pad, 0.0);
    padded.extend_from_slice(waveform);
    padded.resize(padded.len() + pad, 0.0);

    let hann_window: Vec<f32> = (0..N_FFT)
        .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / N_FFT as f32).cos()))
        .collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut fft_in = r2c.make_input_vec();
    let mut fft_out = r2c.make_output_vec();

    let n_frames = (padded.len() - N_FFT) / HOP_LENGTH + 1;
    let n_freqs = N_FFT / 2 + 1;
    let mut power_spec = Array2::<f32>::zeros((n_frames, n_freqs));

    for frame_idx in 0..n_frames {
        let start = frame_idx * HOP_LENGTH;
        for i in 0..N_FFT {
            fft_in[i] = padded[start + i] * hann_window[i];
        }

        r2c.process(&mut fft_in, &mut fft_out)?;

        for (freq_idx, c) in fft_out.iter().enumerate() {
            power_spec[[frame_idx, freq_idx]] = c.norm_sqr();
        }
    }

    let mel_basis = build_mel_filterbank();
    let mel_spec = power_spec.dot(&mel_basis);

    let log_mel = mel_spec.mapv(|v| v.max(1e-10).ln());

    Ok(log_mel.insert_axis(Axis(0)).insert_axis(Axis(0)))
}

fn build_mel_filterbank() -> Array2<f32> {
    let hz_to_mel = |hz: f32| 2595.0 * (1.0 + hz / 700.0).log10();
    let mel_to_hz = |mel: f32| 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0);

    let mel_points = Array1::linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MELS + 2);
    let hz_points = mel_points.mapv(mel_to_hz);

    let bins: Vec<usize> = hz_points
        .iter()
        .map(|&hz| ((N_FFT + 1) as f32 * hz / TARGET_SAMPLE_RATE as f32).floor() as usize)
        .collect();

    let n_freqs = N_FFT / 2 + 1;
    let mut filterbank = Array2::<f32>::zeros((n_freqs, N_MELS));

    for m in 0..N_MELS {
        let left = bins[m];
        let center = bins[m + 1];
        let right = bins[m + 2];

        for k in left..center {
            if center > left {
                filterbank[[k, m]] = (k - left) as f32 / (center - left) as f32;
            }
        }
        for k in center..right {
            if right > center {
                filterbank[[k, m]] = (right - k) as f32 / (right - center) as f32;
            }
        }
    }

    filterbank
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_expected_log_mel_shape_for_sine_wave() {
        let sine: Vec<f32> = (0..(2 * TARGET_SAMPLE_RATE))
            .map(|i| (2.0 * PI * 440.0 * i as f32 / TARGET_SAMPLE_RATE as f32).sin())
            .collect();

        let prepared = prepare_waveform(sine, TARGET_SAMPLE_RATE as u32).unwrap();
        assert_eq!(prepared.len(), TARGET_SAMPLES);

        let log_mel = compute_log_mel(&prepared).unwrap();
        assert_eq!(log_mel.shape(), &[1, 1, 1001, 64]);
        assert!(!log_mel.iter().any(|x| x.is_nan()));
    }
}