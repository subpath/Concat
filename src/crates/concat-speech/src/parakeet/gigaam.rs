// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! GigaAM v3 (`e2e_rnnt`): Russian captions with punctuation and capitals.
//!
//! Sber's model (MIT), as the int8 ONNX export of `istupakov/gigaam-v3-onnx`.
//! A transducer like Parakeet, so the download, the windows and the greedy
//! loop are the parent module's. The front end differs: 64 HTK mel filters,
//! a 20 ms periodic Hann window every 10 ms with no padding, `ln` of the
//! energy clamped to `1e-9..1e9`, no pre-emphasis and no normalisation. The
//! encoder gives a frame every 40 ms.

use super::*;

/// The model's id, as Settings and a request name it.
pub const ID: &str = "gigaam-v3-e2e-rnnt";

macro_rules! upstream {
    ($file:literal) => {
        concat!(
            "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/7f6d12bba540bd0b3bb1c198ad18d7e5b0f043c2/",
            $file
        )
    };
}

/// Largest last, so a torn download costs the least.
const FILES: &[KnownModel] = &[
    KnownModel {
        id: "gigaam-v3_e2e_rnnt_vocab.txt",
        local: "tokens.txt",
        upstream: upstream!("v3_e2e_rnnt_vocab.txt"),
        bytes: 13_354,
        sha256: "39abae20e692998290c574e606f11a9edef2902a1995463fcff63d1490cf22b7",
    },
    KnownModel {
        id: "gigaam-v3_e2e_rnnt_joint.int8.onnx",
        local: "joint.int8.onnx",
        upstream: upstream!("v3_e2e_rnnt_joint.int8.onnx"),
        bytes: 687_791,
        sha256: "ade116563dbf66e503b0994efab6b5861412743e52bf31c39fc3fffa3783d5d1",
    },
    KnownModel {
        id: "gigaam-v3_e2e_rnnt_decoder.int8.onnx",
        local: "decoder.int8.onnx",
        upstream: upstream!("v3_e2e_rnnt_decoder.int8.onnx"),
        bytes: 1_159_170,
        sha256: "89014e134865615b91e037157e46e389b1271e6072460efc010ea08e61e23146",
    },
    KnownModel {
        id: "gigaam-v3_e2e_rnnt_encoder.int8.onnx",
        local: "encoder.int8.onnx",
        upstream: upstream!("v3_e2e_rnnt_encoder.int8.onnx"),
        bytes: 224_570_477,
        sha256: "4e0e076a6076cd110277e529b8ac8f32cd5297f7fbebad5341ae8ddb7d00817b",
    },
];

/// The whole model's size, for the settings row.
pub const BYTES: u64 = 13_354 + 687_791 + 1_159_170 + 224_570_477;

/// Where it lives: beside the whisper models, in a folder of its own.
pub fn folder(dirs: &AppDirs) -> PathBuf {
    dirs.data.join("whisper-models").join(ID)
}

/// Whether every file is on disk, whole.
pub fn installed(dirs: &AppDirs) -> bool {
    all_on_disk(FILES, &folder(dirs))
}

/// See [`super::sources`].
pub fn sources() -> (String, Vec<String>) {
    sources_of(FILES)
}

/// See [`super::download`].
pub fn download(
    dirs: &AppDirs,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<(), Halt> {
    fetch_all(FILES, &folder(dirs), ID, BYTES, cancel, progress)
}

/// Removes the model's files, closing it first where it is open.
pub fn delete(dirs: &AppDirs) -> Result<(), String> {
    remove(&folder(dirs))
}

const MELS: usize = 64;
/// Samples in a window and in its FFT: 20 ms.
const WINDOW_LEN: usize = 320;
/// Seconds per encoder frame.
const FRAME_SECONDS: f64 = 0.04;
const PRED_HIDDEN: usize = 320;

struct Mel {
    window: Vec<f32>,
    /// Each filter's weight at each FFT bin.
    filters: Vec<Vec<f32>>,
    fft: Arc<dyn realfft::RealToComplex<f32>>,
}

/// torchaudio's triangles: evenly spaced in HTK mels, peaks of one.
fn htk_filters() -> Vec<Vec<f32>> {
    let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let to_hz = |mel: f64| 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
    let top = to_mel(RATE as f64 / 2.0);
    let points: Vec<f64> = (0..MELS + 2)
        .map(|i| to_hz(top * i as f64 / (MELS + 1) as f64))
        .collect();
    points
        .windows(3)
        .map(|p| {
            (0..WINDOW_LEN / 2 + 1)
                .map(|k| {
                    let hz = k as f64 * RATE as f64 / WINDOW_LEN as f64;
                    let rising = (hz - p[0]) / (p[1] - p[0]);
                    let falling = (p[2] - hz) / (p[2] - p[1]);
                    rising.min(falling).max(0.0) as f32
                })
                .collect()
        })
        .collect()
}

impl Mel {
    fn new() -> Mel {
        let window = (0..WINDOW_LEN)
            .map(|i| {
                let turn = 2.0 * std::f64::consts::PI * i as f64 / WINDOW_LEN as f64;
                (0.5 - 0.5 * turn.cos()) as f32
            })
            .collect();
        Mel {
            window,
            filters: htk_filters(),
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(WINDOW_LEN),
        }
    }

    /// `MELS` rows of `frames` each, row-major, and the count of frames.
    fn features(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let frames = pcm.len().saturating_sub(WINDOW_LEN) / HOP + 1;
        let mut out = vec![0.0f32; MELS * frames];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        for frame in 0..frames {
            for (k, (x, w)) in input.iter_mut().zip(&self.window).enumerate() {
                let sample = pcm.get(frame * HOP + k).copied().unwrap_or(0.0);
                *x = if sample.is_finite() { sample * w } else { 0.0 };
            }
            // Fails only on wrong lengths, and these are the plan's own.
            if self.fft.process(&mut input, &mut spectrum).is_err() {
                continue;
            }
            for (mel, weights) in self.filters.iter().enumerate() {
                let energy: f32 = weights
                    .iter()
                    .zip(&spectrum)
                    .map(|(w, c)| w * c.norm_sqr())
                    .sum();
                out[mel * frames + frame] = energy.clamp(1e-9, 1e9).ln();
            }
        }
        (out, frames)
    }
}

struct Nets {
    decoder: concat_infer::Shared,
    joint: concat_infer::Shared,
    blank: usize,
}

impl Transducer for Nets {
    type State = (Vec<f32>, Vec<f32>);

    fn start(&self) -> Self::State {
        (vec![0.0; PRED_HIDDEN], vec![0.0; PRED_HIDDEN])
    }

    fn predict(
        &mut self,
        token: usize,
        state: &Self::State,
    ) -> Result<(Vec<f32>, Self::State), String> {
        let shape = [1usize, 1, PRED_HIDDEN];
        lock(&self.decoder)?.run(|session| {
            let fail = |error: concat_infer::ort::Error| format!("captions: prediction: {error}");
            let outputs = session
                .run(concat_infer::ort::inputs![
                    Tensor::from_array(([1usize, 1], vec![token as i64])).map_err(fail)?,
                    TensorRef::from_array_view((shape, state.0.as_slice())).map_err(fail)?,
                    TensorRef::from_array_view((shape, state.1.as_slice())).map_err(fail)?,
                ])
                .map_err(fail)?;
            let take = |index: usize| -> Result<Vec<f32>, String> {
                Ok(outputs[index]
                    .try_extract_tensor::<f32>()
                    .map_err(fail)?
                    .1
                    .to_vec())
            };
            Ok((take(0)?, (take(1)?, take(2)?)))
        })
    }

    fn joint(&mut self, frame: &[f32], prediction: &[f32]) -> Result<Vec<f32>, String> {
        let mut logits = lock(&self.joint)?.run(|session| {
            let fail = |error: concat_infer::ort::Error| format!("captions: joint: {error}");
            let outputs = session
                .run(concat_infer::ort::inputs![
                    TensorRef::from_array_view(([1usize, frame.len(), 1], frame)).map_err(fail)?,
                    TensorRef::from_array_view(([1usize, prediction.len(), 1], prediction))
                        .map_err(fail)?,
                ])
                .map_err(fail)?;
            Ok(outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(fail)?
                .1
                .to_vec())
        })?;
        // A plain RNN-T has no duration head. Saying "stay" after a token
        // and "move one" after a blank lets the TDT loop decode it.
        let blank = argmax(&logits) == self.blank;
        logits.extend(if blank { [0.0, 1.0] } else { [1.0, 0.0] });
        Ok(logits)
    }
}

/// The three networks and the vocabulary, open.
pub struct GigaAm {
    encoder: concat_infer::Shared,
    nets: Nets,
    vocab: Vec<String>,
    mel: Mel,
}

impl GigaAm {
    /// See [`Parakeet::open`].
    pub fn open(dirs: &AppDirs, loading: &mut dyn FnMut()) -> Result<GigaAm, String> {
        let dir = folder(dirs);
        if !installed(dirs) {
            return Err("the Russian captions model is not downloaded - see Settings".into());
        }
        let vocab = read_vocab(&dir.join("tokens.txt"))?;
        let mut told = false;
        let mut once = || {
            if !told {
                told = true;
                loading();
            }
        };
        Ok(GigaAm {
            encoder: concat_infer::cached(&dir.join("encoder.int8.onnx"), ENCODER, &mut once)?,
            nets: Nets {
                decoder: concat_infer::cached(&dir.join("decoder.int8.onnx"), STEP, &mut once)?,
                joint: concat_infer::cached(&dir.join("joint.int8.onnx"), STEP, &mut once)?,
                blank: vocab.len() - 1,
            },
            vocab,
            mel: Mel::new(),
        })
    }
}

impl Recogniser for GigaAm {
    fn recognise(
        &mut self,
        pcm16k: &[f32],
        _language: Option<&str>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f64),
    ) -> Result<Vec<Word>, Halt> {
        let pad = vec![0.0f32; (TAIL_PAD * RATE as f64) as usize];
        let mut words = Vec::new();
        for pair in cuts(pcm16k).windows(2) {
            if cancel.load(Ordering::Relaxed) {
                return Err(Halt::Cancelled);
            }
            let (from, to) = (pair[0], pair[1]);
            let window = [&pcm16k[from..to], &pad].concat();
            let (features, count) = self.mel.features(&window);
            let (frames, count, dim) = encode(&self.encoder, &features, MELS, count)?;
            let tokens = greedy_tdt(
                &mut self.nets,
                &frames,
                count,
                dim,
                self.vocab.len(),
                &[0, 1],
                cancel,
            )?;
            let offset = from as f64 / RATE as f64;
            let end = to as f64 / RATE as f64;
            words.extend(
                words_at(&tokens, &self.vocab, offset, FRAME_SECONDS)
                    .into_iter()
                    .map(|mut word| {
                        word.end = word.end.min(end);
                        word.start = word.start.min(word.end);
                        word
                    }),
            );
            progress(end);
        }
        Ok(words)
    }
}
