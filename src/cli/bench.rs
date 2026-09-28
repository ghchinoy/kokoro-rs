//! cli/bench.rs
//! `kokoro-cli bench`: a long-lived benchmarking mode for external harnesses.
//!
//! The model is loaded once (and the load is timed), then JSON requests are read
//! from stdin, one per line:
//!
//!   {"id": "short-01", "text": "Hello there.", "voice": "am_puck", "out": "/tmp/a.wav", "speed": 1.0}
//!
//! For each request the full utterance is synthesized, and — to approximate a
//! sentence-chunked streaming deployment — the time to synthesize only the first
//! sentence is measured separately. Each result is printed to stdout as a single
//! line prefixed with `RESULT ` followed by JSON, so harnesses can ignore the
//! engine's human-readable status output.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::time::Instant;

use super::{get_default_model_dir, resolve_voice_id, BenchArgs};

#[derive(Deserialize)]
struct BenchRequest {
    id: String,
    text: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    out: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
}

#[derive(Serialize)]
struct BenchResult {
    kind: &'static str,
    id: String,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// Model load time (only on the "load" record).
    #[serde(skip_serializing_if = "Option::is_none")]
    load_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_sentence_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sentences: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_rate: Option<u32>,
}

impl BenchResult {
    fn new(kind: &'static str, id: String) -> Self {
        Self {
            kind,
            id,
            ok: true,
            error: None,
            load_ms: None,
            total_ms: None,
            first_sentence_ms: None,
            sentences: None,
            audio_s: None,
            sample_rate: None,
        }
    }
}

fn emit(r: &BenchResult) {
    let line = serde_json::to_string(r).unwrap_or_else(|_| "{}".to_string());
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "RESULT {}", line);
    let _ = out.flush();
}

/// Splits text into sentences on terminal punctuation followed by whitespace.
/// Deliberately simple: it only has to approximate what a streaming front end
/// would hand to the engine as its first chunk.
pub(crate) fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let terminal = matches!(c, '.' | '!' | '?');
        let next_is_space = chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if terminal && next_is_space {
            let s = cur.trim().to_string();
            if !s.is_empty() {
                out.push(s);
            }
            cur.clear();
        }
    }
    let s = cur.trim().to_string();
    if !s.is_empty() {
        out.push(s);
    }
    out
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn write_wav(path: &str, samples: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: crate::tts::CHANNELS,
        sample_rate: crate::tts::SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        w.write_sample(v).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

pub fn handle_bench(args: &BenchArgs) -> Result<(), String> {
    let dir = get_default_model_dir(&args.model_dir);
    if !dir.join("voices.json").exists() {
        return Err(format!(
            "Model directory not found: {:?} (run 'kokoro-cli setup')",
            dir
        ));
    }

    let t_load = Instant::now();
    let mut engine = crate::tts::KokoroEngine::new(&dir, args.verbose)
        .map_err(|e| format!("Failed to initialize TTS engine: {}", e))?;
    let mut load = BenchResult::new("load", "load".to_string());
    load.load_ms = Some(ms(t_load));
    emit(&load);

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req: BenchRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                let mut r = BenchResult::new("synth", String::new());
                r.ok = false;
                r.error = Some(format!("bad request: {}", e));
                emit(&r);
                continue;
            }
        };
        let mut res = BenchResult::new("synth", req.id.clone());
        let voice = req.voice.clone().unwrap_or_else(|| args.voice.clone());
        let speed = req.speed.unwrap_or(1.0);

        let outcome = (|| -> Result<(), String> {
            let voice_id = resolve_voice_id(&dir, &voice)?;
            let sentences = split_sentences(&req.text);
            res.sentences = Some(sentences.len());

            if sentences.len() > 1 {
                let t = Instant::now();
                engine
                    .generate_audio(&sentences[0], voice_id, speed, args.verbose)
                    .map_err(|e| e.to_string())?;
                res.first_sentence_ms = Some(ms(t));
            }

            let t = Instant::now();
            let audio = engine
                .generate_audio(&req.text, voice_id, speed, args.verbose)
                .map_err(|e| e.to_string())?;
            res.total_ms = Some(ms(t));
            if res.first_sentence_ms.is_none() {
                res.first_sentence_ms = res.total_ms;
            }
            res.audio_s = Some(audio.len() as f64 / crate::tts::SAMPLE_RATE as f64);
            res.sample_rate = Some(crate::tts::SAMPLE_RATE);

            if let Some(out) = &req.out {
                write_wav(out, &audio)?;
            }
            Ok(())
        })();

        if let Err(e) = outcome {
            res.ok = false;
            res.error = Some(e);
        }
        emit(&res);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::split_sentences;

    #[test]
    fn splits_on_terminal_punctuation() {
        assert_eq!(
            split_sentences("Hi there! My name is Jibo. What now?"),
            vec!["Hi there!", "My name is Jibo.", "What now?"]
        );
    }

    #[test]
    fn keeps_decimals_and_trailing_fragment() {
        assert_eq!(
            split_sentences("I had $1.50 today. And then"),
            vec!["I had $1.50 today.", "And then"]
        );
    }
}
