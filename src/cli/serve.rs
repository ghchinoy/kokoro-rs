//! cli/serve.rs
//! `kokoro-cli serve`: persistent warm worker mode speaking JSON-lines over stdin/stdout.
//!
//! Startup handshake on stdout:
//!   RESULT {"kind":"ready","id":"ready","ok":true,"load_ms":2050.1,"sample_rate":24000}
//!
//! Per-line JSON request on stdin:
//!   {"id":"req-1","text":"naˈmaːɾiɛ!","phonemes":true,"voice":"ef_dora","speed":0.85,"out":"/tmp/out.wav"}
//!
//! Per-request response on stdout (flushed immediately):
//!   RESULT {"kind":"synth","id":"req-1","ok":true,"total_ms":341.2,"audio_s":1.12,"sample_rate":24000,"out":"/tmp/out.wav"}
//!   RESULT {"kind":"synth","id":"req-1","ok":false,"error":"..."}

use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::time::Instant;

use super::{
    get_default_model_dir, load_voices_meta, resolve_voice_blend_in, write_wav, ServeArgs,
    VoiceMeta,
};
use crate::tts::VoiceBlend;

const MIN_SPEED: f32 = 0.5;
const MAX_SPEED: f32 = 2.0;

#[derive(Debug, Deserialize)]
struct RawServeRequest {
    #[serde(default)]
    id: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    phonemes: bool,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    out: Option<String>,
}

#[derive(Debug, PartialEq)]
struct ValidatedServeRequest {
    id: String,
    text: String,
    phonemes: bool,
    voice: VoiceBlend,
    speed: f32,
    out: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct ServeResult {
    kind: String,
    id: String,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    out: Option<String>,
}

impl ServeResult {
    fn ready(load_ms: f64) -> Self {
        Self {
            kind: "ready".to_string(),
            id: "ready".to_string(),
            ok: true,
            error: None,
            load_ms: Some(load_ms),
            total_ms: None,
            audio_s: None,
            sample_rate: Some(crate::tts::SAMPLE_RATE),
            out: None,
        }
    }

    fn synth_ok(id: String, total_ms: f64, audio_s: f64, out: String) -> Self {
        Self {
            kind: "synth".to_string(),
            id,
            ok: true,
            error: None,
            load_ms: None,
            total_ms: Some(total_ms),
            audio_s: Some(audio_s),
            sample_rate: Some(crate::tts::SAMPLE_RATE),
            out: Some(out),
        }
    }

    fn synth_err(id: String, error: String) -> Self {
        Self {
            kind: "synth".to_string(),
            id,
            ok: false,
            error: Some(error),
            load_ms: None,
            total_ms: None,
            audio_s: None,
            sample_rate: None,
            out: None,
        }
    }
}

fn format_result_line(r: &ServeResult) -> String {
    let json = serde_json::to_string(r).unwrap_or_else(|_| "{}".to_string());
    format!("RESULT {}", json)
}

fn emit_to<W: Write>(out: &mut W, r: &ServeResult) -> std::io::Result<()> {
    writeln!(out, "{}", format_result_line(r))?;
    out.flush()
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn validate_request(
    line: &str,
    voices: &[VoiceMeta],
    default_voice: &VoiceBlend,
) -> Result<ValidatedServeRequest, (String, String)> {
    let raw: RawServeRequest =
        serde_json::from_str(line).map_err(|e| (String::new(), format!("bad request: {}", e)))?;
    let id = raw.id;

    let text = match raw.text {
        Some(t) if !t.trim().is_empty() => t,
        Some(_) => return Err((id, "field 'text' must not be empty".to_string())),
        None => return Err((id, "missing required field 'text'".to_string())),
    };

    let out = match raw.out {
        Some(o) if !o.trim().is_empty() => o,
        Some(_) => return Err((id, "field 'out' must not be empty".to_string())),
        None => return Err((id, "missing required field 'out'".to_string())),
    };

    let speed = raw.speed.unwrap_or(1.0);
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err((
            id,
            format!(
                "invalid speed {}: must be finite and within {}..={}",
                speed, MIN_SPEED, MAX_SPEED
            ),
        ));
    }

    let voice = match raw.voice {
        Some(spec) => resolve_voice_blend_in(voices, &spec).map_err(|e| (id.clone(), e))?,
        None => default_voice.clone(),
    };

    Ok(ValidatedServeRequest {
        id,
        text,
        phonemes: raw.phonemes,
        voice,
        speed,
        out,
    })
}

fn process_stream<R, W, F>(
    reader: R,
    writer: &mut W,
    voices: &[VoiceMeta],
    default_voice: &VoiceBlend,
    mut synth_fn: F,
) -> Result<(), String>
where
    R: BufRead,
    W: Write,
    F: FnMut(&ValidatedServeRequest) -> Result<f64, String>,
{
    for line in reader.lines() {
        let line = line.map_err(|e| format!("Failed to read stdin: {}", e))?;
        if line.trim().is_empty() {
            continue;
        }

        let res = match validate_request(&line, voices, default_voice) {
            Ok(req) => {
                let t = Instant::now();
                match synth_fn(&req) {
                    Ok(audio_s) => ServeResult::synth_ok(req.id, ms(t), audio_s, req.out),
                    Err(err) => ServeResult::synth_err(req.id, err),
                }
            }
            Err((id, err)) => ServeResult::synth_err(id, err),
        };

        emit_to(writer, &res).map_err(|e| format!("Failed to write stdout: {}", e))?;
    }
    Ok(())
}

pub fn handle_serve(args: &ServeArgs) -> Result<(), String> {
    let dir = get_default_model_dir(&args.model_dir);
    if !dir.join("voices.json").exists() {
        return Err(format!(
            "Model directory not found: {:?} (run 'kokoro-cli setup')",
            dir
        ));
    }

    let voices = load_voices_meta(&dir)?;
    let default_voice = resolve_voice_blend_in(&voices, &args.voice)?;

    let t_load = Instant::now();
    let mut engine = crate::tts::KokoroEngine::new_quiet(&dir, args.verbose)
        .map_err(|e| format!("Failed to initialize TTS engine: {}", e))?;

    let stdout = std::io::stdout();
    let mut out_lock = stdout.lock();
    emit_to(&mut out_lock, &ServeResult::ready(ms(t_load)))
        .map_err(|e| format!("Failed to write ready handshake: {}", e))?;

    let stdin = std::io::stdin();
    let in_lock = stdin.lock();
    process_stream(in_lock, &mut out_lock, &voices, &default_voice, |req| {
        let audio = if req.phonemes {
            engine.generate_audio_from_phonemes(&req.text, &req.voice, req.speed, args.verbose)
        } else {
            engine.generate_audio(&req.text, &req.voice, req.speed, args.verbose)
        }
        .map_err(|e| e.to_string())?;

        write_wav(&req.out, &audio)?;
        Ok(audio.len() as f64 / crate::tts::SAMPLE_RATE as f64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn embedded_voices() -> Vec<VoiceMeta> {
        serde_json::from_str(include_str!("../../assets/voices.json")).unwrap()
    }

    #[test]
    fn test_validate_request_defaults_and_blended_voice() {
        let voices = embedded_voices();
        let default_voice = VoiceBlend::single(0);

        let minimal = r#"{"text":"Hello","out":"/tmp/a.wav"}"#;
        let parsed = validate_request(minimal, &voices, &default_voice).unwrap();
        assert_eq!(parsed.id, "");
        assert_eq!(parsed.text, "Hello");
        assert!(!parsed.phonemes);
        assert_eq!(parsed.voice, VoiceBlend::single(0));
        assert_eq!(parsed.speed, 1.0);
        assert_eq!(parsed.out, "/tmp/a.wav");

        let full = r#"{"id":"req-1","text":"naˈmaːɾiɛ!","phonemes":true,"voice":"ef_dora:0.7,bf_emma:0.3","speed":0.85,"out":"/tmp/out.wav"}"#;
        let parsed = validate_request(full, &voices, &default_voice).unwrap();
        assert_eq!(parsed.id, "req-1");
        assert!(parsed.phonemes);
        assert!((parsed.speed - 0.85).abs() < 1e-6);
        assert_eq!(parsed.voice.components().len(), 2);
        assert_eq!(parsed.voice.components()[0].0, 28);
        assert_eq!(parsed.voice.components()[1].0, 21);
    }

    #[test]
    fn test_validate_request_rejects_out_of_range_speed_and_missing_fields() {
        let voices = embedded_voices();
        let default_voice = VoiceBlend::single(0);

        // Speed below 0.5 or above 2.0 rejected with preserved request ID
        let too_slow = r#"{"id":"s1","text":"hi","speed":0.49,"out":"/tmp/a.wav"}"#;
        let (id, err) = validate_request(too_slow, &voices, &default_voice).unwrap_err();
        assert_eq!(id, "s1");
        assert!(err.contains("0.5..=2"));

        let too_fast = r#"{"id":"s2","text":"hi","speed":2.01,"out":"/tmp/a.wav"}"#;
        let (id, err) = validate_request(too_fast, &voices, &default_voice).unwrap_err();
        assert_eq!(id, "s2");
        assert!(err.contains("0.5..=2"));

        // Boundary speeds accepted
        let min_ok = r#"{"id":"s3","text":"hi","speed":0.5,"out":"/tmp/a.wav"}"#;
        assert!(validate_request(min_ok, &voices, &default_voice).is_ok());
        let max_ok = r#"{"id":"s4","text":"hi","speed":2.0,"out":"/tmp/a.wav"}"#;
        assert!(validate_request(max_ok, &voices, &default_voice).is_ok());

        // Missing or empty text/out rejected
        let no_out = r#"{"id":"m1","text":"hi"}"#;
        let (id, err) = validate_request(no_out, &voices, &default_voice).unwrap_err();
        assert_eq!(id, "m1");
        assert!(err.contains("out"));

        let empty_text = r#"{"id":"m2","text":"   ","out":"/tmp/a.wav"}"#;
        let (id, err) = validate_request(empty_text, &voices, &default_voice).unwrap_err();
        assert_eq!(id, "m2");
        assert!(err.contains("text"));
    }

    #[test]
    fn test_process_stream_error_recovery_and_protocol_formatting() {
        let voices = embedded_voices();
        let default_voice = VoiceBlend::single(28);

        let input = concat!(
            "\n",
            "{not valid json}\n",
            r#"{"id":"bad-voice","text":"hi","voice":"does_not_exist","out":"/tmp/x.wav"}"#,
            "\n",
            r#"{"id":"bad-speed","text":"hi","speed":3.5,"out":"/tmp/x.wav"}"#,
            "\n",
            r#"{"id":"synth-fail","text":"boom","phonemes":true,"out":"/tmp/x.wav"}"#,
            "\n",
            r#"{"id":"good-1","text":"naˈmaːɾiɛ!","phonemes":true,"voice":"ef_dora:0.7,bf_emma:0.3","speed":0.85,"out":"/tmp/ok.wav"}"#,
            "\n",
        );

        let mut out_buf = Vec::new();
        let mut synth_calls = 0usize;
        process_stream(
            Cursor::new(input.as_bytes()),
            &mut out_buf,
            &voices,
            &default_voice,
            |req| {
                synth_calls += 1;
                if req.text == "boom" {
                    Err("simulated ONNX failure".to_string())
                } else {
                    Ok(1.25)
                }
            },
        )
        .unwrap();

        assert_eq!(synth_calls, 2);
        let output = String::from_utf8(out_buf).unwrap();
        let lines: Vec<&str> = output.lines().collect();
        assert_eq!(lines.len(), 5);

        let parsed: Vec<ServeResult> = lines
            .iter()
            .map(|l| {
                let json = l.strip_prefix("RESULT ").expect("must have RESULT prefix");
                serde_json::from_str(json).expect("valid JSON")
            })
            .collect();

        // 1. Malformed JSON
        assert!(!parsed[0].ok);
        assert_eq!(parsed[0].kind, "synth");
        assert_eq!(parsed[0].id, "");
        assert!(parsed[0].error.as_deref().unwrap().contains("bad request"));

        // 2. Unknown voice
        assert!(!parsed[1].ok);
        assert_eq!(parsed[1].id, "bad-voice");

        // 3. Out-of-range speed
        assert!(!parsed[2].ok);
        assert_eq!(parsed[2].id, "bad-speed");

        // 4. Synthesis failure
        assert!(!parsed[3].ok);
        assert_eq!(parsed[3].id, "synth-fail");
        assert_eq!(parsed[3].error.as_deref(), Some("simulated ONNX failure"));

        // 5. Worker stayed alive and succeeded on subsequent request
        assert!(parsed[4].ok);
        assert_eq!(parsed[4].kind, "synth");
        assert_eq!(parsed[4].id, "good-1");
        assert_eq!(parsed[4].audio_s, Some(1.25));
        assert_eq!(parsed[4].sample_rate, Some(crate::tts::SAMPLE_RATE));
        assert_eq!(parsed[4].out.as_deref(), Some("/tmp/ok.wav"));
        assert!(parsed[4].total_ms.is_some());
    }

    #[test]
    fn test_ready_handshake_formatting() {
        let line = format_result_line(&ServeResult::ready(123.4));
        assert!(line.starts_with("RESULT "));
        let v: serde_json::Value =
            serde_json::from_str(line.strip_prefix("RESULT ").unwrap()).unwrap();
        assert_eq!(v["kind"], "ready");
        assert_eq!(v["id"], "ready");
        assert_eq!(v["ok"], true);
        assert_eq!(v["sample_rate"], 24000);
        assert!(v["load_ms"].as_f64().is_some());
        assert!(v.get("error").is_none());
    }
}
