use anyhow::Result;
use std::cell::OnceCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use misaki_rs::{Language, G2P};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;

/// The default sample rate (24000Hz) of the Kokoro model audio output.
pub const SAMPLE_RATE: u32 = 24000;
/// The number of channels (1 = mono) of the Kokoro model audio output.
pub const CHANNELS: u16 = 1;
/// Maximum number of voice components allowed in a single blended voice spec.
pub const MAX_BLEND_COMPONENTS: usize = 8;
/// Maximum ONNX token sequence length (510 phoneme tokens + BOS + EOS).
pub const MAX_SEQUENCE_TOKENS: usize = 512;

const STYLE_DIM: usize = 256;
const STYLES_PER_VOICE: usize = 510;
const BYTES_PER_STYLE: u64 = (STYLE_DIM * 4) as u64;
const BYTES_PER_VOICE: u64 = (STYLES_PER_VOICE as u64) * BYTES_PER_STYLE;

/// A validated, normalized linear blend of one or more Kokoro voice IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceBlend {
    components: Vec<(u32, f32)>,
}

impl VoiceBlend {
    /// Creates a single-voice blend with exact weight `1.0`.
    pub fn single(voice_id: u32) -> Self {
        Self {
            components: vec![(voice_id, 1.0)],
        }
    }

    /// Validates, deduplicates, and normalizes `(voice_id, weight)` pairs so
    /// their weights sum to `1.0`.
    pub fn new(raw_components: Vec<(u32, f32)>) -> Result<Self> {
        if raw_components.is_empty() {
            anyhow::bail!("Voice blend must contain at least one voice");
        }
        if raw_components.len() > MAX_BLEND_COMPONENTS {
            anyhow::bail!(
                "Voice blend supports at most {} components (got {})",
                MAX_BLEND_COMPONENTS,
                raw_components.len()
            );
        }

        let mut merged: Vec<(u32, f32)> = Vec::with_capacity(raw_components.len());
        let mut total_weight: f64 = 0.0;
        for (id, weight) in raw_components {
            if !weight.is_finite() || weight <= 0.0 {
                anyhow::bail!(
                    "Invalid voice weight {} for voice ID {}: weight must be finite and > 0",
                    weight,
                    id
                );
            }
            total_weight += weight as f64;
            if let Some(existing) = merged
                .iter_mut()
                .find(|(existing_id, _)| *existing_id == id)
            {
                existing.1 += weight;
            } else {
                merged.push((id, weight));
            }
        }

        if !total_weight.is_finite() || total_weight <= 0.0 {
            anyhow::bail!("Voice blend total weight must be finite and > 0");
        }

        if merged.len() == 1 {
            merged[0].1 = 1.0;
        } else {
            for (_, w) in &mut merged {
                *w = (*w as f64 / total_weight) as f32;
            }
        }

        Ok(Self { components: merged })
    }

    /// Returns the normalized `(voice_id, weight)` pairs.
    pub fn components(&self) -> &[(u32, f32)] {
        &self.components
    }
}

impl fmt::Display for VoiceBlend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.components.len() == 1 {
            write!(f, "{}", self.components[0].0)
        } else {
            for (idx, (id, weight)) in self.components.iter().enumerate() {
                if idx > 0 {
                    write!(f, ",")?;
                }
                write!(f, "{}:{:.3}", id, weight)?;
            }
            Ok(())
        }
    }
}

/// Reads and linearly blends 256-dim little-endian f32 style vectors from a `voices.bin` stream.
fn read_blended_style<R: Read + Seek>(
    reader: &mut R,
    voice_count: u64,
    blend: &VoiceBlend,
    token_len: usize,
) -> Result<Vec<f32>> {
    let style_index = std::cmp::min(token_len, STYLES_PER_VOICE - 1);
    let mut style_bytes = [0u8; STYLE_DIM * 4];

    if let &[(voice_id, _)] = blend.components() {
        if (voice_id as u64) >= voice_count {
            anyhow::bail!(
                "Voice ID {} out of range (voices.bin contains {} voices)",
                voice_id,
                voice_count
            );
        }
        let offset = (voice_id as u64) * BYTES_PER_VOICE + (style_index as u64) * BYTES_PER_STYLE;
        reader.seek(SeekFrom::Start(offset))?;
        reader.read_exact(&mut style_bytes)?;
        let style_vector: Vec<f32> = style_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect();
        return Ok(style_vector);
    }

    let mut blended = [0.0f32; STYLE_DIM];
    for &(voice_id, weight) in blend.components() {
        if (voice_id as u64) >= voice_count {
            anyhow::bail!(
                "Voice ID {} out of range (voices.bin contains {} voices)",
                voice_id,
                voice_count
            );
        }
        let offset = (voice_id as u64) * BYTES_PER_VOICE + (style_index as u64) * BYTES_PER_STYLE;
        reader.seek(SeekFrom::Start(offset))?;
        reader.read_exact(&mut style_bytes)?;
        for (dst, &chunk) in blended
            .iter_mut()
            .zip(style_bytes.as_chunks::<4>().0.iter())
        {
            *dst += weight * f32::from_le_bytes(chunk);
        }
    }
    Ok(blended.to_vec())
}

/// Represents the initialized TTS Engine containing the ONNX session
/// and a lazily initialized Misaki G2P parser.
pub struct KokoroEngine {
    _onnx_env: ort::environment::Environment,
    onnx_session: Session,
    g2p: OnceCell<G2P>,
    vocab: HashMap<char, i64>,
    voices_bin_file: File,
    voice_count: u64,
    quiet: bool,
}

impl KokoroEngine {
    /// Initializes the TTS Engine by loading the Kokoro ONNX model and vocabulary.
    /// Misaki G2P is initialized lazily on the first non-phoneme request.
    pub fn new(model_dir: &Path, verbose: bool) -> Result<Self> {
        Self::new_with_options(model_dir, verbose, false)
    }

    /// Initializes the TTS Engine in quiet mode (suppresses stdout status logs,
    /// keeping stdout clean for structured protocols such as `kokoro-cli serve`).
    pub fn new_quiet(model_dir: &Path, verbose: bool) -> Result<Self> {
        Self::new_with_options(model_dir, verbose, true)
    }

    fn new_with_options(model_dir: &Path, verbose: bool, quiet: bool) -> Result<Self> {
        let model_path = model_dir.join("model.onnx");
        let voices_bin_path = model_dir.join("voices.bin");
        let tokens_path = model_dir.join("tokens.txt");

        // WIRING STEP 1: Load the Vocabulary mapping
        if !quiet {
            println!("  -> [Vocab] Loading tokens.txt...");
        }
        let vocab = Self::load_vocab(&tokens_path)?;

        // WIRING STEP 2: Open voices.bin once for zero-copy style-vector seeks
        let voices_bin_file = File::open(&voices_bin_path).map_err(|e| {
            anyhow::anyhow!("Failed to open voices.bin at {:?}: {}", voices_bin_path, e)
        })?;
        let voice_count = voices_bin_file.metadata()?.len() / BYTES_PER_VOICE;
        if voice_count == 0 {
            anyhow::bail!(
                "voices.bin at {:?} contains no complete voice embeddings",
                voices_bin_path
            );
        }

        // WIRING STEP 3: Initialize the ORT ONNX Session
        if !quiet {
            println!("  -> [Ort] Loading ONNX model from {:?}...", model_path);
        }

        let onnx_env = ort::init()
            .with_name("kokoro")
            .build()
            .map_err(|e| anyhow::anyhow!("Ort environment error: {:?}", e))?;

        let mut builder = Session::builder(&onnx_env)
            .map_err(|e| anyhow::anyhow!("Ort builder error: {:?}", e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Ort optimization error: {:?}", e))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Ort thread error: {:?}", e))?;

        #[cfg(feature = "mac-acceleration")]
        {
            if !quiet {
                println!("  -> [Ort] Registering CoreML Execution Provider...");
            }
            builder = builder
                .with_execution_providers([ort::ep::CoreML::default().build()])
                .map_err(|e| anyhow::anyhow!("Failed to register CoreML: {:?}", e))?;
        }

        let onnx_session = {
            // Silence stderr from C libraries (like CoreML CoreAnalytics leaks) unless verbose
            let _silencer = if !verbose { shh::stderr().ok() } else { None };
            builder
                .commit_from_file(&model_path)
                .map_err(|e| anyhow::anyhow!("Failed to load model.onnx: {:?}", e))?
        };

        Ok(Self {
            _onnx_env: onnx_env,
            onnx_session,
            g2p: OnceCell::new(),
            vocab,
            voices_bin_file,
            voice_count,
            quiet,
        })
    }

    /// Translates input text into phonemes, taking inline overrides into account,
    /// lazily initializing the Misaki G2P engine on first use.
    pub fn text_to_phonemes(&self, text: &str) -> Result<String> {
        let g2p = self.g2p.get_or_init(|| {
            if !self.quiet {
                println!("  -> [Misaki-rs] Initializing G2P engine...");
            }
            G2P::new(Language::EnglishUS)
        });
        process_g2p_with_overrides(g2p, text)
    }

    /// Generates raw float32 audio samples from input text using a single or blended voice.
    pub fn generate_audio(
        &mut self,
        text: &str,
        voice: &VoiceBlend,
        speed: f32,
        verbose: bool,
    ) -> Result<Vec<f32>> {
        let full_phonemes = self.text_to_phonemes(text)?;
        if !self.quiet {
            println!("  -> [Misaki-rs] Phonemes: {}", full_phonemes);
        }

        self.generate_audio_from_phonemes(&full_phonemes, voice, speed, verbose)
    }

    /// Generates raw float32 audio samples directly from raw phonemes using a single or blended voice.
    pub fn generate_audio_from_phonemes(
        &mut self,
        phonemes: &str,
        voice: &VoiceBlend,
        speed: f32,
        verbose: bool,
    ) -> Result<Vec<f32>> {
        // STEP 2: Map phonemes to integer tokens using our vocabulary
        // Kokoro sequences must begin and end with 0 (which acts as BOS/EOS/PAD)
        let mut token_ids: Vec<i64> = Vec::with_capacity(phonemes.chars().count() + 2);
        token_ids.push(0); // BOS

        let mut unmapped = Vec::new();
        for c in phonemes.chars() {
            if let Some(&id) = self.vocab.get(&c) {
                token_ids.push(id);
            } else if !unmapped.contains(&c) {
                unmapped.push(c);
                eprintln!(
                    "\x1b[33mWarning: Phoneme character '{}' ({}) is not present in the model's vocabulary (tokens.txt) and was skipped.\x1b[0m",
                    c,
                    c.escape_unicode()
                );
            }
        }
        token_ids.push(0); // EOS

        self.generate_audio_from_tokens(token_ids, voice, speed, verbose)
    }

    /// Generates raw float32 audio samples from token IDs using a single or blended voice.
    pub fn generate_audio_from_tokens(
        &mut self,
        token_ids: Vec<i64>,
        voice: &VoiceBlend,
        speed: f32,
        verbose: bool,
    ) -> Result<Vec<f32>> {
        let token_len = token_ids.len();
        if token_len > MAX_SEQUENCE_TOKENS {
            anyhow::bail!(
                "Phoneme sequence too long ({} tokens including BOS/EOS; max {})",
                token_len,
                MAX_SEQUENCE_TOKENS
            );
        }

        // STEP 3: Extract (and optionally blend) the 256-dim Voice Embedding tensor from voices.bin
        if !self.quiet {
            println!("  -> [Ort] Extracting voice tensor for {}...", voice);
        }
        let style_vector = read_blended_style(
            &mut self.voices_bin_file,
            self.voice_count,
            voice,
            token_len,
        )?;

        // STEP 4: Prepare Input Tensors for ONNX
        // tokens: [1, sequence_length], Int64
        let tokens_tensor = ort::value::Tensor::from_array(([1, token_len], token_ids))
            .map_err(|e| anyhow::anyhow!("Failed to create tokens tensor: {}", e))?;

        // style: [1, 256], Float32
        let style_tensor = ort::value::Tensor::from_array(([1, STYLE_DIM], style_vector))
            .map_err(|e| anyhow::anyhow!("Failed to create style tensor: {}", e))?;

        // speed: [1], Float32
        let speed_tensor = ort::value::Tensor::from_array(([1], vec![speed]))
            .map_err(|e| anyhow::anyhow!("Failed to create speed tensor: {}", e))?;

        // STEP 5: Execute the ONNX Graph
        if !self.quiet {
            println!("  -> [Ort] Executing ONNX Graph...");
        }

        let outputs = {
            let _silencer = if !verbose { shh::stderr().ok() } else { None };
            self.onnx_session.run(ort::inputs![
                "tokens" => tokens_tensor,
                "style" => style_tensor,
                "speed" => speed_tensor,
            ])?
        };

        // STEP 6: Extract the audio float array
        let audio_output = outputs
            .get("audio")
            .ok_or_else(|| anyhow::anyhow!("ONNX model output missing 'audio' tensor"))?;
        let audio_tensor = audio_output.try_extract_tensor::<f32>()?;
        let audio_samples = audio_tensor.1.to_vec();

        if !self.quiet {
            println!(
                "  -> [Ort] Audio generated successfully! ({} samples)",
                audio_samples.len()
            );
        }
        Ok(audio_samples)
    }

    /// Parses Kokoro `tokens.txt` lines (`<char> <id>`, including `  16` for space).
    fn parse_vocab<R: std::io::BufRead>(reader: R) -> Result<HashMap<char, i64>> {
        let mut vocab = HashMap::new();
        for line in reader.lines() {
            let line = line?;
            let line = line.trim_end();
            if let Some((tok, id_str)) = line.rsplit_once(' ') {
                let mut chars = tok.chars();
                if let (Some(c), None, Ok(id)) =
                    (chars.next(), chars.next(), id_str.trim().parse::<i64>())
                {
                    vocab.insert(c, id);
                }
            }
        }
        Ok(vocab)
    }

    /// Loads the tokens.txt mapping (e.g., `a 43`, `  16`) into a HashMap
    fn load_vocab(path: &Path) -> Result<HashMap<char, i64>> {
        let file = File::open(path)?;
        Self::parse_vocab(BufReader::new(file))
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Segment {
    Normal(String),
    Phonemes(String),
}

fn percent_decode(s: &str) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    let mut chars = s.as_bytes().iter();
    while let Some(&b) = chars.next() {
        if b == b'%' {
            if let (Some(&h), Some(&l)) = (chars.next(), chars.next()) {
                if let Some(decoded) = hex_to_byte(h, l) {
                    bytes.push(decoded);
                    continue;
                }
                bytes.push(b'%');
                bytes.push(h);
                bytes.push(l);
            } else {
                bytes.push(b'%');
            }
        } else {
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn hex_to_byte(h: u8, l: u8) -> Option<u8> {
    let h_val = (h as char).to_digit(16)?;
    let l_val = (l as char).to_digit(16)?;
    Some((h_val << 4 | l_val) as u8)
}

fn find_markdown_link(chars: &[char], start: usize) -> Option<(usize, usize, usize)> {
    let mut bracket_depth = 0;
    let mut word_end = None;
    for (idx, &c) in chars.iter().enumerate().skip(start) {
        if c == '[' {
            bracket_depth += 1;
        } else if c == ']' {
            bracket_depth -= 1;
            if bracket_depth == 0 {
                word_end = Some(idx);
                break;
            }
        }
    }

    let word_end = word_end?;
    if word_end + 2 < chars.len() && chars[word_end + 1] == '(' {
        let ipa_start = word_end + 2;
        for (idx, &c) in chars.iter().enumerate().skip(ipa_start) {
            if c == ')' {
                return Some((word_end, ipa_start, idx));
            }
        }
    }
    None
}

fn find_closing_slash(chars: &[char], start: usize) -> Option<usize> {
    chars
        .iter()
        .skip(start + 1)
        .position(|&c| c == '/')
        .map(|pos| start + 1 + pos)
}

fn find_last_word_start(s: &str) -> Option<usize> {
    let mut word_start = None;
    for (idx, c) in s.char_indices().rev() {
        if c.is_alphanumeric() || c == '_' || c == '-' {
            word_start = Some(idx);
        } else {
            break;
        }
    }
    word_start
}

fn parse_inline_overrides(text: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut current_normal = String::new();
    let mut i = 0;
    let chars: Vec<char> = text.chars().collect();

    while i < chars.len() {
        if chars[i] == '[' {
            if let Some((_word_end, ipa_start, ipa_end)) = find_markdown_link(&chars, i) {
                if !current_normal.is_empty() {
                    segments.push(Segment::Normal(current_normal));
                    current_normal = String::new();
                }
                let mut ipa: String = chars[ipa_start..ipa_end].iter().collect();
                if ipa.starts_with('/') {
                    ipa.remove(0);
                }
                if ipa.ends_with('/') {
                    ipa.pop();
                }
                let decoded_ipa = percent_decode(&ipa);
                segments.push(Segment::Phonemes(decoded_ipa));
                i = ipa_end + 1; // move past ')'
                continue;
            }
        }

        if chars[i] == '/' {
            if let Some(closing_idx) = find_closing_slash(&chars, i) {
                let preceding_trimmed = current_normal.trim_end();
                if !preceding_trimmed.is_empty()
                    && preceding_trimmed.chars().last().unwrap().is_alphanumeric()
                {
                    if let Some(word_start) = find_last_word_start(preceding_trimmed) {
                        let normal_prefix = &preceding_trimmed[..word_start];
                        if !normal_prefix.is_empty() {
                            segments.push(Segment::Normal(normal_prefix.to_string()));
                        }
                        current_normal = String::new();

                        let ipa: String = chars[i + 1..closing_idx].iter().collect();
                        let decoded_ipa = percent_decode(&ipa);
                        segments.push(Segment::Phonemes(decoded_ipa));
                        i = closing_idx + 1;
                        continue;
                    }
                }
            }
        }

        current_normal.push(chars[i]);
        i += 1;
    }

    if !current_normal.is_empty() {
        segments.push(Segment::Normal(current_normal));
    }

    segments
}

/// Shared helper to convert text to phonemes with inline overrides using a provided G2P instance.
fn process_g2p_with_overrides(g2p: &G2P, text: &str) -> Result<String> {
    let segments = parse_inline_overrides(text);

    let mut full_phonemes = String::new();
    for segment in segments {
        match segment {
            Segment::Normal(chunk) => {
                if chunk.trim().is_empty() {
                    full_phonemes.push_str(&chunk);
                } else {
                    let (p, _) = g2p
                        .g2p(&chunk)
                        .map_err(|e| anyhow::anyhow!("G2P error: {:?}", e))?;
                    let mut p_cleaned = p;

                    if chunk.starts_with(char::is_whitespace)
                        && !p_cleaned.starts_with(char::is_whitespace)
                        && !full_phonemes.ends_with(char::is_whitespace)
                        && !full_phonemes.is_empty()
                    {
                        full_phonemes.push(' ');
                    }

                    if full_phonemes.ends_with(char::is_whitespace) {
                        p_cleaned = p_cleaned.trim_start().to_string();
                    }

                    full_phonemes.push_str(&p_cleaned);
                }
            }
            Segment::Phonemes(ipa) => {
                if !full_phonemes.is_empty() && !full_phonemes.ends_with(char::is_whitespace) {
                    full_phonemes.push(' ');
                }
                full_phonemes.push_str(&ipa);
            }
        }
    }
    Ok(full_phonemes)
}

/// Helper to convert text to phonemes using the default US English G2P with inline overrides.
/// NOTE: Language::EnglishUS is also used in KokoroEngine::new. If multi-language speech
/// is implemented later, these call sites must stay in sync (e.g. by passing Language to this helper).
pub fn g2p_text_to_phonemes(text: &str) -> Result<String> {
    let g2p = G2P::new(Language::EnglishUS);
    process_g2p_with_overrides(&g2p, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_voice_blend_normalization_and_dedup() {
        let blend = VoiceBlend::new(vec![(28, 7.0), (21, 3.0)]).unwrap();
        assert_eq!(blend.components().len(), 2);
        assert_eq!(blend.components()[0].0, 28);
        assert!((blend.components()[0].1 - 0.7).abs() < 1e-6);
        assert_eq!(blend.components()[1].0, 21);
        assert!((blend.components()[1].1 - 0.3).abs() < 1e-6);

        // Duplicate voice IDs merge by summing weights
        let dedup = VoiceBlend::new(vec![(28, 0.5), (28, 0.5)]).unwrap();
        assert_eq!(dedup.components(), &[(28, 1.0)]);
    }

    #[test]
    fn test_voice_blend_validation_errors() {
        assert!(VoiceBlend::new(vec![]).is_err());
        assert!(VoiceBlend::new(vec![(0, 0.0)]).is_err());
        assert!(VoiceBlend::new(vec![(0, -0.5)]).is_err());
        assert!(VoiceBlend::new(vec![(0, f32::NAN)]).is_err());
        assert!(VoiceBlend::new(vec![(0, f32::INFINITY)]).is_err());
        let too_many: Vec<(u32, f32)> = (0..=MAX_BLEND_COMPONENTS as u32)
            .map(|i| (i, 1.0))
            .collect();
        assert!(VoiceBlend::new(too_many).is_err());
    }

    #[test]
    fn test_read_blended_style_identity_and_interpolation() {
        use std::io::Cursor;

        // Build synthetic 2-voice voices.bin in memory (only populate style index 12)
        let num_voices = 2u64;
        let mut buf = vec![0u8; (num_voices * BYTES_PER_VOICE) as usize];
        let token_len = 12usize;
        let v0_offset = (token_len as u64 * BYTES_PER_STYLE) as usize;
        let v1_offset = (BYTES_PER_VOICE + token_len as u64 * BYTES_PER_STYLE) as usize;

        let mut expected_v0 = Vec::with_capacity(STYLE_DIM);
        for i in 0..STYLE_DIM {
            let a = (i as f32) * 0.5 + 1.0;
            let b = -((i as f32) * 0.25) + 10.0;
            expected_v0.push(a);
            buf[v0_offset + i * 4..v0_offset + (i + 1) * 4].copy_from_slice(&a.to_le_bytes());
            buf[v1_offset + i * 4..v1_offset + (i + 1) * 4].copy_from_slice(&b.to_le_bytes());
        }

        let mut cursor = Cursor::new(buf);

        // Single-voice blend must be bit-for-bit identical to unblended vector
        let single =
            read_blended_style(&mut cursor, num_voices, &VoiceBlend::single(0), token_len).unwrap();
        assert_eq!(single, expected_v0);

        // 2-voice 0.7 / 0.3 linear interpolation
        let blend = VoiceBlend::new(vec![(0, 0.7), (1, 0.3)]).unwrap();
        let mixed = read_blended_style(&mut cursor, num_voices, &blend, token_len).unwrap();
        assert_eq!(mixed.len(), STYLE_DIM);
        for (i, &val) in mixed.iter().enumerate() {
            let a = (i as f32) * 0.5 + 1.0;
            let b = -((i as f32) * 0.25) + 10.0;
            let want = 0.7 * a + 0.3 * b;
            assert!(
                (val - want).abs() < 1e-5,
                "dim {} mismatch: got {}, want {}",
                i,
                val,
                want
            );
        }

        // Out-of-bounds voice ID returns error
        let oob = read_blended_style(&mut cursor, num_voices, &VoiceBlend::single(2), token_len);
        assert!(oob.is_err());
    }

    #[test]
    fn test_load_vocab_parses_space_standard_and_ipa_tokens() {
        let sample = ", 3\n. 4\n  16\n\u{0303} 17\na 43\nˈ 156\n\n";
        let path =
            std::env::temp_dir().join(format!("kokoro_test_tokens_{}.txt", std::process::id()));
        std::fs::write(&path, sample).unwrap();

        let vocab = KokoroEngine::load_vocab(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(vocab.get(&' '), Some(&16));
        assert_eq!(vocab.get(&'a'), Some(&43));
        assert_eq!(vocab.get(&'ˈ'), Some(&156));
        assert_eq!(vocab.get(&'\u{0303}'), Some(&17));
        assert_eq!(vocab.get(&','), Some(&3));
        assert_eq!(vocab.get(&'.'), Some(&4));
        assert_eq!(vocab.len(), 6);
    }

    #[test]
    fn test_parse_inline_overrides_markdown() {
        let text = "The [Kokoro](/kˈOkəɹO/) model...";
        let segments = parse_inline_overrides(text);
        assert_eq!(
            segments,
            vec![
                Segment::Normal("The ".to_string()),
                Segment::Phonemes("kˈOkəɹO".to_string()),
                Segment::Normal(" model...".to_string()),
            ]
        );
    }

    #[test]
    fn test_parse_inline_overrides_plain() {
        let text = "The Kokoro /k%CB%88Ok%C9%99%C9%B9O/ model...";
        let segments = parse_inline_overrides(text);
        assert_eq!(
            segments,
            vec![
                Segment::Normal("The ".to_string()),
                Segment::Phonemes("kˈOkəɹO".to_string()),
                Segment::Normal(" model...".to_string()),
            ]
        );
    }

    #[test]
    fn test_parse_inline_overrides_plain_unicode() {
        let text = "The café /kæfˈeɪ/ is open.";
        let segments = parse_inline_overrides(text);
        assert_eq!(
            segments,
            vec![
                Segment::Normal("The ".to_string()),
                Segment::Phonemes("kæfˈeɪ".to_string()),
                Segment::Normal(" is open.".to_string()),
            ]
        );
    }

    #[test]
    fn test_percent_decode() {
        assert_eq!(percent_decode("hello%20world"), "hello world");
        assert_eq!(percent_decode("%CB%88"), "ˈ");
        assert_eq!(percent_decode("%C9%99"), "ə");
        assert_eq!(percent_decode("%C9%B9"), "ɹ");
    }

    #[test]
    fn test_g2p_text_to_phonemes() {
        let text = "The [Kokoro](/kˈOkəɹO/) model is fast.";
        let phonemes = g2p_text_to_phonemes(text).unwrap();
        assert!(phonemes.contains("kˈOkəɹO"));
        assert!(phonemes.contains("ðə"));
        assert!(phonemes.contains("fˈæst"));
    }

    #[test]
    fn test_cli_dry_run_interactions() {
        use crate::cli::{handle_speak, SpeakArgs};

        let args = SpeakArgs {
            text: "The [Kokoro](/kˈOkəɹO/) model is fast.".to_string(),
            model_dir: None,
            voice: "0".to_string(),
            speed: 1.0,
            out: "output.wav".to_string(),
            phonemes: false,
            verbose: false,
            play: false,
            dry_run: true,
        };
        let result = handle_speak(&args);
        assert!(result.is_ok());

        let args_raw = SpeakArgs {
            text: "kˈOkəɹO".to_string(),
            model_dir: None,
            voice: "0".to_string(),
            speed: 1.0,
            out: "output.wav".to_string(),
            phonemes: true,
            verbose: false,
            play: false,
            dry_run: true,
        };
        let result_raw = handle_speak(&args_raw);
        assert!(result_raw.is_ok());
    }
}
