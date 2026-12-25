# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Common Changelog](https://common-changelog.org/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-24

### Added

- Add `kokoro-cli serve` persistent warm worker subcommand speaking JSON-lines over stdin/stdout (`RESULT {"kind":"ready",...}` handshake, per-request `phonemes`, `voice`, `speed`, `out`, single-pass synthesis, error recovery without worker exit, and clean EOF shutdown) `[kokoro-rs-p52]`.
- Add weighted voice style-vector blending (`--voice 'ef_dora:0.7,bf_emma:0.3'`, equal-weight `a,b` / `a+b`, up to 8 voices with automatic weight normalization and duplicate merging) across `speak`, `serve`, and `bench` `[kokoro-rs-et0]`.

### Changed

- **Performance:** Lazily initialize the `misaki-rs` G2P engine (`OnceCell`) on the first non-phoneme request, reducing cold-start latency and memory footprint for `phonemes: true` workers.
- **Performance:** Reuse an open `voices.bin` file handle inside `KokoroEngine` with bounds checking on voice IDs, and load `voices.json` once at startup in `serve` and `bench`.
- Validate ONNX token sequence length (`<= 512` including BOS/EOS) and use panic-free output tensor lookup (`outputs.get("audio")`).

## [0.2.2] - 2026-12-24

### Fixed

- Fix `load_vocab()` dropping the word-boundary space token (`' '`, ID `16`) from Kokoro v1.0 `tokens.txt` when parsing lines with `split_whitespace()`, restoring natural inter-word spacing and clause pauses `[kokoro-rs-2cw]`.

## [0.2.1] - 2026-12-24

### Added

- Add `bench` subcommand for long-lived external TTS benchmark harnesses, emitting `RESULT {json}` lines with model load, total synthesis, and first-sentence latency metrics.
- Add GitHub Actions CI workflow covering `cargo fmt`, `cargo clippy` (Linux and macOS `mac-acceleration`), `cargo test`, and `cargo audit`.

### Changed

- Update `ort` to `2.0.0-rc.15` (explicit `ort::init().build()` environment handle and `ort::ep::CoreML` execution provider API).
- Remove unused direct `ndarray` dependency and `ort/ndarray` feature, eliminating duplicate `ndarray` builds and trimming locked dependencies.
- Move `inspect_onnx` and `inspect_tokens` debug helpers from `src/bin/` to `examples/` so `cargo install kokoro-cli` installs only the `kokoro-cli` binary.
- Pin `rust-version = "1.92"` and add crates.io discovery metadata (`keywords`, `categories`) in `Cargo.toml`.

### Fixed

- Fix UTF-8 slicing panic in plain `/ipa/` inline phonetic override parsing when the preceding word contains multi-byte characters.
- Harden `kokoro-cli setup` checksum verification to fail closed on missing/failing hash tools, support both `shasum` and `sha256sum` for Linux parity, download archives inside the model directory, and handle non-UTF-8 paths without panicking.
- Clamp float PCM samples to `[-1.0, 1.0]` before 16-bit WAV encoding in `speak` by sharing `write_wav` with `bench`.
- Replace hardcoded local path in `examples/inspect_onnx.rs` with CLI argument and XDG model directory resolution.
- Fix broken `Building from Source` Table of Contents anchor in `README.md`.

### Security

- **Dependencies:** Refresh `Cargo.lock` and raise direct floors (`serde_json >= 1.0.157`, `anyhow >= 1.0.105`) to resolve 12 RustSec vulnerabilities (`serde_json`, `openssl`, `webpki-root-certs`), 2 soundness advisories (`anyhow`, `rustix`), and 2 yanked crates (`der`, `pin-project-lite`).

## [0.2.0] - 2026-07-19

### Added

- Add `--play` flag to `speak` for direct audio playback via `rodio` `[kokoro-rs-hz5]`.
- Add `--dry-run` / `--phonemes-only` flags to preview G2P IPA output without loading the ONNX session `[kokoro-rs-daa]`.
- Add inline phonetic override parsing supporting `[word](/ipa/)` and `word /ipa/` (with percent-encoded Unicode) `[kokoro-rs-ygs]`.
- Add raw phoneme input (`--phonemes`) and direct token synthesis support.
- Add comprehensive CLI user guide in `docs/user_guide.md`.

### Fixed

- Warn on `stderr` when unmapped phoneme characters are skipped instead of dropping them silently `[kokoro-rs-2js]`.
- Resolve clippy warnings and error-handling nits across G2P and CLI modules `[kokoro-rs-7d2]`.

## [0.1.3] - 2026-04-12

### Added

- Support selecting voices by exact or unique partial name (e.g., `af_bella` or `bella`) in `speak`.

## [0.1.2] - 2026-04-12

### Added

- Suppress verbose macOS CoreML telemetry on `stderr` by default, with `--verbose` opt-in.

## [0.1.1] - 2026-04-11

_Initial crates.io release._

### Added

- Native Rust CLI (`kokoro-cli`) with `setup`, `speak`, `voices`, and `languages` subcommands `[kokoro-rs-9fq]`, `[kokoro-rs-s66]`.
- Native ONNX Runtime (`ort`) inference and `misaki-rs` G2P pipeline with optional `mac-acceleration` CoreML feature.

[Unreleased]: https://github.com/ghchinoy/kokoro-rs/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/ghchinoy/kokoro-rs/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/ghchinoy/kokoro-rs/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ghchinoy/kokoro-rs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ghchinoy/kokoro-rs/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/ghchinoy/kokoro-rs/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/ghchinoy/kokoro-rs/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/ghchinoy/kokoro-rs/releases/tag/v0.1.1
