//! Ed25519-signed attestations for a completed engine call, and an optional
//! append-only audit-log line carrying the same record.
//!
//! A record binds what was asked, what model answered, and what came back:
//! SHA-256 of the model GGUF, SHA-256 of the prompt text, the generated token
//! ids, SHA-256 of the decoded text, and a Unix timestamp. The signature covers
//! a canonical JSON byte string with a fixed field order, so any verifier can
//! reproduce it without a JSON canonicalization library. `key_id` is the
//! SHA-256 of the Ed25519 public key, letting a verifier select the right key
//! before checking the signature.
//!
//! This is a **caller-controlled** facility: the engine never creates key
//! files, chooses where attestations live, or retains them. The caller names
//! the signing key, the output file and the audit log; the engine writes
//! exactly there. That is the same Non-goals boundary as snapshots.
//!
//! Keys are PKCS#8 v2 DER (ring's native Ed25519 format), produced for example
//! by `openssl genpkey -algorithm ed25519 | openssl pkcs8 -topk8 -nocrypt
//! -outform DER`. PEM files are not parsed here, deliberately: the engine does
//! not grow a PEM/base64 decoder for this.
//!
//! Gated behind the `attestation` Cargo feature so the core dependency set
//! stays unchanged for callers that don't ask for signatures.

use crate::error::ReflexError;
use crate::sha256;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

/// A loaded Ed25519 signing key.
pub struct SigningKey {
    pair: Ed25519KeyPair,
    key_id: String,
}

impl std::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SigningKey")
            .field("key_id", &self.key_id)
            .finish_non_exhaustive()
    }
}

impl SigningKey {
    /// Parses a PKCS#8 v2 Ed25519 private key (DER, not PEM).
    pub fn from_pkcs8_der(der: &[u8]) -> Result<SigningKey, ReflexError> {
        let pair = Ed25519KeyPair::from_pkcs8(der)
            .map_err(|e| crate::reflex_err!(InvalidInput, "invalid Ed25519 PKCS#8 key: {e}"))?;
        let key_id = sha256::to_hex(pair.public_key().as_ref());
        Ok(SigningKey { pair, key_id })
    }

    /// Loads a PKCS#8 v2 DER key file.
    pub fn from_file(path: &str) -> Result<SigningKey, ReflexError> {
        let der = std::fs::read(path)
            .map_err(|e| crate::reflex_err!(Io, "read signing key {path}: {e}"))?;
        Self::from_pkcs8_der(&der)
    }

    /// Generates a new keypair and its PKCS#8 v2 DER encoding, for tests and for
    /// a caller that wants the engine to mint a key (never written anywhere).
    pub fn generate() -> Result<(SigningKey, Vec<u8>), ReflexError> {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng)
            .map_err(|e| crate::reflex_err!(Other, "generate Ed25519 key: {e}"))?;
        let key = Self::from_pkcs8_der(pkcs8.as_ref())?;
        Ok((key, pkcs8.as_ref().to_vec()))
    }

    pub fn key_id(&self) -> &str {
        &self.key_id
    }

    pub fn public_key(&self) -> &[u8] {
        self.pair.public_key().as_ref()
    }

    pub fn sign(&self, message: &[u8]) -> Vec<u8> {
        self.pair.sign(message).as_ref().to_vec()
    }
}

/// What a record describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttestationKind {
    Generate,
    System1,
    Embed,
}

impl AttestationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            AttestationKind::Generate => "generate",
            AttestationKind::System1 => "system1",
            AttestationKind::Embed => "embed",
        }
    }
}

/// The inputs a caller supplies; the builder hashes `prompt`/`text` itself so
/// callers can't accidentally sign a stale digest.
pub struct AttestationInput<'a> {
    pub kind: AttestationKind,
    pub model_sha256: [u8; 32],
    pub prompt: &'a str,
    pub token_ids: &'a [u32],
    pub text: &'a str,
    pub request_id: Option<&'a str>,
}

/// Builds the canonical, signed one-line JSON record.
pub fn sign(input: &AttestationInput<'_>, key: &SigningKey) -> String {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    sign_at(input, key, created)
}

/// Like [`sign`], with an explicit timestamp (tests/reproducible fixtures).
pub fn sign_at(input: &AttestationInput<'_>, key: &SigningKey, created_unix: u64) -> String {
    let prompt_sha = sha256::hex(input.prompt.as_bytes());
    let text_sha = sha256::hex(input.text.as_bytes());
    let model_sha = sha256::to_hex(&input.model_sha256);
    let mut canonical = String::with_capacity(256);
    canonical.push_str("{\"version\":1");
    canonical.push_str(",\"kind\":");
    push_json_str(&mut canonical, input.kind.as_str());
    canonical.push_str(",\"model_sha256\":");
    push_json_str(&mut canonical, &model_sha);
    canonical.push_str(",\"prompt_sha256\":");
    push_json_str(&mut canonical, &prompt_sha);
    canonical.push_str(",\"token_ids\":[");
    for (i, id) in input.token_ids.iter().enumerate() {
        if i > 0 {
            canonical.push(',');
        }
        canonical.push_str(&id.to_string());
    }
    canonical.push(']');
    canonical.push_str(",\"text_sha256\":");
    push_json_str(&mut canonical, &text_sha);
    canonical.push_str(",\"created_unix\":");
    canonical.push_str(&created_unix.to_string());
    if let Some(id) = input.request_id {
        canonical.push_str(",\"request_id\":");
        push_json_str(&mut canonical, id);
    }
    canonical.push_str(",\"key_id\":");
    push_json_str(&mut canonical, key.key_id());
    // The signature covers every byte above, including the closing brace that
    // ends the unsigned object. `verify` reconstructs the same prefix.
    canonical.push('}');
    let signature = sha256::to_hex(&key.sign(canonical.as_bytes()));
    canonical.pop(); // drop the unsigned object's closing brace
    canonical.push_str(",\"signature\":");
    push_json_str(&mut canonical, &signature);
    canonical.push('}');
    canonical
}

/// Verifies a record produced by [`sign`]/[`sign_at`] against an Ed25519
/// public key (32 raw bytes).
pub fn verify(record: &str, public_key: &[u8]) -> Result<(), ReflexError> {
    const MARKER: &str = ",\"signature\":\"";
    let pos = record
        .rfind(MARKER)
        .ok_or_else(|| crate::reflex_err!(InvalidInput, "attestation has no signature field"))?;
    let rest = &record[pos + MARKER.len()..];
    let end = rest
        .find('"')
        .ok_or_else(|| crate::reflex_err!(InvalidInput, "attestation signature is unterminated"))?;
    let signature = hex_decode(&rest[..end])?;
    let mut canonical = String::with_capacity(record.len());
    canonical.push_str(&record[..pos]);
    canonical.push('}');
    UnparsedPublicKey::new(&ED25519, public_key)
        .verify(canonical.as_bytes(), &signature)
        .map_err(|_| crate::reflex_err!(InvalidInput, "attestation signature does not verify"))
}

/// Writes a record to `attestation_out` (replacing it) and appends the same
/// line to `audit_log` when each is set. Both paths are caller-owned; the
/// engine keeps no copy.
pub fn write_outputs(
    record: &str,
    attestation_out: Option<&str>,
    audit_log: Option<&str>,
) -> Result<(), ReflexError> {
    if let Some(path) = attestation_out {
        let mut f = std::fs::File::create(path)
            .map_err(|e| crate::reflex_err!(Io, "create attestation {path}: {e}"))?;
        f.write_all(record.as_bytes())
            .and_then(|_| f.write_all(b"\n"))
            .map_err(|e| crate::reflex_err!(Io, "write attestation {path}: {e}"))?;
    }
    if let Some(path) = audit_log {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| crate::reflex_err!(Io, "open audit log {path}: {e}"))?;
        f.write_all(record.as_bytes())
            .and_then(|_| f.write_all(b"\n"))
            .map_err(|e| crate::reflex_err!(Io, "append audit log {path}: {e}"))?;
    }
    Ok(())
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn hex_decode(s: &str) -> Result<Vec<u8>, ReflexError> {
    if !s.len().is_multiple_of(2) {
        return Err(crate::reflex_err!(InvalidInput, "odd-length hex signature"));
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| crate::reflex_err!(InvalidInput, "bad hex in signature"))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| crate::reflex_err!(InvalidInput, "bad hex in signature"))?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(token_ids: &'a [u32], text: &'a str) -> AttestationInput<'a> {
        AttestationInput {
            kind: AttestationKind::Generate,
            model_sha256: [9; 32],
            prompt: "hello",
            token_ids,
            text,
            request_id: Some("req-1"),
        }
    }

    #[test]
    fn signs_and_verifies() {
        let (key, _der) = SigningKey::generate().unwrap();
        let record = sign_at(&input(&[1, 2, 3], "abc"), &key, 123);
        assert!(record.contains("\"kind\":\"generate\""));
        assert!(record.contains("\"model_sha256\":\"0909"));
        assert!(record.contains("\"request_id\":\"req-1\""));
        verify(&record, key.public_key()).unwrap();
    }

    #[test]
    fn tampering_breaks_verification() {
        let (key, _der) = SigningKey::generate().unwrap();
        let record = sign_at(&input(&[1, 2, 3], "abc"), &key, 123);
        let tampered = record.replace("\"created_unix\":123", "\"created_unix\":124");
        assert_ne!(tampered, record);
        assert!(verify(&tampered, key.public_key()).is_err());
        assert!(verify(&record, &[0u8; 32]).is_err());
    }

    #[test]
    fn key_round_trips_through_pkcs8() {
        let (key, der) = SigningKey::generate().unwrap();
        let loaded = SigningKey::from_pkcs8_der(&der).unwrap();
        assert_eq!(key.key_id(), loaded.key_id());
        assert_eq!(key.public_key(), loaded.public_key());
    }

    #[test]
    fn writes_outputs() {
        let dir = std::env::temp_dir();
        let out = dir.join(format!("reflex_att_out_{}.json", std::process::id()));
        let log = dir.join(format!("reflex_att_log_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&log);
        let (key, _der) = SigningKey::generate().unwrap();
        for _ in 0..2 {
            let record = sign_at(&input(&[1], "x"), &key, 1);
            write_outputs(
                &record,
                Some(out.to_str().unwrap()),
                Some(log.to_str().unwrap()),
            )
            .unwrap();
        }
        assert_eq!(std::fs::read_to_string(&out).unwrap().lines().count(), 1);
        assert_eq!(std::fs::read_to_string(&log).unwrap().lines().count(), 2);
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&log);
    }
}
