//! Optional per-request signed audit records for the sidecar.
//!
//! Enabled when the binary is built with `--features attestation` and the
//! `REFLEX_ATTESTATION_KEY` environment variable names a PKCS#8 v2 DER Ed25519
//! key. Each record is appended as one JSON line to `REFLEX_AUDIT_LOG` (or
//! written to stderr when that is unset). This is deliberately opt-in: the
//! default sidecar build stays pure-safe-Rust with no crypto dependency.
//!
//! Records are independent of, but structurally compatible with, the core
//! engine's `src/attestation.rs` records: same field names for the hashes,
//! token ids, timestamp, key id and signature, plus a `model` label the sidecar
//! knows (the engine signs the GGUF digest instead). Signing covers every byte
//! of the object before the `"signature"` field, so any verifier that splits
//! there and re-adds the closing brace can check it.

use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub const KEY_ENV: &str = "REFLEX_ATTESTATION_KEY";
pub const AUDIT_LOG_ENV: &str = "REFLEX_AUDIT_LOG";

pub struct Auditor {
    pair: Ed25519KeyPair,
    key_id: String,
    audit_log: Option<String>,
}

impl std::fmt::Debug for Auditor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Auditor")
            .field("key_id", &self.key_id)
            .field("audit_log", &self.audit_log)
            .finish_non_exhaustive()
    }
}

impl Auditor {
    /// `None` when the env var is unset; an unreadable/invalid key is reported
    /// once and also yields `None` rather than refusing to start the sidecar.
    pub fn from_env() -> Option<Auditor> {
        let path = std::env::var(KEY_ENV).ok()?;
        let der = match std::fs::read(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[adapter] cannot read {KEY_ENV} `{path}`: {e}; attestations disabled");
                return None;
            }
        };
        let pair = match Ed25519KeyPair::from_pkcs8(&der) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[adapter] {KEY_ENV} `{path}` is not PKCS#8 Ed25519 DER: {e}; attestations disabled");
                return None;
            }
        };
        let key_id = hex(&Sha256::digest(pair.public_key().as_ref()));
        Some(Auditor {
            pair,
            key_id,
            audit_log: std::env::var(AUDIT_LOG_ENV).ok(),
        })
    }

    /// Signs and records one completed request. Failures are logged, never
    /// returned: an audit sink problem must not turn a successful completion
    /// into an HTTP error.
    pub fn log(
        &self,
        kind: &str,
        model: &str,
        request_id: &str,
        prompt: &str,
        token_ids: &[u32],
        text: &str,
    ) {
        let mut canonical = String::with_capacity(256);
        canonical.push_str("{\"version\":1,\"kind\":");
        push_json_str(&mut canonical, kind);
        canonical.push_str(",\"model\":");
        push_json_str(&mut canonical, model);
        canonical.push_str(",\"request_id\":");
        push_json_str(&mut canonical, request_id);
        canonical.push_str(",\"prompt_sha256\":");
        push_json_str(&mut canonical, &hex(&Sha256::digest(prompt.as_bytes())));
        canonical.push_str(",\"token_ids\":[");
        for (i, id) in token_ids.iter().enumerate() {
            if i > 0 {
                canonical.push(',');
            }
            canonical.push_str(&id.to_string());
        }
        canonical.push(']');
        canonical.push_str(",\"text_sha256\":");
        push_json_str(&mut canonical, &hex(&Sha256::digest(text.as_bytes())));
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        canonical.push_str(",\"created_unix\":");
        canonical.push_str(&created.to_string());
        canonical.push_str(",\"key_id\":");
        push_json_str(&mut canonical, &self.key_id);
        canonical.push('}');
        let signature = hex(self.pair.sign(canonical.as_bytes()).as_ref());
        canonical.pop();
        canonical.push_str(",\"signature\":");
        push_json_str(&mut canonical, &signature);
        canonical.push('}');

        match &self.audit_log {
            Some(path) => match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                Ok(mut f) => {
                    if let Err(e) = f
                        .write_all(canonical.as_bytes())
                        .and_then(|_| f.write_all(b"\n"))
                    {
                        eprintln!("[adapter] failed to append audit log `{path}`: {e}");
                    }
                }
                Err(e) => eprintln!("[adapter] cannot open audit log `{path}`: {e}"),
            },
            None => eprintln!("[adapter] attestation {canonical}"),
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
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
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::rand::SystemRandom;
    use ring::signature::{UnparsedPublicKey, ED25519};

    #[test]
    fn record_verifies_against_the_key() {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let auditor = Auditor {
            key_id: hex(&Sha256::digest(pair.public_key().as_ref())),
            pair,
            audit_log: None,
        };
        let mut canonical = String::new();
        canonical.push_str("{\"version\":1,\"kind\":\"chat\",\"text_sha256\":\"");
        canonical.push_str(&hex(&Sha256::digest(b"hello")));
        canonical.push_str("\",\"key_id\":");
        push_json_str(&mut canonical, &auditor.key_id);
        canonical.push('}');
        let sig = auditor.pair.sign(canonical.as_bytes());
        UnparsedPublicKey::new(&ED25519, auditor.pair.public_key().as_ref())
            .verify(canonical.as_bytes(), sig.as_ref())
            .unwrap();
    }
}
