//! Caller-managed KV **prefix snapshots**: a self-describing file holding a
//! model's post-prompt KV state plus the exact prompt it belongs to.
//!
//! This is deliberately not an engine-side cache manager. The engine never
//! creates, lists, names, evicts or discovers snapshot files; it only writes
//! the bytes the caller asked for at the caller's path and validates the
//! bytes the caller hands back. Locating, indexing and sharing snapshots is an
//! orchestrator concern (lookup, storage quota, multi-tenant policy), which is
//! why this module has no directory layout, no registry and no background
//! work -- the same Non-goals boundary as `docs/DEVELOPMENT.md`.
//!
//! A snapshot is:
//!
//! ```text
//! magic "RFLXSNP\0" | version u32 | flags u32
//! arch_len u32 | arch bytes | quant_len u32 | quant bytes
//! model_sha256 [32]
//! token_count u32 | token ids (u32 LE each) | token_ids_sha256 [32]
//! prefix_text_len u32 | prefix text (UTF-8)
//! kv_payload_len u64
//! <the standard KV-cache file from crate::kv_io, starting immediately here>
//! ```
//!
//! `kv_payload_len` is patched after the payload is streamed, so saving never
//! copies the KV cache through host memory a second time. On load the KV
//! bytes are parsed in place with [`crate::kv_io::import_kv_at`], keeping the
//! payload lazily-read `KvValues::File` ranges the existing import path uses.

use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::ReflexError;
use crate::kv_io::{export_kv_to, import_kv_at, ImportedKv};
use crate::sha256::{self, Sha256};

const MAGIC: &[u8; 8] = b"RFLXSNP\0";
const VERSION: u32 = 1;
const MAX_METADATA_LEN: usize = 1 << 20;

/// What identifies the prefix a snapshot belongs to, and the model that made
/// it. Every field is checked before the KV bytes are used, so a snapshot
/// from a different model, quantization, architecture or prompt fails loudly
/// instead of silently producing wrong tokens.
#[derive(Debug, Clone)]
pub struct SnapshotHeader {
    /// `ArchitectureKind::as_str()` of the model that wrote it.
    pub arch: String,
    /// The model's weight dtype (`f16`/`f32`), which changes kernel outputs
    /// slightly and so must match.
    pub quant: String,
    /// SHA-256 of the GGUF file.
    pub model_sha256: [u8; 32],
    /// The exact prompt text encoded into the KV state.
    pub prefix_text: String,
    /// The prompt's token ids, for a cheap re-encode check on load.
    pub token_ids: Vec<u32>,
}

/// A parsed snapshot whose KV payload is still a set of lazy file ranges.
pub struct Snapshot {
    pub header: SnapshotHeader,
    pub kv: ImportedKv,
    pub kv_payload_len: u64,
}

impl Snapshot {
    /// Checks this snapshot describes `model` with `model_sha256`, and that
    /// re-encoding the stored prompt text still produces the stored ids. The
    /// tokenizer check catches a changed tokenizer at the same GGUF path
    /// (custom chat templates can change encoding) as well as a truncated or
    /// hand-edited file.
    pub fn validate_for(
        &self,
        model: &crate::model::Model,
        model_sha256: &[u8; 32],
    ) -> Result<(), ReflexError> {
        if self.header.model_sha256 != *model_sha256 {
            return Err(crate::reflex_err!(
                InvalidInput,
                "state file belongs to a different model (GGUF SHA-256 {} != {})",
                sha256::to_hex(&self.header.model_sha256),
                sha256::to_hex(model_sha256)
            ));
        }
        let arch = model.architecture_kind().as_str();
        if self.header.arch != arch {
            return Err(crate::reflex_err!(
                InvalidInput,
                "state file was saved by a {} model, this one is {}",
                self.header.arch,
                arch
            ));
        }
        let quant = model.weights_dtype().as_str();
        if self.header.quant != quant {
            return Err(crate::reflex_err!(
                InvalidInput,
                "state file was saved with --weights {}, this process is {}",
                self.header.quant,
                quant
            ));
        }
        let ids = model.encode_prompt_ids(&self.header.prefix_text)?;
        if ids != self.header.token_ids {
            return Err(crate::reflex_err!(
                InvalidInput,
                "state file's prompt does not re-encode to the saved token ids"
            ));
        }
        let (seq_len, _) = self.kv.shape();
        if seq_len != self.header.token_ids.len() {
            return Err(crate::reflex_err!(
                KvCache,
                "state file's KV cache holds {seq_len} positions but its prompt is {} tokens",
                self.header.token_ids.len()
            ));
        }
        Ok(())
    }

    /// The prompt text recorded when the state was saved.
    pub fn prefix_text(&self) -> &str {
        &self.header.prefix_text
    }
}

/// Saves `kv` (the state after `header.prefix_text`) to `path`.
pub fn save(path: &str, header: &SnapshotHeader, kv: &ImportedKv) -> Result<(), ReflexError> {
    let mut f =
        std::fs::File::create(path).map_err(|e| crate::reflex_err!(Io, "create {path}: {e}"))?;
    let fields = header_bytes(header);
    f.write_all(&fields)
        .map_err(|e| crate::reflex_err!(Io, "write state header: {e}"))?;
    let len_pos = fields.len() as u64;
    f.write_all(&0u64.to_le_bytes())
        .map_err(|e| crate::reflex_err!(Io, "write state header: {e}"))?;
    let payload_start = len_pos + 8;
    export_kv_to(&mut f, kv)?;
    let payload_len = f
        .seek(SeekFrom::End(0))
        .map_err(|e| crate::reflex_err!(Io, "stat {path}: {e}"))?
        - payload_start;
    f.seek(SeekFrom::Start(len_pos))
        .map_err(|e| crate::reflex_err!(Io, "seek {path}: {e}"))?;
    f.write_all(&payload_len.to_le_bytes())
        .map_err(|e| crate::reflex_err!(Io, "write state header: {e}"))?;
    Ok(())
}

fn header_bytes(header: &SnapshotHeader) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&VERSION.to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes()); // flags
    put_str(&mut v, &header.arch);
    put_str(&mut v, &header.quant);
    v.extend_from_slice(&header.model_sha256);
    v.extend_from_slice(&(header.token_ids.len() as u32).to_le_bytes());
    for &id in &header.token_ids {
        v.extend_from_slice(&id.to_le_bytes());
    }
    v.extend_from_slice(&token_ids_sha256(&header.token_ids));
    put_str(&mut v, &header.prefix_text);
    v
}

fn put_str(v: &mut Vec<u8>, s: &str) {
    v.extend_from_slice(&(s.len() as u32).to_le_bytes());
    v.extend_from_slice(s.as_bytes());
}

/// SHA-256 over the token ids as little-endian `u32`s.
pub fn token_ids_sha256(ids: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut buf = [0u8; 4096];
    let mut n = 0;
    for &id in ids {
        buf[n..n + 4].copy_from_slice(&id.to_le_bytes());
        n += 4;
        if n == buf.len() {
            h.update(&buf);
            n = 0;
        }
    }
    h.update(&buf[..n]);
    h.finish()
}

/// Loads and structurally validates a snapshot. Model-specific checks are
/// [`Snapshot::validate_for`].
pub fn load(path: &str) -> Result<Snapshot, ReflexError> {
    let mut f =
        std::fs::File::open(path).map_err(|e| crate::reflex_err!(Io, "open {path}: {e}"))?;
    let mut magic = [0u8; 8];
    read_exact(&mut f, &mut magic, path)?;
    if &magic != MAGIC {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: not a reflex state file (bad magic)"
        ));
    }
    let version = read_u32(&mut f, path)?;
    if version != VERSION {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: unsupported state file version {version} (expected {VERSION})"
        ));
    }
    let flags = read_u32(&mut f, path)?;
    if flags != 0 {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: unsupported state file flags {flags:#x}"
        ));
    }
    let arch = read_str(&mut f, path, "architecture")?;
    let quant = read_str(&mut f, path, "quantization")?;
    let mut model_sha256 = [0u8; 32];
    read_exact(&mut f, &mut model_sha256, path)?;
    let count = read_u32(&mut f, path)? as usize;
    crate::limits::check_positions(count, 0, 0)?;
    let mut token_ids = Vec::with_capacity(count);
    for _ in 0..count {
        token_ids.push(read_u32(&mut f, path)?);
    }
    let mut ids_sha = [0u8; 32];
    read_exact(&mut f, &mut ids_sha, path)?;
    if ids_sha != token_ids_sha256(&token_ids) {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: state file token ids are corrupt (digest mismatch)"
        ));
    }
    let prefix_text = read_str(&mut f, path, "prompt text")?;
    let mut len_buf = [0u8; 8];
    read_exact(&mut f, &mut len_buf, path)?;
    let kv_payload_len = u64::from_le_bytes(len_buf);
    let payload_start = f
        .stream_position()
        .map_err(|e| crate::reflex_err!(Io, "stat {path}: {e}"))?;
    drop(f);
    let kv = import_kv_at(path, payload_start)?;
    let (seq_len, _) = kv.shape();
    if seq_len != count {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: state file's KV cache holds {seq_len} positions but the header records {count} tokens"
        ));
    }
    Ok(Snapshot {
        header: SnapshotHeader {
            arch,
            quant,
            model_sha256,
            prefix_text,
            token_ids,
        },
        kv,
        kv_payload_len,
    })
}

/// Streams `path` through SHA-256 without loading it into memory.
pub fn file_sha256(path: &str) -> Result<[u8; 32], ReflexError> {
    let mut f =
        std::fs::File::open(path).map_err(|e| crate::reflex_err!(Io, "open {path}: {e}"))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| crate::reflex_err!(Io, "read {path}: {e}"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish())
}

fn read_exact(f: &mut impl Read, buf: &mut [u8], path: &str) -> Result<(), ReflexError> {
    f.read_exact(buf)
        .map_err(|e| crate::reflex_err!(KvCache, "{path}: truncated state file: {e}"))
}

fn read_u32(f: &mut impl Read, path: &str) -> Result<u32, ReflexError> {
    let mut b = [0u8; 4];
    read_exact(f, &mut b, path)?;
    Ok(u32::from_le_bytes(b))
}

fn read_str(f: &mut impl Read, path: &str, what: &str) -> Result<String, ReflexError> {
    let len = read_u32(f, path)? as usize;
    if len > MAX_METADATA_LEN {
        return Err(crate::reflex_err!(
            KvCache,
            "{path}: implausible {what} length {len}"
        ));
    }
    let mut b = vec![0u8; len];
    read_exact(f, &mut b, path)?;
    String::from_utf8(b)
        .map_err(|e| crate::reflex_err!(KvCache, "{path}: {what} is not UTF-8: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_io::{DenseKvCache, KvValues};

    fn tmp(name: &str) -> String {
        std::env::temp_dir()
            .join(format!("reflex_snapshot_{name}_{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    fn sample() -> ImportedKv {
        ImportedKv::Dense(DenseKvCache {
            seq_len: 3,
            num_kv_heads: 2,
            head_dim: 4,
            k_caches: (0..2)
                .map(|l| KvValues::Host((0..24).map(|i| (l * 100 + i) as f32).collect()))
                .collect(),
            v_caches: (0..2)
                .map(|l| KvValues::Host((0..24).map(|i| (l * 200 + i) as f32).collect()))
                .collect(),
            space_prefix_next: Some(true),
        })
    }

    fn header() -> SnapshotHeader {
        SnapshotHeader {
            arch: "dense".into(),
            quant: "f16".into(),
            model_sha256: [7; 32],
            prefix_text: "hello world".into(),
            token_ids: vec![1, 2, 3],
        }
    }

    #[test]
    fn round_trips_and_validates_structure() {
        let path = tmp("roundtrip");
        save(&path, &header(), &sample()).unwrap();
        let s = load(&path).unwrap();
        assert_eq!(s.header.arch, "dense");
        assert_eq!(s.header.quant, "f16");
        assert_eq!(s.header.model_sha256, [7; 32]);
        assert_eq!(s.header.token_ids, vec![1, 2, 3]);
        assert_eq!(s.header.prefix_text, "hello world");
        assert_eq!(s.kv.shape(), (3, 2));
        assert!(s.kv_payload_len > 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_corrupt_token_digest() {
        let path = tmp("corrupt");
        save(&path, &header(), &sample()).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        // Flip a token id: it is the last u32 before the 32-byte digest.
        // Layout: 8 magic + 4 version + 4 flags + (4+5) arch + (4+3) quant
        // + 32 sha + 4 count + 12 ids; the digest follows the ids.
        let ids_start = 8 + 4 + 4 + 4 + 5 + 4 + 3 + 32 + 4;
        bytes[ids_start] ^= 0xff;
        std::fs::write(&path, &bytes).unwrap();
        let err = match load(&path) {
            Ok(_) => panic!("corrupt state file was accepted"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("digest mismatch"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_truncated_file() {
        let path = tmp("truncated");
        save(&path, &header(), &sample()).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(load(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn file_sha256_matches_digest() {
        let path = tmp("sha");
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(file_sha256(&path).unwrap(), sha256::digest(b"abc"));
        let _ = std::fs::remove_file(&path);
    }
}
