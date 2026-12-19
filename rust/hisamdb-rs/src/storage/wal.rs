use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::error::Result;
use crate::storage::binary::{
    decode_opt_metadata, decode_opt_sparse, encode_opt_metadata, encode_opt_sparse,
};
use crate::types::{Metadata, SparseVector, WalSyncMode};
use crate::util::{crc32, crc32_update};

const WAL_MAGIC: &[u8; 4] = b"HWAL";
const WAL_HDR_SIZE: usize = 21; // magic(4) + lsn(8) + op(1) + payload_len(4) + crc32(4)

pub const OP_ADD: u8 = 1;
pub const OP_UPSERT: u8 = 2;
pub const OP_DELETE: u8 = 3;
pub const OP_CHECKPOINT: u8 = 4;
pub const OP_COMPACT: u8 = 5;

/// Decoded Write-Ahead Log operation.
#[derive(Debug, Clone)]
pub enum WalOp {
    Add {
        epoch: u64,
        id: String,
        vector: Vec<f32>,
        document: Option<String>,
        metadata: Option<Metadata>,
        sparse: Option<SparseVector>,
    },
    Upsert {
        epoch: u64,
        id: String,
        vector: Vec<f32>,
        document: Option<String>,
        metadata: Option<Metadata>,
        sparse: Option<SparseVector>,
    },
    Delete {
        epoch: u64,
        ids: Vec<String>,
        slots: Vec<u32>,
    },
    Checkpoint {
        epoch: u64,
        alive_count: u64,
    },
    Compact {
        epoch: u64,
        alive_count: u64,
    },
}

#[derive(Debug, Clone)]
pub struct WalRecord {
    pub lsn: u64,
    pub op_code: u8,
    pub op: WalOp,
}

struct WalState {
    lsn: u64,
    file: Option<File>,
}

/// Thread-safe, CRC32-protected binary Write-Ahead Log with torn-write recovery.
///
/// Frame format (21-byte header + binary payload):
/// - `[0..4)`   Magic: `b"HWAL"`
/// - `[4..12)`  LSN: `u64` (little-endian)
/// - `[12]`     OpCode: `u8` (1=ADD, 2=UPSERT, 3=DELETE, 4=CHECKPOINT, 5=COMPACT)
/// - `[13..17)` PayloadLen: `u32` (little-endian)
/// - `[17..21)` CRC32: `u32` over `[0..17)` + payload
/// - `[21..)`   Payload bytes
pub struct WriteAheadLog {
    path: PathBuf,
    sync_mode: WalSyncMode,
    state: Mutex<WalState>,
}

impl WriteAheadLog {
    pub fn open(path: impl Into<PathBuf>, sync_mode: WalSyncMode) -> Result<Self> {
        let path = path.into();
        let wal = Self {
            path,
            sync_mode,
            state: Mutex::new(WalState { lsn: 0, file: None }),
        };
        if wal.path.exists() {
            let (recs, _) = wal.replay(false)?;
            if let Some(last) = recs.last() {
                wal.state.lock().unwrap().lsn = last.lsn;
            }
        }
        Ok(wal)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn current_lsn(&self) -> u64 {
        self.state.lock().unwrap().lsn
    }

    pub fn size_bytes(&self) -> u64 {
        if let Ok(mut st) = self.state.lock() {
            if let Some(ref mut f) = st.file {
                let _ = f.flush();
            }
        }
        fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }

    fn append_frame(&self, op_code: u8, payload: &[u8]) -> Result<u64> {
        let mut st = self.state.lock().unwrap();
        st.lsn += 1;
        let lsn = st.lsn;
        let mut prefix = [0u8; 17];
        prefix[0..4].copy_from_slice(WAL_MAGIC);
        prefix[4..12].copy_from_slice(&lsn.to_le_bytes());
        prefix[12] = op_code;
        prefix[13..17].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        let crc = crc32_update(crc32(&prefix), payload);

        if st.file.is_none() {
            if let Some(parent) = self.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)?;
            st.file = Some(f);
        }

        let f = st.file.as_mut().unwrap();
        f.write_all(&prefix)?;
        f.write_all(&crc.to_le_bytes())?;
        f.write_all(payload)?;
        f.flush()?;
        if self.sync_mode == WalSyncMode::Full {
            f.sync_data()?;
        }
        Ok(lsn)
    }

    pub fn append_add(
        &self,
        epoch: u64,
        id: &str,
        vector: &[f32],
        document: Option<&str>,
        metadata: Option<&Metadata>,
        sparse: Option<&SparseVector>,
    ) -> Result<u64> {
        let payload = encode_entry_payload(epoch, id, vector, document, metadata, sparse);
        self.append_frame(OP_ADD, &payload)
    }

    pub fn append_upsert(
        &self,
        epoch: u64,
        id: &str,
        vector: &[f32],
        document: Option<&str>,
        metadata: Option<&Metadata>,
        sparse: Option<&SparseVector>,
    ) -> Result<u64> {
        let payload = encode_entry_payload(epoch, id, vector, document, metadata, sparse);
        self.append_frame(OP_UPSERT, &payload)
    }

    pub fn append_delete(&self, epoch: u64, ids: &[String], slots: &[u32]) -> Result<u64> {
        let mut payload = Vec::with_capacity(16 + ids.len() * 12 + slots.len() * 4);
        payload.extend_from_slice(&epoch.to_le_bytes());
        payload.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        for id in ids {
            payload.extend_from_slice(&(id.len() as u32).to_le_bytes());
            payload.extend_from_slice(id.as_bytes());
        }
        payload.extend_from_slice(&(slots.len() as u32).to_le_bytes());
        for &s in slots {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        self.append_frame(OP_DELETE, &payload)
    }

    pub fn append_checkpoint(&self, epoch: u64, alive_count: usize) -> Result<u64> {
        let mut payload = [0u8; 16];
        payload[0..8].copy_from_slice(&epoch.to_le_bytes());
        payload[8..16].copy_from_slice(&(alive_count as u64).to_le_bytes());
        self.append_frame(OP_CHECKPOINT, &payload)
    }

    pub fn append_compact(&self, epoch: u64, alive_count: usize) -> Result<u64> {
        let mut payload = [0u8; 16];
        payload[0..8].copy_from_slice(&epoch.to_le_bytes());
        payload[8..16].copy_from_slice(&(alive_count as u64).to_le_bytes());
        self.append_frame(OP_COMPACT, &payload)
    }

    /// Read and CRC32-validate every frame in the WAL.
    /// If a torn header/payload or CRC32 mismatch is found at the tail and
    /// `truncate_corrupt_tail` is true, truncates the corrupt bytes cleanly on disk.
    pub fn replay(&self, truncate_corrupt_tail: bool) -> Result<(Vec<WalRecord>, usize)> {
        let mut st = self.state.lock().unwrap();
        if let Some(ref mut f) = st.file {
            let _ = f.flush();
        }
        if !self.path.exists() {
            return Ok((Vec::new(), 0));
        }
        let data = fs::read(&self.path)?;
        let total = data.len();
        let mut pos = 0usize;
        let mut records = Vec::new();

        while pos < total {
            if pos + WAL_HDR_SIZE > total {
                break; // Torn header
            }
            if &data[pos..pos + 4] != WAL_MAGIC {
                break;
            }
            let lsn = u64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap());
            let op_code = data[pos + 12];
            let plen = u32::from_le_bytes(data[pos + 13..pos + 17].try_into().unwrap()) as usize;
            let expected_crc = u32::from_le_bytes(data[pos + 17..pos + 21].try_into().unwrap());
            let frame_end = match pos.checked_add(WAL_HDR_SIZE).and_then(|v| v.checked_add(plen)) {
                Some(e) if e <= total => e,
                _ => break, // Torn payload
            };
            let prefix = &data[pos..pos + 17];
            let payload = &data[pos + WAL_HDR_SIZE..frame_end];
            if crc32_update(crc32(prefix), payload) != expected_crc {
                break; // Bit-flip or partial write
            }
            let Some(op) = decode_op(op_code, payload) else {
                break;
            };
            records.push(WalRecord { lsn, op_code, op });
            pos = frame_end;
        }

        let truncated = total - pos;
        if truncated > 0 && truncate_corrupt_tail {
            st.file = None;
            let f = OpenOptions::new().read(true).write(true).open(&self.path)?;
            f.set_len(pos as u64)?;
            f.sync_data()?;
        }
        if let Some(last) = records.last() {
            st.lsn = st.lsn.max(last.lsn);
        }
        Ok((records, truncated))
    }

    /// Truncate WAL after a successful checkpoint/compaction.
    pub fn truncate(&self) -> Result<()> {
        let mut st = self.state.lock().unwrap();
        st.file = None;
        if self.path.exists() {
            let f = OpenOptions::new().write(true).truncate(true).open(&self.path)?;
            f.sync_data()?;
        }
        Ok(())
    }
}

fn encode_entry_payload(
    epoch: u64,
    id: &str,
    vector: &[f32],
    document: Option<&str>,
    metadata: Option<&Metadata>,
    sparse: Option<&SparseVector>,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(32 + id.len() + vector.len() * 4);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(id.len() as u32).to_le_bytes());
    buf.extend_from_slice(id.as_bytes());
    buf.extend_from_slice(&(vector.len() as u32).to_le_bytes());
    for &v in vector {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    match document {
        None => buf.push(0),
        Some(d) => {
            buf.push(1);
            buf.extend_from_slice(&(d.len() as u32).to_le_bytes());
            buf.extend_from_slice(d.as_bytes());
        }
    }
    encode_opt_metadata(&mut buf, metadata);
    encode_opt_sparse(&mut buf, sparse);
    buf
}

fn decode_entry_payload(payload: &[u8]) -> Option<(u64, String, Vec<f32>, Option<String>, Option<Metadata>, Option<SparseVector>)> {
    let mut pos = 0usize;
    if pos + 12 > payload.len() {
        return None;
    }
    let epoch = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
    pos += 8;
    let id_len = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
    pos += 4;
    if pos + id_len > payload.len() {
        return None;
    }
    let id = std::str::from_utf8(&payload[pos..pos + id_len]).ok()?.to_owned();
    pos += id_len;
    if pos + 4 > payload.len() {
        return None;
    }
    let dim = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
    pos += 4;
    if pos + dim * 4 > payload.len() {
        return None;
    }
    let vector: Vec<f32> = payload[pos..pos + dim * 4]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += dim * 4;
    if pos >= payload.len() {
        return None;
    }
    let doc = if payload[pos] == 0 {
        pos += 1;
        None
    } else {
        pos += 1;
        if pos + 4 > payload.len() {
            return None;
        }
        let dlen = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
        pos += 4;
        if pos + dlen > payload.len() {
            return None;
        }
        let s = std::str::from_utf8(&payload[pos..pos + dlen]).ok()?.to_owned();
        pos += dlen;
        Some(s)
    };
    let meta = decode_opt_metadata(payload, &mut pos).ok()?;
    let sparse = decode_opt_sparse(payload, &mut pos).ok()?;
    Some((epoch, id, vector, doc, meta, sparse))
}

fn decode_op(op_code: u8, payload: &[u8]) -> Option<WalOp> {
    match op_code {
        OP_ADD => {
            let (epoch, id, vector, document, metadata, sparse) = decode_entry_payload(payload)?;
            Some(WalOp::Add {
                epoch,
                id,
                vector,
                document,
                metadata,
                sparse,
            })
        }
        OP_UPSERT => {
            let (epoch, id, vector, document, metadata, sparse) = decode_entry_payload(payload)?;
            Some(WalOp::Upsert {
                epoch,
                id,
                vector,
                document,
                metadata,
                sparse,
            })
        }
        OP_DELETE => {
            let mut pos = 0usize;
            if pos + 12 > payload.len() {
                return None;
            }
            let epoch = u64::from_le_bytes(payload[pos..pos + 8].try_into().ok()?);
            pos += 8;
            let n_ids = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
            pos += 4;
            let mut ids = Vec::with_capacity(n_ids);
            for _ in 0..n_ids {
                if pos + 4 > payload.len() {
                    return None;
                }
                let len = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                if pos + len > payload.len() {
                    return None;
                }
                ids.push(std::str::from_utf8(&payload[pos..pos + len]).ok()?.to_owned());
                pos += len;
            }
            if pos + 4 > payload.len() {
                return None;
            }
            let n_slots = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
            pos += 4;
            if pos + n_slots * 4 > payload.len() {
                return None;
            }
            let slots: Vec<u32> = payload[pos..pos + n_slots * 4]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            Some(WalOp::Delete { epoch, ids, slots })
        }
        OP_CHECKPOINT if payload.len() >= 16 => Some(WalOp::Checkpoint {
            epoch: u64::from_le_bytes(payload[0..8].try_into().ok()?),
            alive_count: u64::from_le_bytes(payload[8..16].try_into().ok()?),
        }),
        OP_COMPACT if payload.len() >= 16 => Some(WalOp::Compact {
            epoch: u64::from_le_bytes(payload[0..8].try_into().ok()?),
            alive_count: u64::from_le_bytes(payload[8..16].try_into().ok()?),
        }),
        _ => None,
    }
}
