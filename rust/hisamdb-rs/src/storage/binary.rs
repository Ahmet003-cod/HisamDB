use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::error::{HisamError, Result};
use crate::types::{
    CollectionConfig, IndexParams, IndexType, Metadata, Metric, QuantizationType, SparseVector,
    StorageDType, Value, WalSyncMode,
};
use crate::util::{atomic_write, atomic_write_slices, crc32};

pub const VEC_MAGIC: &[u8; 8] = b"HDBVEC01";
pub const VEC_HEADER_SIZE: usize = 64;
const COL_MAGIC: &[u8; 8] = b"HDBCOL01";

/// Pack 64-byte CRC32-protected `.hdbvec` header.
pub fn pack_vec_header(dtype: StorageDType, dim: usize, count: usize, data_crc: u32) -> [u8; VEC_HEADER_SIZE] {
    let mut hdr = [0u8; VEC_HEADER_SIZE];
    hdr[0..8].copy_from_slice(VEC_MAGIC);
    hdr[8..10].copy_from_slice(&1u16.to_le_bytes());
    hdr[10..12].copy_from_slice(&dtype.to_u16().to_le_bytes());
    hdr[12..16].copy_from_slice(&(dim as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&(count as u64).to_le_bytes());
    let hdr_crc = crc32(&hdr[0..24]);
    hdr[24..28].copy_from_slice(&hdr_crc.to_le_bytes());
    hdr[28..32].copy_from_slice(&data_crc.to_le_bytes());
    hdr
}

pub fn unpack_vec_header(hdr: &[u8], path: &Path) -> Result<(StorageDType, usize, usize, u32)> {
    if hdr.len() < VEC_HEADER_SIZE {
        return Err(HisamError::DataCorruption(format!(
            "vector header too short: '{}'",
            path.display()
        )));
    }
    if &hdr[0..8] != VEC_MAGIC {
        return Err(HisamError::DataCorruption(format!(
            "invalid vector magic: '{}'",
            path.display()
        )));
    }
    let ver = u16::from_le_bytes(hdr[8..10].try_into().unwrap());
    if ver != 1 {
        return Err(HisamError::DataCorruption(format!(
            "unsupported vector format version {ver}: '{}'",
            path.display()
        )));
    }
    let expected_crc = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
    if crc32(&hdr[0..24]) != expected_crc {
        return Err(HisamError::DataCorruption(format!(
            "vector header CRC32 mismatch: '{}'",
            path.display()
        )));
    }
    let dtype = StorageDType::from_u16(u16::from_le_bytes(hdr[10..12].try_into().unwrap()))?;
    let dim = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let count = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let data_crc = u32::from_le_bytes(hdr[28..32].try_into().unwrap());
    Ok((dtype, dim, count, data_crc))
}

/// Atomically write raw contiguous vector bytes with 64-byte CRC32 header.
pub fn write_vectors_atomic(
    path: &Path,
    dtype: StorageDType,
    dim: usize,
    count: usize,
    raw_bytes: &[u8],
    compute_data_crc: bool,
) -> Result<()> {
    write_vectors_atomic_aligned(path, dtype, dim, count, raw_bytes, compute_data_crc, 0)
}

/// Atomically write raw contiguous vector bytes with 64-byte CRC32 header, optionally
/// zero-padding the trailing end of the file to a multiple of `pad_multiple` bytes
/// (required for `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` reads near EOF).
/// `data_crc` is always computed over the exact unpadded `raw_bytes`.
pub fn write_vectors_atomic_aligned(
    path: &Path,
    dtype: StorageDType,
    dim: usize,
    count: usize,
    raw_bytes: &[u8],
    compute_data_crc: bool,
    pad_multiple: usize,
) -> Result<()> {
    let item_bytes = match dtype {
        StorageDType::Float32 => 4usize,
        StorageDType::Float16 => 2usize,
    };
    let expected_bytes = count * dim * item_bytes;
    if raw_bytes.len() != expected_bytes {
        return Err(HisamError::DataCorruption(format!(
            "vector write byte mismatch: expected {expected_bytes}, got {}",
            raw_bytes.len()
        )));
    }
    let data_crc = if compute_data_crc && !raw_bytes.is_empty() {
        crc32(raw_bytes)
    } else {
        0
    };
    let hdr = pack_vec_header(dtype, dim, count, data_crc);
    let total_unpadded = VEC_HEADER_SIZE + raw_bytes.len();
    let zero_pad = if pad_multiple > 1 {
        let rem = total_unpadded % pad_multiple;
        if rem == 0 {
            0
        } else {
            pad_multiple - rem
        }
    } else {
        0
    };
    atomic_write_slices(path, &[&hdr, raw_bytes], zero_pad)
}

pub fn load_vectors_header(path: &Path) -> Result<(StorageDType, usize, usize, u32)> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; VEC_HEADER_SIZE];
    f.read_exact(&mut hdr)?;
    unpack_vec_header(&hdr, path)
}

pub fn load_vectors_f32(path: &Path, verify_crc: bool) -> Result<(Vec<f32>, usize, usize)> {
    let raw = fs::read(path)?;
    let (dtype, dim, count, data_crc) = unpack_vec_header(&raw, path)?;
    if dtype != StorageDType::Float32 {
        return Err(HisamError::DataCorruption(format!(
            "expected float32 vector file: '{}'",
            path.display()
        )));
    }
    let body = &raw[VEC_HEADER_SIZE..];
    let expected = count * dim * 4;
    if body.len() < expected {
        return Err(HisamError::DataCorruption(format!(
            "truncated float32 vector file: '{}'",
            path.display()
        )));
    }
    let data = &body[..expected];
    if verify_crc && data_crc != 0 && crc32(data) != data_crc {
        return Err(HisamError::DataCorruption(format!(
            "vector data CRC32 mismatch: '{}'",
            path.display()
        )));
    }
    let vecs: Vec<f32> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Ok((vecs, count, dim))
}

pub fn load_vectors_f16(path: &Path, verify_crc: bool) -> Result<(Vec<u16>, usize, usize)> {
    let raw = fs::read(path)?;
    let (dtype, dim, count, data_crc) = unpack_vec_header(&raw, path)?;
    if dtype != StorageDType::Float16 {
        return Err(HisamError::DataCorruption(format!(
            "expected float16 vector file: '{}'",
            path.display()
        )));
    }
    let body = &raw[VEC_HEADER_SIZE..];
    let expected = count * dim * 2;
    if body.len() < expected {
        return Err(HisamError::DataCorruption(format!(
            "truncated float16 vector file: '{}'",
            path.display()
        )));
    }
    let data = &body[..expected];
    if verify_crc && data_crc != 0 && crc32(data) != data_crc {
        return Err(HisamError::DataCorruption(format!(
            "vector data CRC32 mismatch: '{}'",
            path.display()
        )));
    }
    let vecs: Vec<u16> = data
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
        .collect();
    Ok((vecs, count, dim))
}

// ============================================================================
// Columnar Collection Metadata Snapshot (`.hdbcol`) with CRC32
// ============================================================================

/// Serialized collection config, IDs, documents, metadata, sparse vectors, and tombstones.
pub struct CollectionSnapshot {
    pub name: String,
    pub config: CollectionConfig,
    pub epoch: u64,
    pub ids: Vec<String>,
    pub documents: Vec<Option<String>>,
    pub metadatas: Vec<Option<Metadata>>,
    pub sparse_vectors: Vec<Option<SparseVector>>,
    pub deleted_mask: Vec<bool>,
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_str(data: &[u8], pos: &mut usize) -> Result<String> {
    if *pos + 4 > data.len() {
        return Err(HisamError::DataCorruption("truncated string length".into()));
    }
    let len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    if *pos + len > data.len() {
        return Err(HisamError::DataCorruption("truncated string payload".into()));
    }
    let s = std::str::from_utf8(&data[*pos..*pos + len])
        .map_err(|_| HisamError::DataCorruption("invalid UTF-8 in snapshot".into()))?
        .to_owned();
    *pos += len;
    Ok(s)
}

pub(crate) fn encode_value(buf: &mut Vec<u8>, val: &Value) {
    match val {
        Value::Null => buf.push(0),
        Value::Bool(b) => {
            buf.push(1);
            buf.push(*b as u8);
        }
        Value::Int(i) => {
            buf.push(2);
            buf.extend_from_slice(&i.to_le_bytes());
        }
        Value::Float(f) => {
            buf.push(3);
            buf.extend_from_slice(&f.to_le_bytes());
        }
        Value::String(s) => {
            buf.push(4);
            write_str(buf, s);
        }
        Value::Array(arr) => {
            buf.push(5);
            buf.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for item in arr {
                encode_value(buf, item);
            }
        }
        Value::Object(map) => {
            buf.push(6);
            buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
            for (k, v) in map {
                write_str(buf, k);
                encode_value(buf, v);
            }
        }
    }
}

pub(crate) fn decode_value(data: &[u8], pos: &mut usize) -> Result<Value> {
    if *pos >= data.len() {
        return Err(HisamError::DataCorruption("truncated value tag".into()));
    }
    let tag = data[*pos];
    *pos += 1;
    match tag {
        0 => Ok(Value::Null),
        1 => {
            if *pos >= data.len() {
                return Err(HisamError::DataCorruption("truncated bool value".into()));
            }
            let b = data[*pos] != 0;
            *pos += 1;
            Ok(Value::Bool(b))
        }
        2 => {
            if *pos + 8 > data.len() {
                return Err(HisamError::DataCorruption("truncated int value".into()));
            }
            let v = i64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(Value::Int(v))
        }
        3 => {
            if *pos + 8 > data.len() {
                return Err(HisamError::DataCorruption("truncated float value".into()));
            }
            let v = f64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
            *pos += 8;
            Ok(Value::Float(v))
        }
        4 => Ok(Value::String(read_str(data, pos)?)),
        5 => {
            if *pos + 4 > data.len() {
                return Err(HisamError::DataCorruption("truncated array len".into()));
            }
            let len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
            *pos += 4;
            let mut arr = Vec::with_capacity(len);
            for _ in 0..len {
                arr.push(decode_value(data, pos)?);
            }
            Ok(Value::Array(arr))
        }
        6 => {
            if *pos + 4 > data.len() {
                return Err(HisamError::DataCorruption("truncated object len".into()));
            }
            let len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
            *pos += 4;
            let mut map = BTreeMap::new();
            for _ in 0..len {
                let k = read_str(data, pos)?;
                let v = decode_value(data, pos)?;
                map.insert(k, v);
            }
            Ok(Value::Object(map))
        }
        _ => Err(HisamError::DataCorruption(format!("unknown value tag: {tag}"))),
    }
}

pub(crate) fn encode_opt_metadata(buf: &mut Vec<u8>, meta: Option<&Metadata>) {
    match meta {
        None => buf.push(0),
        Some(m) => {
            buf.push(1);
            buf.extend_from_slice(&(m.len() as u32).to_le_bytes());
            for (k, v) in m {
                write_str(buf, k);
                encode_value(buf, v);
            }
        }
    }
}

pub(crate) fn decode_opt_metadata(data: &[u8], pos: &mut usize) -> Result<Option<Metadata>> {
    if *pos >= data.len() {
        return Err(HisamError::DataCorruption("truncated metadata flag".into()));
    }
    let flag = data[*pos];
    *pos += 1;
    if flag == 0 {
        return Ok(None);
    }
    if *pos + 4 > data.len() {
        return Err(HisamError::DataCorruption("truncated metadata len".into()));
    }
    let len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let mut map = BTreeMap::new();
    for _ in 0..len {
        let k = read_str(data, pos)?;
        let v = decode_value(data, pos)?;
        map.insert(k, v);
    }
    Ok(Some(map))
}

pub(crate) fn encode_opt_sparse(buf: &mut Vec<u8>, sp: Option<&SparseVector>) {
    match sp {
        None => buf.push(0),
        Some(map) => {
            buf.push(1);
            buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
            for (k, &w) in map {
                write_str(buf, k);
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
}

pub(crate) fn decode_opt_sparse(data: &[u8], pos: &mut usize) -> Result<Option<SparseVector>> {
    if *pos >= data.len() {
        return Err(HisamError::DataCorruption("truncated sparse flag".into()));
    }
    let flag = data[*pos];
    *pos += 1;
    if flag == 0 {
        return Ok(None);
    }
    if *pos + 4 > data.len() {
        return Err(HisamError::DataCorruption("truncated sparse len".into()));
    }
    let len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let mut map = HashMap::with_capacity(len);
    for _ in 0..len {
        let k = read_str(data, pos)?;
        if *pos + 4 > data.len() {
            return Err(HisamError::DataCorruption("truncated sparse weight".into()));
        }
        let w = f32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        map.insert(k, w);
    }
    Ok(Some(map))
}

pub fn save_collection_meta(path: &Path, snap: &CollectionSnapshot) -> Result<()> {
    let mut body = Vec::with_capacity(128 + snap.ids.len() * 16);
    write_str(&mut body, &snap.name);
    body.extend_from_slice(&(snap.config.dimension as u32).to_le_bytes());
    body.extend_from_slice(&snap.config.metric.to_u16().to_le_bytes());
    body.extend_from_slice(&snap.config.index_type.to_u16().to_le_bytes());
    body.extend_from_slice(&snap.config.quantization.to_u16().to_le_bytes());
    body.extend_from_slice(&snap.config.storage_dtype.to_u16().to_le_bytes());
    body.push(snap.config.keep_raw_vectors as u8);
    body.push(snap.config.index_params.wal_sync.to_u8());
    body.push(snap.config.index_params.binary_use_mean_threshold as u8);

    let p = &snap.config.index_params;
    body.extend_from_slice(&(p.n_clusters as u32).to_le_bytes());
    body.extend_from_slice(&(p.nprobe as u32).to_le_bytes());
    body.extend_from_slice(&(p.pq_subvectors.unwrap_or(0) as u32).to_le_bytes());
    body.extend_from_slice(&(p.pq_centroids as u32).to_le_bytes());
    body.extend_from_slice(&(p.pq_iter as u32).to_le_bytes());
    body.extend_from_slice(&(p.ivf_iter as u32).to_le_bytes());
    body.extend_from_slice(&(p.hnsw_m as u32).to_le_bytes());
    body.extend_from_slice(&(p.hnsw_ef_construction as u32).to_le_bytes());
    body.extend_from_slice(&(p.hnsw_ef_search as u32).to_le_bytes());
    body.extend_from_slice(&(p.binary_rescore_multiplier as u32).to_le_bytes());
    body.extend_from_slice(&p.bm25_k1.to_le_bytes());
    body.extend_from_slice(&p.bm25_b.to_le_bytes());
    body.extend_from_slice(&p.compaction_threshold.to_le_bytes());
    body.extend_from_slice(&p.seed.to_le_bytes());
    body.extend_from_slice(&snap.epoch.to_le_bytes());

    let n = snap.ids.len();
    body.extend_from_slice(&(n as u64).to_le_bytes());

    // Column 1: deleted bitmask (1 byte per slot for fast zero-unpack load)
    for &d in &snap.deleted_mask {
        body.push(d as u8);
    }
    // Column 2: IDs
    for id in &snap.ids {
        write_str(&mut body, id);
    }
    // Column 3: documents (presence bit flags fast-skip when all None)
    let has_docs = snap.documents.iter().any(|d| d.is_some());
    body.push(has_docs as u8);
    if has_docs {
        for doc in &snap.documents {
            match doc {
                None => body.push(0),
                Some(s) => {
                    body.push(1);
                    write_str(&mut body, s);
                }
            }
        }
    }
    // Column 4: metadatas
    let has_metas = snap.metadatas.iter().any(|m| m.is_some());
    body.push(has_metas as u8);
    if has_metas {
        for meta in &snap.metadatas {
            encode_opt_metadata(&mut body, meta.as_ref());
        }
    }
    // Column 5: sparse vectors
    let has_sparse = snap.sparse_vectors.iter().any(|s| s.is_some());
    body.push(has_sparse as u8);
    if has_sparse {
        for sp in &snap.sparse_vectors {
            encode_opt_sparse(&mut body, sp.as_ref());
        }
    }

    let body_crc = crc32(&body);
    let mut out = Vec::with_capacity(20 + body.len());
    out.extend_from_slice(COL_MAGIC);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&body_crc.to_le_bytes());
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    atomic_write(path, &out)
}

pub fn load_collection_meta(path: &Path) -> Result<CollectionSnapshot> {
    let raw = fs::read(path)?;
    if raw.len() < 20 || &raw[0..8] != COL_MAGIC {
        return Err(HisamError::DataCorruption(format!(
            "invalid collection snapshot header: '{}'",
            path.display()
        )));
    }
    let ver = u16::from_le_bytes(raw[8..10].try_into().unwrap());
    let body_crc = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let body_len = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
    if ver != 1 || 20 + body_len > raw.len() {
        return Err(HisamError::DataCorruption(format!(
            "corrupted collection snapshot size/version: '{}'",
            path.display()
        )));
    }
    let body = &raw[20..20 + body_len];
    if crc32(body) != body_crc {
        return Err(HisamError::DataCorruption(format!(
            "collection snapshot CRC32 mismatch: '{}'",
            path.display()
        )));
    }

    let mut pos = 0usize;
    let read_u32 = |pos: &mut usize| -> Result<u32> {
        if *pos + 4 > body.len() {
            return Err(HisamError::DataCorruption("truncated u32".into()));
        }
        let v = u32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        Ok(v)
    };
    let read_u16 = |pos: &mut usize| -> Result<u16> {
        if *pos + 2 > body.len() {
            return Err(HisamError::DataCorruption("truncated u16".into()));
        }
        let v = u16::from_le_bytes(body[*pos..*pos + 2].try_into().unwrap());
        *pos += 2;
        Ok(v)
    };
    let read_u64 = |pos: &mut usize| -> Result<u64> {
        if *pos + 8 > body.len() {
            return Err(HisamError::DataCorruption("truncated u64".into()));
        }
        let v = u64::from_le_bytes(body[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        Ok(v)
    };
    let read_f32 = |pos: &mut usize| -> Result<f32> {
        if *pos + 4 > body.len() {
            return Err(HisamError::DataCorruption("truncated f32".into()));
        }
        let v = f32::from_le_bytes(body[*pos..*pos + 4].try_into().unwrap());
        *pos += 4;
        Ok(v)
    };
    let read_u8 = |pos: &mut usize| -> Result<u8> {
        if *pos >= body.len() {
            return Err(HisamError::DataCorruption("truncated u8".into()));
        }
        let v = body[*pos];
        *pos += 1;
        Ok(v)
    };

    let name = read_str(body, &mut pos)?;
    let dimension = read_u32(&mut pos)? as usize;
    let metric = Metric::from_u16(read_u16(&mut pos)?)?;
    let index_type = IndexType::from_u16(read_u16(&mut pos)?)?;
    let quantization = QuantizationType::from_u16(read_u16(&mut pos)?)?;
    let storage_dtype = StorageDType::from_u16(read_u16(&mut pos)?)?;
    let keep_raw_vectors = read_u8(&mut pos)? != 0;
    let wal_sync = WalSyncMode::from_u8(read_u8(&mut pos)?)?;
    let binary_use_mean_threshold = read_u8(&mut pos)? != 0;

    let n_clusters = read_u32(&mut pos)? as usize;
    let nprobe = read_u32(&mut pos)? as usize;
    let pq_m_raw = read_u32(&mut pos)? as usize;
    let pq_centroids = read_u32(&mut pos)? as usize;
    let pq_iter = read_u32(&mut pos)? as usize;
    let ivf_iter = read_u32(&mut pos)? as usize;
    let hnsw_m = read_u32(&mut pos)? as usize;
    let hnsw_ef_construction = read_u32(&mut pos)? as usize;
    let hnsw_ef_search = read_u32(&mut pos)? as usize;
    let binary_rescore_multiplier = read_u32(&mut pos)? as usize;
    let bm25_k1 = read_f32(&mut pos)?;
    let bm25_b = read_f32(&mut pos)?;
    let compaction_threshold = read_f32(&mut pos)?;
    let seed = read_u64(&mut pos)?;
    let epoch = read_u64(&mut pos)?;
    let n = read_u64(&mut pos)? as usize;

    if pos + n > body.len() {
        return Err(HisamError::DataCorruption("truncated deleted mask".into()));
    }
    let deleted_mask: Vec<bool> = body[pos..pos + n].iter().map(|&b| b != 0).collect();
    pos += n;

    let mut ids = Vec::with_capacity(n);
    for _ in 0..n {
        ids.push(read_str(body, &mut pos)?);
    }

    let has_docs = read_u8(&mut pos)? != 0;
    let documents = if has_docs {
        let mut docs = Vec::with_capacity(n);
        for _ in 0..n {
            if read_u8(&mut pos)? == 0 {
                docs.push(None);
            } else {
                docs.push(Some(read_str(body, &mut pos)?));
            }
        }
        docs
    } else {
        vec![None; n]
    };

    let has_metas = read_u8(&mut pos)? != 0;
    let metadatas = if has_metas {
        let mut metas = Vec::with_capacity(n);
        for _ in 0..n {
            metas.push(decode_opt_metadata(body, &mut pos)?);
        }
        metas
    } else {
        vec![None; n]
    };

    let has_sparse = read_u8(&mut pos)? != 0;
    let sparse_vectors = if has_sparse {
        let mut sps = Vec::with_capacity(n);
        for _ in 0..n {
            sps.push(decode_opt_sparse(body, &mut pos)?);
        }
        sps
    } else {
        vec![None; n]
    };

    let config = CollectionConfig {
        dimension,
        metric,
        index_type,
        quantization,
        storage_dtype,
        keep_raw_vectors,
        index_params: IndexParams {
            n_clusters,
            nprobe,
            pq_subvectors: if pq_m_raw == 0 { None } else { Some(pq_m_raw) },
            pq_centroids,
            pq_iter,
            ivf_iter,
            hnsw_m,
            hnsw_ef_construction,
            hnsw_ef_search,
            binary_rescore_multiplier,
            binary_use_mean_threshold,
            bm25_k1,
            bm25_b,
            compaction_threshold,
            wal_sync,
            seed,
        },
    };

    Ok(CollectionSnapshot {
        name,
        config,
        epoch,
        ids,
        documents,
        metadatas,
        sparse_vectors,
        deleted_mask,
    })
}
