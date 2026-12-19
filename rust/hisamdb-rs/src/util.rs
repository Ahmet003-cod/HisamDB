use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{HisamError, Result};

/// Standard IEEE 802.3 CRC32 lookup table (polynomial 0xEDB88320, identical to zlib.crc32).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Compute IEEE 802.3 CRC32 checksum of `data`.
#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Incrementally update an IEEE 802.3 CRC32 checksum.
#[inline]
pub fn crc32_update(seed: u32, data: &[u8]) -> u32 {
    let mut crc = !seed;
    for &b in data {
        let idx = ((crc ^ b as u32) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

/// Deterministic fast PRNG (`Xoshiro256**` seeded via `SplitMix64`).
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut next = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn gen_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }

    /// Uniform f64 in `[0.0, 1.0)`.
    #[inline]
    pub fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Sample `count` unique indices from `0..total` without replacement.
    pub fn sample_indices_without_replacement(&mut self, total: usize, count: usize) -> Vec<usize> {
        if count >= total {
            return (0..total).collect();
        }
        if count * 4 >= total {
            let mut idx: Vec<usize> = (0..total).collect();
            for i in 0..count {
                let j = i + self.gen_usize(total - i);
                idx.swap(i, j);
            }
            idx.truncate(count);
            idx
        } else {
            use std::collections::HashSet;
            let mut seen = HashSet::with_capacity(count);
            let mut out = Vec::with_capacity(count);
            while out.len() < count {
                let x = self.gen_usize(total);
                if seen.insert(x) {
                    out.push(x);
                }
            }
            out
        }
    }
}

/// Convert IEEE 754 `f32` to binary16 (`u16`), handling normal, subnormal, zero, Inf, and NaN.
#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7C00 | ((frac >> 13) as u16).max(1);
    }

    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign; // Underflow -> signed zero
        }
        // Subnormal
        let mant = frac | 0x0080_0000;
        let shift = (14 - unbiased) as u32;
        let round = (mant >> (shift - 1)) & 1;
        return sign | ((mant >> shift) + round) as u16;
    }

    // Normal: round to nearest even
    let h_exp = (unbiased as u16) << 10;
    let h_frac = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    let mut res = sign | h_exp | h_frac;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        res = res.wrapping_add(1);
    }
    res
}

/// Convert IEEE 754 binary16 (`u16`) to `f32`, handling normal, subnormal, zero, Inf, and NaN.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal -> normalize
        let mut f = frac;
        let mut e = 127 - 15 + 1;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 0x1F {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits(sign | (f_exp << 23) | (frac << 13))
}

/// Total-ordered `f32` wrapper for `BinaryHeap`.
#[derive(Debug, Clone, Copy)]
pub struct OrdF32(pub f32);

impl PartialEq for OrdF32 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrdF32 {}

impl PartialOrd for OrdF32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF32 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Return the `k` smallest `(index, value)` pairs sorted ascending by value in `O(N + k log k)`.
pub fn top_k_min(dists: &[f32], k: usize) -> Vec<(usize, f32)> {
    if k == 0 || dists.is_empty() {
        return Vec::new();
    }
    let mut pairs: Vec<(usize, f32)> = dists.iter().copied().enumerate().collect();
    top_k_min_pairs(&mut pairs, k);
    pairs
}

/// In-place selection of the `k` smallest `(index, distance)` entries sorted ascending by distance.
pub fn top_k_min_pairs(pairs: &mut Vec<(usize, f32)>, k: usize) {
    if k == 0 || pairs.is_empty() {
        pairs.clear();
        return;
    }
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
}

/// Validate a vector has `expected_dim` finite elements.
#[inline]
pub fn validate_vector(v: &[f32], expected_dim: usize) -> Result<()> {
    if v.is_empty() {
        return Err(HisamError::InvalidVector("vector cannot be empty".into()));
    }
    if v.len() != expected_dim {
        return Err(HisamError::DimensionMismatch {
            expected: expected_dim,
            got: v.len(),
        });
    }
    for &x in v {
        if !x.is_finite() {
            return Err(HisamError::InvalidVector(
                "vector cannot contain NaN or Inf values".into(),
            ));
        }
    }
    Ok(())
}

/// Atomically write `data` to `path` via temp file + `sync_all` + rename.
pub fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".into());
    let tmp_name = format!("{file_name}.tmp.{pid}.{nanos}");
    let tmp_path = match path.parent() {
        Some(parent) => parent.join(tmp_name),
        None => Path::new(&tmp_name).to_path_buf(),
    };

    let res = (|| -> Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        // On Windows `fs::rename` replaces existing target atomically since Rust 1.x stdlib (MoveFileExW).
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// Lock-free positional read (safe across concurrent threads sharing `&File`).
pub fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during seek_read",
                ));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during read_at",
                ));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (file, offset, buf);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional read unsupported on this platform",
        ))
    }
}

/// Return current OS process Resident Set Size (Working Set on Windows) in bytes.
pub fn current_rss_bytes() -> u64 {
    query_process_memory().0
}

/// Return peak OS process Resident Set Size (Peak Working Set on Windows) in bytes.
pub fn peak_rss_bytes() -> u64 {
    query_process_memory().1
}

#[cfg(windows)]
fn query_process_memory() -> (u64, u64) {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    unsafe {
        let mut counters = std::mem::zeroed::<ProcessMemoryCounters>();
        let sz = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        counters.cb = sz;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, sz) != 0 {
            (
                counters.working_set_size as u64,
                counters.peak_working_set_size as u64,
            )
        } else {
            (0, 0)
        }
    }
}

#[cfg(target_os = "linux")]
fn query_process_memory() -> (u64, u64) {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return (0, 0);
    };
    let mut rss = 0u64;
    let mut hwm = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                rss = kb * 1024;
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                hwm = kb * 1024;
            }
        }
    }
    (rss, hwm)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn query_process_memory() -> (u64, u64) {
    (0, 0)
}
