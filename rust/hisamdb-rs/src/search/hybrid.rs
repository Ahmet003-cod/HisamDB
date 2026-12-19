use std::collections::{HashMap, HashSet};

use crate::types::SearchResult;

/// Score fusion strategy for Hybrid Search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionMethod {
    /// Reciprocal Rank Fusion (scale-independent, Cormack et al. 2009).
    Rrf { k: usize },
    /// Linear Min-Max normalized weighted sum.
    MinMax,
    /// Sigmoid Z-Score normalized weighted sum.
    ZScore,
}

impl Default for FusionMethod {
    fn default() -> Self {
        FusionMethod::Rrf { k: 60 }
    }
}

/// Reciprocal Rank Fusion over multiple ranked slot lists.
pub fn fuse_rrf(
    ranked_lists: &[Vec<usize>],
    weights: &[f32],
    rrf_k: usize,
    limit: usize,
) -> Vec<(usize, f32)> {
    if ranked_lists.is_empty() || limit == 0 {
        return Vec::new();
    }
    let k_const = rrf_k.max(1) as f32;
    let mut fused: HashMap<usize, f32> = HashMap::new();
    for (rlist, &w) in ranked_lists.iter().zip(weights.iter()) {
        if w <= 0.0 {
            continue;
        }
        for (idx, &slot) in rlist.iter().enumerate() {
            let rank = (idx + 1) as f32;
            *fused.entry(slot).or_insert(0.0) += w / (k_const + rank);
        }
    }
    let mut out: Vec<(usize, f32)> = fused.into_iter().collect();
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(limit);
    out
}

/// Normalize scores to `[0, 1]` using Min-Max scaling.
pub fn normalize_min_max(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &s in scores {
        if s < mn {
            mn = s;
        }
        if s > mx {
            mx = s;
        }
    }
    let span = mx - mn;
    if span <= 1e-12 {
        return scores
            .iter()
            .map(|&x| if x > 0.0 { 1.0 } else { 0.0 })
            .collect();
    }
    scores.iter().map(|&x| (x - mn) / span).collect()
}

/// Normalize scores to `(0, 1)` using `sigmoid((x - mean) / std)`.
pub fn normalize_z_score(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let n = scores.len() as f64;
    let mean = scores.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = scores
        .iter()
        .map(|&x| {
            let d = x as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    if std <= 1e-12 {
        return vec![0.5; scores.len()];
    }
    scores
        .iter()
        .map(|&x| {
            let z = ((x as f64 - mean) / std).clamp(-20.0, 20.0);
            (1.0 / (1.0 + (-z).exp())) as f32
        })
        .collect()
}

/// Weighted Min-Max normalized score fusion.
pub fn fuse_min_max(
    scored_lists: &[Vec<(usize, f32)>],
    weights: &[f32],
    limit: usize,
) -> Vec<(usize, f32)> {
    fuse_normalized(scored_lists, weights, false, limit)
}

/// Weighted Sigmoid Z-Score normalized score fusion.
pub fn fuse_z_score(
    scored_lists: &[Vec<(usize, f32)>],
    weights: &[f32],
    limit: usize,
) -> Vec<(usize, f32)> {
    fuse_normalized(scored_lists, weights, true, limit)
}

fn fuse_normalized(
    scored_lists: &[Vec<(usize, f32)>],
    weights: &[f32],
    use_zscore: bool,
    limit: usize,
) -> Vec<(usize, f32)> {
    if scored_lists.is_empty() || limit == 0 {
        return Vec::new();
    }
    let w_sum: f32 = weights.iter().copied().filter(|&w| w > 0.0).sum();
    if w_sum <= 0.0 {
        return Vec::new();
    }
    let mut fused: HashMap<usize, f32> = HashMap::new();
    for (slist, &w) in scored_lists.iter().zip(weights.iter()) {
        if w <= 0.0 || slist.is_empty() {
            continue;
        }
        let raw_scores: Vec<f32> = slist.iter().map(|&(_, s)| s).collect();
        let normed = if use_zscore {
            normalize_z_score(&raw_scores)
        } else {
            normalize_min_max(&raw_scores)
        };
        let w_eff = w / w_sum;
        for (&(slot, _), ns) in slist.iter().zip(normed.iter()) {
            *fused.entry(slot).or_insert(0.0) += w_eff * ns;
        }
    }
    let mut out: Vec<(usize, f32)> = fused.into_iter().collect();
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out.truncate(limit);
    out
}

/// Split text into overlapping character-aware RAG chunks.
pub fn chunk_text(text: &str, chunk_size: usize, chunk_overlap: usize) -> Vec<String> {
    if text.is_empty() || chunk_size == 0 || chunk_overlap >= chunk_size {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let step = chunk_size - chunk_overlap;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + chunk_size).min(chars.len());
        let piece: String = chars[start..end].iter().collect();
        let trimmed = piece.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
        if end >= chars.len() {
            break;
        }
        start += step;
    }
    out
}

/// Remove results with duplicate normalized document text.
pub fn deduplicate_results(items: Vec<SearchResult>, limit: Option<usize>) -> Vec<SearchResult> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut kept = Vec::new();
    for item in items {
        if let Some(ref doc) = item.document {
            let norm: String = doc
                .to_lowercase()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !seen.insert(norm) {
                continue;
            }
        }
        kept.push(item);
        if let Some(l) = limit {
            if kept.len() >= l {
                break;
            }
        }
    }
    kept
}

/// Keep at most `max_per_group` items sharing the same metadata string value for `group_by`.
pub fn group_results_by_field(
    items: Vec<SearchResult>,
    group_by: &str,
    max_per_group: usize,
    limit: Option<usize>,
) -> Vec<SearchResult> {
    if max_per_group == 0 {
        return Vec::new();
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut kept = Vec::new();
    for item in items {
        if let Some(ref meta) = item.metadata {
            if let Some(val) = meta.get(group_by) {
                let key = format!("{val:?}");
                let entry = counts.entry(key).or_insert(0);
                if *entry >= max_per_group {
                    continue;
                }
                *entry += 1;
            }
        }
        kept.push(item);
        if let Some(l) = limit {
            if kept.len() >= l {
                break;
            }
        }
    }
    kept
}
