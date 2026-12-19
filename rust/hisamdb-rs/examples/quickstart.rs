use hisamdb::{
    metadata_from_pairs, CollectionConfig, Filter, FusionMethod, HisamDB, IndexParams, IndexType,
    Metric, SimdCapabilities, Value,
};

fn main() -> hisamdb::Result<()> {
    let caps = SimdCapabilities::detect();
    println!("HisamDB Native Rust Edition v1.2.0 | SIMD: {}", caps.summary());

    let db = HisamDB::in_memory();

    // 1. Pure-Rust HNSW + Turkish Hybrid RAG (Dense + BM25 + RRF)
    let mut params = IndexParams::default();
    params.hnsw_m = 16;
    params.hnsw_ef_construction = 64;
    params.hnsw_ef_search = 32;

    let col = db.create_collection(
        "knowledge_base",
        CollectionConfig::new(4, Metric::Cosine)
            .with_index(IndexType::Hnsw)
            .with_params(params),
    )?;

    col.add(
        "doc1",
        &[0.95, 0.10, 0.05, 0.00],
        Some("İstanbul veri merkezi HNSW vektör veritabanı kurulum rehberi.".into()),
        Some(metadata_from_pairs([
            ("category", Value::from("ops")),
            ("year", Value::from(2026)),
        ])),
        None,
    )?;
    col.add(
        "doc2",
        &[0.45, 0.88, 0.05, 0.00],
        Some("Sunucu bağlantı hatası ERR-9042 için WAL kurtarma prosedürü.".into()),
        Some(metadata_from_pairs([
            ("category", Value::from("ops")),
            ("year", Value::from(2026)),
        ])),
        None,
    )?;
    col.add(
        "doc3",
        &[0.10, 0.15, 0.96, 0.00],
        Some("Iğdır lojistik sevkiyat ve yedekleme raporu.".into()),
        Some(metadata_from_pairs([
            ("category", Value::from("logistics")),
            ("year", Value::from(2025)),
        ])),
        None,
    )?;
    col.rebuild_index()?;

    // Hybrid search with metadata filter
    let filter = Filter::gte("year", 2026);
    let hits = col.hybrid_search(
        Some(&[0.80, 0.50, 0.05, 0.00]),
        Some("ERR-9042 istanbul WAL"),
        None,
        2,
        0.5,
        0.5,
        FusionMethod::Rrf { k: 60 },
        Some(&filter),
    )?;
    println!("\n[Hybrid Search Results]");
    for h in &hits {
        println!(
            "  {} | score={:.4} | {}",
            h.id,
            h.score,
            h.document.as_deref().unwrap_or("")
        );
    }

    // 2. GIL-free parallel batch search
    let q0 = [0.95f32, 0.10, 0.05, 0.0];
    let q1 = [0.10f32, 0.15, 0.96, 0.0];
    let batch = col.batch_search(&[&q0, &q1], 1, None, 2)?;
    println!("\n[Parallel Batch Search]");
    for (i, res) in batch.iter().enumerate() {
        println!("  query[{i}] -> {} (score={:.4})", res[0].id, res[0].score);
    }

    // 3. Multi-tenant strict isolation
    let saas = db.create_collection("saas", CollectionConfig::new(4, Metric::Cosine))?;
    let acme = db.tenant_collection("saas", "acme_corp")?;
    let beta = db.tenant_collection("saas", "beta_ltd")?;
    acme.add("a1", &[1.0, 0.0, 0.0, 0.0], Some("ACME gizli veri".into()), None, None)?;
    beta.add("b1", &[1.0, 0.0, 0.0, 0.0], Some("Beta gizli veri".into()), None, None)?;
    let blocked = beta.delete(&["a1"])?;
    println!(
        "\n[Multi-Tenant Isolation] beta tried deleting acme's doc -> deleted={blocked}, acme_count={}",
        acme.count()?
    );
    let _ = saas;

    // 4. Tombstone delete
    let removed = col.delete(&["doc3"])?;
    println!(
        "\n[Tombstone Delete] removed={removed}, alive_count={}, deleted_slots={}",
        col.count(),
        col.stats().deleted_count
    );

    Ok(())
}
