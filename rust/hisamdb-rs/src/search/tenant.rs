use crate::collection::Collection;
use crate::error::{HisamError, Result};
use crate::filtering::Filter;
use crate::search::hybrid::FusionMethod;
use crate::types::{Metadata, SearchResult, SparseVector, StoredItem, Value};

pub const TENANT_FIELD: &str = "_tenant_id";

/// Strictly isolated multi-tenant wrapper around a `Collection`.
///
/// Automatically injects `_tenant_id` on writes and scopes every query, lookup,
/// hybrid search, count, and delete to this tenant so cross-tenant leakage or
/// deletion is impossible.
#[derive(Clone)]
pub struct TenantCollection {
    collection: Collection,
    tenant_id: String,
}

impl TenantCollection {
    pub fn new(collection: Collection, tenant_id: impl Into<String>) -> Result<Self> {
        let tid = tenant_id.into();
        if tid.trim().is_empty() {
            return Err(HisamError::InvalidConfig(
                "tenant_id must be non-empty".into(),
            ));
        }
        Ok(Self {
            collection,
            tenant_id: tid,
        })
    }

    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    fn scope_filter(&self, filter: Option<&Filter>) -> Filter {
        let tenant_eq = Filter::eq(TENANT_FIELD, Value::String(self.tenant_id.clone()));
        match filter {
            Some(f) => Filter::and(vec![tenant_eq, f.clone()]),
            None => tenant_eq,
        }
    }

    fn tag_meta(&self, meta: Option<Metadata>) -> Metadata {
        let mut m = meta.unwrap_or_default();
        m.insert(TENANT_FIELD.to_owned(), Value::String(self.tenant_id.clone()));
        m
    }

    pub fn add(
        &self,
        id: impl Into<String>,
        vector: &[f32],
        document: Option<String>,
        metadata: Option<Metadata>,
        sparse: Option<SparseVector>,
    ) -> Result<()> {
        self.collection
            .add(id, vector, document, Some(self.tag_meta(metadata)), sparse)
    }

    pub fn search(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        let scoped = self.scope_filter(filter);
        self.collection.search_with_filter(query, limit, Some(&scoped))
    }

    pub fn hybrid_search(
        &self,
        query_vector: Option<&[f32]>,
        query_text: Option<&str>,
        query_sparse: Option<&SparseVector>,
        limit: usize,
        alpha: f32,
        beta: f32,
        fusion: FusionMethod,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        let scoped = self.scope_filter(filter);
        self.collection.hybrid_search(
            query_vector,
            query_text,
            query_sparse,
            limit,
            alpha,
            beta,
            fusion,
            Some(&scoped),
        )
    }

    pub fn get(&self, ids: &[&str]) -> Result<Vec<StoredItem>> {
        let all = self.collection.get(ids)?;
        Ok(all
            .into_iter()
            .filter(|item| {
                item.metadata
                    .as_ref()
                    .and_then(|m| m.get(TENANT_FIELD))
                    .and_then(|v| v.as_str())
                    == Some(self.tenant_id.as_str())
            })
            .collect())
    }

    pub fn delete(&self, ids: &[&str]) -> Result<usize> {
        let owned: Vec<String> = self.get(ids)?.into_iter().map(|i| i.id).collect();
        if owned.is_empty() {
            return Ok(0);
        }
        let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        self.collection.delete(&refs)
    }

    pub fn count(&self) -> Result<usize> {
        let scoped = self.scope_filter(None);
        self.collection.count_where(&scoped)
    }
}
