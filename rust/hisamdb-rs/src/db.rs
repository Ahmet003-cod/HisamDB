use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::collection::Collection;
use crate::error::{HisamError, Result};
use crate::search::TenantCollection;
use crate::types::CollectionConfig;

/// Embedded, zero-dependency, GIL-free HisamDB database handle managing collections.
pub struct HisamDB {
    path: Option<PathBuf>,
    collections: RwLock<HashMap<String, Collection>>,
}

impl HisamDB {
    /// Create an ephemeral in-memory database.
    pub fn in_memory() -> Self {
        Self {
            path: None,
            collections: RwLock::new(HashMap::new()),
        }
    }

    /// Open (or create) a persistent database directory.
    /// Existing `.hdbcol` collections are discovered and loaded lazily or on demand.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let p = path.into();
        fs::create_dir_all(&p)?;
        let mut collections = HashMap::new();
        for entry in fs::read_dir(&p)? {
            let entry = entry?;
            let fpath = entry.path();
            if fpath.extension().and_then(|s| s.to_str()) == Some("hdbcol") {
                if let Some(stem) = fpath.file_stem().and_then(|s| s.to_str()) {
                    let col = Collection::open_existing(stem, &p)?;
                    collections.insert(stem.to_owned(), col);
                }
            }
        }
        Ok(Self {
            path: Some(p),
            collections: RwLock::new(collections),
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn create_collection(
        &self,
        name: impl Into<String>,
        config: CollectionConfig,
    ) -> Result<Collection> {
        let name = name.into();
        validate_collection_name(&name)?;
        let mut map = self.collections.write().unwrap();
        if map.contains_key(&name) {
            return Err(HisamError::CollectionAlreadyExists(name));
        }
        let col = match self.path {
            Some(ref p) => Collection::open_or_create(&name, p, config)?,
            None => Collection::in_memory(&name, config)?,
        };
        map.insert(name, col.clone());
        Ok(col)
    }

    pub fn get_collection(&self, name: &str) -> Result<Collection> {
        let map = self.collections.read().unwrap();
        map.get(name)
            .cloned()
            .ok_or_else(|| HisamError::CollectionNotFound(name.to_owned()))
    }

    pub fn get_or_create_collection(
        &self,
        name: impl Into<String>,
        config: CollectionConfig,
    ) -> Result<Collection> {
        let name = name.into();
        if let Ok(c) = self.get_collection(&name) {
            return Ok(c);
        }
        self.create_collection(name, config)
    }

    pub fn tenant_collection(
        &self,
        collection_name: &str,
        tenant_id: impl Into<String>,
    ) -> Result<TenantCollection> {
        let col = self.get_collection(collection_name)?;
        TenantCollection::new(col, tenant_id)
    }

    pub fn list_collections(&self) -> Vec<String> {
        let mut names: Vec<String> = self.collections.read().unwrap().keys().cloned().collect();
        names.sort();
        names
    }

    pub fn delete_collection(&self, name: &str) -> Result<()> {
        let mut map = self.collections.write().unwrap();
        if map.remove(name).is_none() {
            return Err(HisamError::CollectionNotFound(name.to_owned()));
        }
        if let Some(ref p) = self.path {
            for ext in [
                ".hdbcol",
                ".hdbvec",
                ".hdbwal",
                ".hdbivf",
                ".hdbivfpq",
                ".hdbhnsw",
                ".hdbdisk",
                ".hdbdisk.meta",
            ] {
                let fp = p.join(format!("{name}{ext}"));
                if fp.exists() {
                    let _ = fs::remove_file(fp);
                }
            }
        }
        Ok(())
    }

    pub fn flush_all(&self) -> Result<()> {
        let cols: Vec<Collection> = self.collections.read().unwrap().values().cloned().collect();
        for c in cols {
            c.save()?;
        }
        Ok(())
    }
}

fn validate_collection_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(HisamError::InvalidConfig(format!(
            "invalid collection name '{name}' (use 1..=128 ASCII letters, digits, '_', '-')"
        )));
    }
    Ok(())
}
