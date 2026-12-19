use std::fmt;
use std::io;

/// Unified error type for HisamDB Native Rust Edition.
#[derive(Debug)]
pub enum HisamError {
    DimensionMismatch { expected: usize, got: usize },
    InvalidVector(String),
    InvalidMetric(String),
    InvalidConfig(String),
    InvalidFilter(String),
    CollectionNotFound(String),
    CollectionAlreadyExists(String),
    NotTrained(String),
    DataCorruption(String),
    Io(io::Error),
}

impl fmt::Display for HisamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HisamError::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            HisamError::InvalidVector(msg) => write!(f, "invalid vector: {msg}"),
            HisamError::InvalidMetric(msg) => write!(f, "invalid metric: {msg}"),
            HisamError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            HisamError::InvalidFilter(msg) => write!(f, "invalid filter: {msg}"),
            HisamError::CollectionNotFound(name) => write!(f, "collection not found: '{name}'"),
            HisamError::CollectionAlreadyExists(name) => {
                write!(f, "collection already exists: '{name}'")
            }
            HisamError::NotTrained(msg) => write!(f, "index or quantizer not trained: {msg}"),
            HisamError::DataCorruption(msg) => write!(f, "data corruption detected: {msg}"),
            HisamError::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for HisamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HisamError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for HisamError {
    fn from(err: io::Error) -> Self {
        HisamError::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, HisamError>;
