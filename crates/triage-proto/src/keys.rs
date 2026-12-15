//! Validated identifier newtypes, rule patterns, and SHA-256 digests.

use std::fmt::{self, Write as _};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};

/// Validation error returned when parsing or constructing a typed key.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid {kind}: {reason}")]
pub struct KeyError {
    pub kind: &'static str,
    pub reason: String,
}

impl KeyError {
    fn new(kind: &'static str, reason: impl Into<String>) -> Self {
        Self {
            kind,
            reason: reason.into(),
        }
    }
}

const fn is_lower_or_digit(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

const fn validate_dot_separated(s: &str, require_dot: bool) -> bool {
    let mut bytes = s.as_bytes();
    let mut dots: usize = 0;
    let mut at_start = true;
    while let [byte, rest @ ..] = bytes {
        if *byte == b'.' {
            if at_start {
                return false;
            }
            dots += 1;
            at_start = true;
        } else if at_start {
            if !is_lower_or_digit(*byte) {
                return false;
            }
            at_start = false;
        } else if !is_lower_or_digit(*byte) && *byte != b'-' && *byte != b'_' {
            return false;
        }
        bytes = rest;
    }
    !at_start && (!require_dot || dots >= 1)
}

/// Validates a single lowercase identifier segment: `[a-z0-9][a-z0-9_-]*`.
#[must_use]
pub const fn validate_static_segment(s: &str) -> bool {
    let [first, rest @ ..] = s.as_bytes() else {
        return false;
    };
    if !is_lower_or_digit(*first) {
        return false;
    }
    let mut bytes = rest;
    while let [byte, tail @ ..] = bytes {
        if !is_lower_or_digit(*byte) && *byte != b'-' && *byte != b'_' {
            return false;
        }
        bytes = tail;
    }
    true
}

/// Validates a [`PluginId`] in `org.name` format.
#[must_use]
pub const fn validate_static_plugin_id(s: &str) -> bool {
    validate_dot_separated(s, true)
}

/// Validates a [`SchemaId`] in dotted lowercase format.
#[must_use]
pub const fn validate_static_schema_id(s: &str) -> bool {
    validate_dot_separated(s, true)
}

/// Validates an artifact or rule member name: `[a-z0-9][a-z0-9._-]*`.
#[must_use]
pub const fn validate_static_member_segment(s: &str) -> bool {
    validate_dot_separated(s, false)
}

fn is_ascii_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_graphic())
}

fn is_subject_key(s: &str) -> bool {
    s.split_once(':')
        .is_some_and(|(sys, id)| validate_static_segment(sys) && is_ascii_token(id))
}

fn is_plugin_version(s: &str) -> bool {
    is_ascii_token(s) && !s.contains('/')
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn split_namespaced<'a>(kind: &'static str, raw: &'a str) -> Result<(&'a str, &'a str), KeyError> {
    let Some((plugin, name)) = raw.split_once('/') else {
        return Err(KeyError::new(
            kind,
            "expected '<pluginId>/<name>' with exactly one '/'",
        ));
    };
    if name.contains('/') {
        return Err(KeyError::new(kind, "contains more than one '/'"));
    }
    if !validate_static_plugin_id(plugin) {
        return Err(KeyError::new(
            kind,
            format!("invalid plugin prefix '{plugin}'"),
        ));
    }
    if !validate_static_member_segment(name) {
        return Err(KeyError::new(
            kind,
            format!("invalid member suffix '{name}'"),
        ));
    }
    Ok((plugin, name))
}

fn encode_hex(digest: &[u8]) -> String {
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    encode_hex(&Sha256::digest(data))
}

pub(crate) fn sha256_parts(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(len.to_le_bytes());
        hasher.update(part);
    }
    encode_hex(&hasher.finalize())
}

macro_rules! impl_key_traits {
    ($name:ident) => {
        impl $name {
            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(&self.0)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Self::parse(String::deserialize(d)?).map_err(serde::de::Error::custom)
            }
        }
    };
}

macro_rules! validated_key {
    ($(#[$meta:meta])* $name:ident, $check:expr, $msg:literal) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(String);
        impl_key_traits!($name);
        impl $name {
            /// Parses and validates a key value.
            ///
            /// # Errors
            ///
            /// Returns [`KeyError`] if `raw` violates key format rules.
            pub fn parse(raw: impl Into<String>) -> Result<Self, KeyError> {
                let s = raw.into();
                if !$check(&s) {
                    return Err(KeyError::new(stringify!($name), $msg));
                }
                Ok(Self(s))
            }
        }
    };
}

macro_rules! namespaced_key {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(String);
        impl_key_traits!($name);
        impl $name {
            /// Parses a `<pluginId>/<member>` key.
            ///
            /// # Errors
            ///
            /// Returns [`KeyError`] if `raw` lacks a valid plugin prefix or member suffix.
            pub fn parse(raw: impl Into<String>) -> Result<Self, KeyError> {
                let s = raw.into();
                let _ = split_namespaced(stringify!($name), &s)?;
                Ok(Self(s))
            }

            /// Constructs a key under `plugin` with member `member`.
            ///
            /// # Errors
            ///
            /// Returns [`KeyError`] if `member` is invalid.
            pub fn from_parts(plugin: &PluginId, member: &str) -> Result<Self, KeyError> {
                if !validate_static_member_segment(member) {
                    return Err(KeyError::new(stringify!($name), format!("invalid member '{member}'")));
                }
                Ok(Self(format!("{}/{member}", plugin.as_str())))
            }

            /// Constructs a key from static plugin and member literals.
            ///
            /// # Errors
            ///
            /// Returns [`KeyError`] if either literal fails validation.
            pub fn new_static(plugin: &'static str, member: &'static str) -> Result<Self, KeyError> {
                Self::from_parts(&PluginId::parse(plugin)?, member)
            }

            #[must_use]
            pub fn plugin_prefix(&self) -> &str {
                self.0.split_once('/').map_or("", |(p, _)| p)
            }

            #[must_use]
            pub fn plugin_id(&self) -> PluginId {
                PluginId(self.plugin_prefix().to_owned())
            }

            #[must_use]
            pub fn member_name(&self) -> &str {
                self.0.split_once('/').map_or("", |(_, n)| n)
            }
        }
    };
}

validated_key!(
    /// Namespaced identifier for a reviewed subject (`<system>:<subject-id>`).
    SubjectKey,
    is_subject_key,
    "expected '<system>:<subject-id>'"
);
validated_key!(
    /// Non-empty ASCII identifier for a specific revision of a subject.
    RevisionKey,
    is_ascii_token,
    "must be non-empty ASCII graphic characters"
);
validated_key!(
    /// Unique identifier for a single review run.
    RunId,
    is_ascii_token,
    "must be non-empty ASCII graphic characters"
);
validated_key!(
    /// Dotted lowercase plugin identifier (`<org>.<name>`).
    PluginId,
    validate_static_plugin_id,
    "must match '<org>.<name>' lowercase dotted format"
);
validated_key!(
    /// Non-empty ASCII plugin version string (forbids `/`).
    PluginVersion,
    is_plugin_version,
    "must be non-empty ASCII without '/'"
);
validated_key!(
    /// Dotted lowercase schema identifier (for example, `triage.diff.hunks.v1`).
    SchemaId,
    validate_static_schema_id,
    "must be lowercase dotted schema id"
);
validated_key!(
    /// SHA-256 hex digest of a canonical [`crate::domain::Policy`] encoding.
    PolicyHash,
    is_sha256_hex,
    "must be a 64-char lowercase hex SHA-256 digest"
);
validated_key!(
    /// Stable 64-character SHA-256 fingerprint used to deduplicate findings across runs.
    Fingerprint,
    is_sha256_hex,
    "must be a 64-char lowercase hex SHA-256 digest"
);
validated_key!(
    /// Deterministic SHA-256 cache key for a single Gather plugin execution.
    CacheKey,
    is_sha256_hex,
    "must be a 64-char lowercase hex SHA-256 digest"
);
validated_key!(
    /// SHA-256 hex digest of an arbitrary byte slice.
    ContentHash,
    is_sha256_hex,
    "must be a 64-char lowercase hex SHA-256 digest"
);

namespaced_key!(
    /// Plugin-namespaced artifact key (`<pluginId>/<name>`).
    ArtifactKey
);
namespaced_key!(
    /// Plugin-namespaced rule identifier (`<pluginId>/<rule>`).
    RuleId
);

impl RuleId {
    #[must_use]
    pub fn rule_name(&self) -> &str {
        self.member_name()
    }
}

/// Policy selector targeting either one exact rule or all rules in a plugin namespace.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RulePattern {
    Exact(RuleId),
    PluginWildcard(PluginId),
}

impl RulePattern {
    /// Parses either `<pluginId>/*` or an exact `<pluginId>/<rule>`.
    ///
    /// # Errors
    ///
    /// Returns [`KeyError`] if `raw` is neither a valid wildcard nor a valid [`RuleId`].
    pub fn parse(raw: &str) -> Result<Self, KeyError> {
        if let Some(prefix) = raw.strip_suffix("/*") {
            if prefix.contains('/') {
                return Err(KeyError::new(
                    "RulePattern",
                    "wildcard cannot contain '/' before '/*'",
                ));
            }
            return Ok(Self::PluginWildcard(PluginId::parse(prefix)?));
        }
        Ok(Self::Exact(RuleId::parse(raw)?))
    }

    #[must_use]
    pub fn matches(&self, rule_id: &RuleId) -> bool {
        match self {
            Self::Exact(exact) => exact == rule_id,
            Self::PluginWildcard(plugin) => rule_id.plugin_prefix() == plugin.as_str(),
        }
    }
}

impl fmt::Display for RulePattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(rule_id) => write!(f, "{rule_id}"),
            Self::PluginWildcard(plugin_id) => write!(f, "{plugin_id}/*"),
        }
    }
}

impl Serialize for RulePattern {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for RulePattern {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Self::parse(&String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}

impl PolicyHash {
    #[must_use]
    pub fn from_canonical_bytes(bytes: &[u8]) -> Self {
        Self(sha256_hex(bytes))
    }
}

impl Fingerprint {
    /// Collision-free derivation using length-prefixed SHA-256 hashing.
    #[must_use]
    pub fn derive(rule_id: &RuleId, scope: &str, location: &str) -> Self {
        Self(sha256_parts(&[
            b"fp:v2",
            rule_id.as_str().as_bytes(),
            scope.as_bytes(),
            location.as_bytes(),
        ]))
    }
}

impl CacheKey {
    /// Input-aware, length-prefixed cache key derivation for Gather plugins.
    #[must_use]
    pub fn derive_gather(
        subject: &SubjectKey,
        revision: &RevisionKey,
        plugin_id: &PluginId,
        plugin_version: &PluginVersion,
        policy_hash: &PolicyHash,
        input_hash: &ContentHash,
    ) -> Self {
        Self(sha256_parts(&[
            b"cache:gather:v2",
            subject.as_str().as_bytes(),
            revision.as_str().as_bytes(),
            plugin_id.as_str().as_bytes(),
            plugin_version.as_str().as_bytes(),
            policy_hash.as_str().as_bytes(),
            input_hash.as_str().as_bytes(),
        ]))
    }
}

impl ContentHash {
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(sha256_hex(bytes))
    }

    /// Computes a collision-free length-prefixed SHA-256 digest over ordered byte slices.
    #[must_use]
    pub fn from_parts(parts: &[&[u8]]) -> Self {
        Self(sha256_parts(parts))
    }
}
