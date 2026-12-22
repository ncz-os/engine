#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use std::sync::Arc;

use hanzo_ml::{Device, Result};
use indexmap::IndexMap;
use itertools::Itertools;
use tracing::info;

use crate::{
    disk_kv_cache::{key_for_bytes, DiskKvCache, KvcHeader, SaveReason},
    kv_cache::{ByteReader, RecurrentStateSnapshot, RestoreLimits},
    paged_attention::block_hash::BlockHash,
    pipeline::KvCache,
    sequence::Sequence,
};

/// A cached sequence's tokens and the cache salt of the request that produced them.
#[derive(PartialEq, Eq, Debug, Hash)]
struct Tokens {
    salt: Option<String>,
    toks: Vec<u32>,
}

impl Tokens {
    fn new(salt: Option<&str>, toks: &[u32]) -> Self {
        Self {
            salt: salt.map(str::to_owned),
            toks: toks.to_vec(),
        }
    }

    /// Returns the length of the common prefix shared with `other`; none across salts.
    fn shared_prefix_len(&self, other: &Self) -> usize {
        if self.salt != other.salt {
            return 0;
        }
        self.toks
            .iter()
            .zip(other.toks.iter())
            .take_while(|(a, b)| a == b)
            .count()
    }
}

impl From<Vec<u32>> for Tokens {
    fn from(toks: Vec<u32>) -> Self {
        Self { salt: None, toks }
    }
}

#[derive(Clone)]
pub(crate) struct CacheElement {
    cache: Vec<Option<KvCache>>,
    /// Recurrent state snapshots for hybrid models (one per recurrent layer)
    recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
    audio_hashes: Option<Vec<u64>>,
    image_hashes: Option<Vec<u64>>,
    video_hashes: Option<Vec<u64>>,
}

impl CacheElement {
    /// The longest prefix of a `shared`-token match this element can serve. Attention KV rewinds
    /// to any length. Recurrent state does not rewind at all, so an element that carries it
    /// serves the tokens its snapshots consumed, provided the match reaches that far.
    fn servable_len(&self, shared: usize) -> usize {
        let Some(snapshots) = &self.recurrent_snapshots else {
            return shared;
        };
        let Some(consumed) = snapshots.first().map(|snapshot| snapshot.seqlen_offset) else {
            return shared;
        };
        if consumed == 0 {
            return 0;
        }
        // Inactive higher-pass loop banks (`p >= active_passes`) stay at offset 0 while active
        // banks advance uniformly to `consumed`; `cache_salt` isolates pass counts.
        let uniform = snapshots
            .iter()
            .all(|snapshot| snapshot.seqlen_offset == consumed || snapshot.seqlen_offset == 0);
        if uniform && consumed <= shared {
            consumed
        } else {
            0
        }
    }

    fn can_rewind_to(&self, len: usize) -> bool {
        let mut has_layers = false;
        let mut any_active = false;
        for layer in self.cache.iter().flatten() {
            has_layers = true;
            if layer.current_seq_len() == 0 {
                continue;
            }
            any_active = true;
            if layer.try_set_len(len).is_err() {
                return false;
            }
        }
        !has_layers || any_active || len == 0
    }

    /// Serialize a whole prefix — every layer in order, recurrent-state snapshots,
    /// and modality hashes — into a self-describing byte buffer for the disk spill
    /// store. Each layer reuses [`KvCache::to_payload`]; GPU tensors are copied to
    /// host as part of that per-layer safetensors encode. This is the inverse of
    /// [`Self::from_bytes`].
    fn to_bytes(&self, fingerprint: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.push(PREFIX_PAYLOAD_VERSION);
        out.extend_from_slice(&fingerprint.to_le_bytes());

        out.extend_from_slice(&(self.cache.len() as u32).to_le_bytes());
        for layer in &self.cache {
            match layer {
                Some(kv) => {
                    out.push(1u8);
                    let payload = kv.to_payload()?;
                    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
                    out.extend_from_slice(&payload);
                }
                None => out.push(0u8),
            }
        }

        match &self.recurrent_snapshots {
            Some(snaps) => {
                out.push(1u8);
                out.extend_from_slice(&(snaps.len() as u32).to_le_bytes());
                for snap in snaps {
                    write_recurrent_snapshot(&mut out, snap)?;
                }
            }
            None => out.push(0u8),
        }

        write_hashes(&mut out, self.image_hashes.as_deref());
        write_hashes(&mut out, self.audio_hashes.as_deref());
        write_hashes(&mut out, self.video_hashes.as_deref());

        Ok(out)
    }

    /// Reconstruct a prefix from [`Self::to_bytes`], materializing every tensor on
    /// `device`. A trust boundary: the model fingerprint must match `limits`, every
    /// count/dimension is bounded by `limits` before any allocation, and
    /// malformed/truncated/foreign input returns an error rather than panicking or
    /// over-allocating.
    fn from_bytes(bytes: &[u8], device: &Device, limits: &RestoreLimits) -> Result<Self> {
        let mut r = ByteReader::new(bytes);
        let version = r.read_u8()?;
        if version != PREFIX_PAYLOAD_VERSION {
            hanzo_ml::bail!("prefix payload: unsupported version {version}");
        }
        let fingerprint = r.read_u64()?;
        if fingerprint != limits.fingerprint {
            hanzo_ml::bail!(
                "prefix payload: model fingerprint mismatch (got {fingerprint:#018x}, \
                 expected {:#018x}) — refusing cross-model KV",
                limits.fingerprint
            );
        }

        let n_layers = usize_from_u64(u64::from(r.read_u32()?))?;
        if n_layers > limits.max_layers {
            hanzo_ml::bail!(
                "prefix payload: n_layers {n_layers} exceeds model layers {}",
                limits.max_layers
            );
        }
        let mut cache = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match r.read_u8()? {
                0 => cache.push(None),
                1 => {
                    let len = usize_from_u64(r.read_u64()?)?;
                    if len as u64 > limits.max_payload_bytes {
                        hanzo_ml::bail!(
                            "prefix payload: layer length {len} exceeds budget {}",
                            limits.max_payload_bytes
                        );
                    }
                    let payload = r.read_bytes(len)?;
                    cache.push(Some(KvCache::from_payload(payload, device, limits)?));
                }
                other => hanzo_ml::bail!("prefix payload: bad layer flag {other}"),
            }
        }

        let recurrent_snapshots = match r.read_u8()? {
            0 => None,
            1 => {
                let n = usize_from_u64(u64::from(r.read_u32()?))?;
                // At most one recurrent snapshot per layer.
                if n > limits.max_layers {
                    hanzo_ml::bail!(
                        "prefix payload: recurrent count {n} exceeds model layers {}",
                        limits.max_layers
                    );
                }
                let mut snaps = Vec::with_capacity(n);
                for _ in 0..n {
                    snaps.push(read_recurrent_snapshot(&mut r, device, limits)?);
                }
                Some(snaps)
            }
            other => hanzo_ml::bail!("prefix payload: bad recurrent flag {other}"),
        };

        let image_hashes = read_hashes(&mut r, limits)?;
        let audio_hashes = read_hashes(&mut r, limits)?;
        let video_hashes = read_hashes(&mut r, limits)?;

        Ok(Self {
            cache,
            recurrent_snapshots,
            image_hashes,
            audio_hashes,
            video_hashes,
        })
    }
}

/// Isolation scope for paged recurrent-prefix snapshots.
///
/// A cached recurrent snapshot is only reusable when every isolation boundary matches:
/// - `model_fingerprint`: model identity, layer count, max context, head dims, activation dtype
/// - `quantization`: weight quantization and paged KV cache dtype
/// - `adapter`: active LoRA / adapter scope, if any
/// - `cache_salt`: tenant / session isolation salt (defense-in-depth alongside `BlockHash` salt)
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct RecurrentPrefixScope {
    pub model_fingerprint: u64,
    pub quantization: Option<String>,
    pub adapter: Option<String>,
    pub cache_salt: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PagedRecurrentKey {
    scope: RecurrentPrefixScope,
    block_hashes: Vec<BlockHash>,
}

pub struct PrefixCacheManagerV2 {
    caches: IndexMap<Tokens, CacheElement>,
    paged_recurrent_caches: IndexMap<PagedRecurrentKey, Arc<Vec<RecurrentStateSnapshot>>>,
    n_on_device: usize,
    no_prefix_cache: bool,
    has_paged_attention: bool,
    /// When true, paged recurrent prefix snapshots are demoted to Host CPU RAM on insert and
    /// shared zero-copy via `Arc` across concurrent users (`0` GPU VRAM held by cached prefixes).
    host_tier_recurrent_prefixes: bool,
    /// Optional disk-backed spill store. When present, on-device prefixes are
    /// written here on eviction instead of being dropped, and can be restored
    /// later (including across process restarts).
    disk: Option<DiskSpill>,
    /// Sequences stored since start.
    stores: u64,
    /// Sequences evicted since start (dropped or spilled to disk).
    evicted: u64,
}

/// A disk-backed KV spill store bundled with the live-model limits/fingerprint
/// used to validate untrusted `.kv` payloads on restore and tag them on spill.
struct DiskSpill {
    store: DiskKvCache,
    limits: RestoreLimits,
}

#[derive(Clone)]
pub enum MatchingCache {
    Normal {
        normal: Vec<Option<KvCache>>,
        recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
        images_to_keep: usize,
        audios_to_keep: usize,
        videos_to_keep: usize,
        toks: Vec<u32>,
        offset: usize,
    },
}

/// Device bytes the recurrent-prefix snapshots may hold in total.
pub(crate) const PAGED_RECURRENT_BUDGET_BYTES: usize = 2 << 30;

impl PrefixCacheManagerV2 {
    pub fn new(n_on_device: usize, no_prefix_cache: bool, has_paged_attention: bool) -> Self {
        if !no_prefix_cache && !has_paged_attention {
            info!("Prefix caching enabled (sequence-level, non-paged attention). Expect higher multi-turn throughput for both text and multimodal.");
        }
        PrefixCacheManagerV2 {
            caches: IndexMap::new(),
            paged_recurrent_caches: IndexMap::new(),
            n_on_device,
            no_prefix_cache,
            has_paged_attention,
            host_tier_recurrent_prefixes: crate::kv_cache::SparseKvTierConfig::is_enabled(),
            disk: None,
            stores: 0,
            evicted: 0,
        }
    }

    /// Explicitly control whether paged recurrent prefix snapshots are tiered to Host CPU RAM
    /// (`0` GPU VRAM) and shared zero-copy via `Arc` across concurrent users.
    #[must_use]
    pub fn with_host_tiered_recurrent_prefixes(mut self, enabled: bool) -> Self {
        self.host_tier_recurrent_prefixes = enabled;
        self
    }

    /// Whether this cache holds whole sequences, the non-paged mode. Under paged attention the
    /// KV cache manager reuses prefixes block by block instead.
    pub fn holds_sequences(&self) -> bool {
        !self.no_prefix_cache && !self.has_paged_attention
    }

    /// Sequences held now, and the sequences stored and evicted since start.
    pub fn counts(&self) -> (usize, u64, u64) {
        (self.caches.len(), self.stores, self.evicted)
    }

    /// Attach a disk-backed KV spill store with the validation `limits` for the
    /// live model.
    ///
    /// With a disk cache set, [`Self::evict_caches`] spills each evicted on-device
    /// prefix to disk (instead of dropping it), and [`Self::restore_from_disk`] can
    /// repopulate exact token prefixes on a later — even cross-process — cold start.
    /// `limits` carries the model fingerprint and the bounds (max layers/context,
    /// disk budget) that every untrusted `.kv` payload is validated against before
    /// any allocation. This is what makes 1M-context KV cheap to keep and agent
    /// prefixes reusable.
    #[must_use]
    pub(crate) fn with_disk_cache(mut self, store: DiskKvCache, limits: RestoreLimits) -> Self {
        self.disk = Some(DiskSpill { store, limits });
        self
    }

    fn paged_recurrent_capacity(&self) -> usize {
        self.n_on_device.max(1).saturating_mul(8)
    }

    /// Bytes the recurrent-prefix snapshots hold in total (GPU + Host RAM).
    fn paged_recurrent_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::bytes)
            .sum()
    }

    /// GPU accelerator VRAM bytes currently held by cached paged recurrent prefix snapshots.
    pub fn paged_recurrent_gpu_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::gpu_bytes)
            .sum()
    }

    /// Host CPU RAM bytes currently held by cached paged recurrent prefix snapshots.
    pub fn paged_recurrent_host_bytes(&self) -> usize {
        self.paged_recurrent_caches
            .values()
            .flat_map(|v| v.iter())
            .map(RecurrentStateSnapshot::host_bytes)
            .sum()
    }

    /// This always keeps the cache on the device.
    pub fn add_sequence(
        &mut self,
        seq: &mut Sequence,
        recurrent_snapshots: Option<Vec<RecurrentStateSnapshot>>,
    ) {
        // Do not cache if prefix caching disabled
        if self.no_prefix_cache {
            return;
        }

        // For paged attention, prefix caching is handled by the KVCacheManager.
        // PrefixCacheManagerV2 only handles non-paged attention caching.
        if !self.has_paged_attention {
            let mut cache = seq.normal_cache().to_vec();
            for layer in cache.iter_mut().flatten() {
                let len = layer.current_seq_len();
                if let Err(e) = detach_kv_layer(layer, len) {
                    tracing::warn!("prefix cache add_sequence detach failed: {e}; skipping store");
                    return;
                }
            }
            let detached_recurrent = match recurrent_snapshots {
                Some(snaps) => match deep_copy_recurrent_snapshots(&snaps) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        tracing::warn!(
                            "prefix cache add_sequence recurrent copy failed: {e}; skipping store"
                        );
                        return;
                    }
                },
                None => None,
            };

            self.stores += 1;
            self.caches.insert(
                Tokens::new(seq.cache_salt(), seq.get_toks()),
                CacheElement {
                    cache,
                    recurrent_snapshots: detached_recurrent,
                    image_hashes: seq.image_hashes().map(|x| x.to_vec()),
                    audio_hashes: seq.audio_hashes().map(|x| x.to_vec()),
                    video_hashes: seq.video_hashes().map(|x| x.to_vec()),
                },
            );
        }
    }

    /// Evict caches down to the on-device budget. Returns the number of prefixes
    /// evicted. Without a disk store this drops the oldest device-resident
    /// prefixes (freeing device memory); with a disk store attached each evicted
    /// prefix is spilled to disk instead, so it survives both memory pressure and
    /// process restarts.
    pub fn evict_caches(&mut self) -> Result<usize> {
        if self.no_prefix_cache {
            return Ok(0);
        }
        let evicted = if self.disk.is_some() {
            self.evict_caches_spilling()
        } else {
            self.evict_caches_dropping()
        }?;
        self.evicted += evicted as u64;
        Ok(evicted)
    }

    /// No-disk eviction: drop the oldest device-resident prefixes. This is the
    /// original behavior, kept byte-identical for the common (no spill) path.
    fn evict_caches_dropping(&mut self) -> Result<usize> {
        let mut n_on_device = 0;
        for cache in self.caches.values() {
            let first_non_none = cache
                .cache
                .iter()
                .find_or_first(|x| x.as_ref().is_some_and(|kv| kv.k().ok().flatten().is_some()));
            let Some(Some(first_non_none)) = first_non_none else {
                continue;
            };

            let cache_device = match first_non_none {
                KvCache::Normal { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Rotating { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Shared { .. } => continue,
            };

            if !matches!(cache_device, Device::Cpu) {
                n_on_device += 1;
            }
        }
        let mut n_evicted = 0;
        // Intentionally evict the first ones first, as they are the oldest
        for cache in self.caches.values_mut() {
            if n_on_device - n_evicted <= self.n_on_device {
                break;
            }
            let first_non_none = cache
                .cache
                .iter()
                .find_or_first(|x| x.as_ref().is_some_and(|kv| kv.k().ok().flatten().is_some()));
            let Some(Some(first_non_none)) = first_non_none else {
                continue;
            };

            let cache_device = match first_non_none {
                KvCache::Normal { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Rotating { k, .. } => {
                    k.all_data().as_ref().expect("No KV cache data").device()
                }
                KvCache::Shared { .. } => continue,
            };

            if !matches!(cache_device, Device::Cpu) {
                cache.cache.clear();
                n_evicted += 1;
            }
        }

        self.caches.retain(|_tokens, cache| !cache.cache.is_empty());

        Ok(n_evicted)
    }

    /// Disk-backed eviction: bound the in-memory map to the on-device budget and
    /// spill the oldest overflow prefixes to disk (oldest first — the map
    /// preserves insertion order). A spill failure logs and still drops the
    /// prefix, so eviction never blocks generation under memory pressure.
    fn evict_caches_spilling(&mut self) -> Result<usize> {
        let target = self.n_on_device;
        let total = self.caches.len();
        if total <= target {
            return Ok(0);
        }
        let n_to_evict = total - target;
        // Disjoint field borrows: read `disk` while mutating `caches`.
        let spill = self.disk.as_ref().expect("disk store present");
        let store = &spill.store;
        let fingerprint = spill.limits.fingerprint;
        let mut n_evicted = 0;
        for (tokens, cache) in self.caches.iter_mut() {
            if n_evicted >= n_to_evict {
                break;
            }
            // A spill file is keyed by tokens alone and restores unsalted, so a salted prefix
            // would come back shared with every tenant: drop it instead.
            if tokens.salt.is_none() {
                if let Err(e) = spill_prefix(store, fingerprint, &tokens.toks, cache) {
                    tracing::warn!("KV prefix spill failed (dropping instead): {e}");
                }
            }
            cache.cache.clear();
            n_evicted += 1;
        }

        self.caches.retain(|_tokens, cache| !cache.cache.is_empty());

        // Enforce the on-disk budget (LRU ceiling) after writing the freshly
        // spilled prefixes, so distinct prefixes can't accumulate unbounded.
        if let Err(e) = store.evict_to_budget() {
            tracing::warn!("KV disk budget enforcement failed: {e}");
        }

        Ok(n_evicted)
    }

    /// Load and deserialize a single spilled prefix by its content key,
    /// materializing tensors on `device`. Returns the prefix's tokens (recovered
    /// from the stored key bytes) alongside the cache element, or `None` when no
    /// disk store is attached or the key is absent. This is the exact (single-key)
    /// restore primitive; [`Self::restore_from_disk`] uses it to repopulate the map.
    pub(crate) fn load_from_disk(
        &self,
        key: &str,
        device: &Device,
    ) -> Result<Option<(Vec<u32>, CacheElement)>> {
        let Some(spill) = self.disk.as_ref() else {
            return Ok(None);
        };
        let Some(hit) = spill
            .store
            .load(key)
            .map_err(|e| hanzo_ml::Error::Msg(format!("kv disk load failed: {e}")))?
        else {
            return Ok(None);
        };
        let Some(toks) = tokens_from_le_bytes(&hit.rendered_text) else {
            hanzo_ml::bail!("kv disk entry {key}: malformed token bytes");
        };
        // Integrity: the header records the token count at spill time; a mismatch
        // means a corrupt or truncated entry, so refuse it rather than trust it.
        if hit.header.token_count as usize != toks.len() {
            hanzo_ml::bail!(
                "kv disk entry {key}: header token_count {} != {} recovered tokens",
                hit.header.token_count,
                toks.len()
            );
        }
        let element = CacheElement::from_bytes(&hit.payload, device, &spill.limits)?;
        Ok(Some((toks, element)))
    }

    /// Repopulate the in-memory prefix map from the disk spill store on a cold
    /// start. Restores the most-recently-used prefixes first, materializing
    /// tensors on `device`, bounded to the on-device budget so startup never
    /// exceeds the memory the running engine maintains. Returns the number of
    /// prefixes restored. A corrupt or undecodable entry is logged and skipped.
    pub(crate) fn restore_from_disk(&mut self, device: &Device) -> Result<usize> {
        if self.no_prefix_cache || self.has_paged_attention {
            return Ok(0);
        }
        let budget = self.n_on_device.max(1);
        // Scope the `disk` borrow to the key fetch so the loop can reborrow `self`.
        let keys = {
            let Some(spill) = self.disk.as_ref() else {
                return Ok(0);
            };
            // Cold start: sweep orphaned partial writes from a prior crash first.
            if let Err(e) = spill.store.sweep_partial() {
                tracing::warn!("KV disk tmp sweep failed: {e}");
            }
            let mut keys = spill
                .store
                .keys_by_recency()
                .map_err(|e| hanzo_ml::Error::Msg(format!("kv disk scan failed: {e}")))?;
            // Keep the `budget` hottest, then insert oldest-first below so the most
            // recently used land last in the map (evicted/re-spilled last).
            keys.truncate(budget);
            keys.reverse();
            keys
        };
        let mut restored = 0;
        for key in keys {
            match self.load_from_disk(&key, device) {
                Ok(Some((toks, element))) => {
                    self.caches.insert(toks.into(), element);
                    restored += 1;
                }
                Ok(None) => continue,
                Err(e) => tracing::warn!("KV disk entry {key} skipped on restore: {e}"),
            }
        }
        Ok(restored)
    }

    /// Evict all the caches.
    pub fn evict_all_caches(&mut self) -> Result<usize> {
        let len = self.caches.len();
        self.evicted += len as u64;
        self.caches.clear();
        self.paged_recurrent_caches.clear();
        Ok(len)
    }

    /// Add a recurrent-state snapshot for a scoped paged-attention block-hash prefix key.
    /// This is used by hybrid models to restore recurrent states alongside paged KV prefix hits.
    /// When `host_tier_recurrent_prefixes` is enabled, snapshots are demoted to Host CPU RAM on
    /// insert and shared zero-copy across concurrent users via `Arc`.
    pub fn add_paged_recurrent_prefix(
        &mut self,
        scope: RecurrentPrefixScope,
        block_hashes: Vec<BlockHash>,
        snapshots: Vec<RecurrentStateSnapshot>,
    ) {
        if self.no_prefix_cache
            || !self.has_paged_attention
            || block_hashes.is_empty()
            || snapshots.is_empty()
        {
            return;
        }

        let stored = if self.host_tier_recurrent_prefixes {
            let mut host_snaps = Vec::with_capacity(snapshots.len());
            for snap in &snapshots {
                match snap.to_device(&Device::Cpu) {
                    Ok(cpu_snap) => host_snaps.push(cpu_snap),
                    Err(e) => {
                        tracing::warn!(
                            "paged recurrent prefix host-tier demotion failed ({e}); keeping on original device"
                        );
                        host_snaps = snapshots;
                        break;
                    }
                }
            }
            Arc::new(host_snaps)
        } else {
            Arc::new(snapshots)
        };

        let key = PagedRecurrentKey {
            scope,
            block_hashes,
        };
        // Maintain LRU order by reinserting on update.
        let _ = self.paged_recurrent_caches.shift_remove(&key);
        self.paged_recurrent_caches.insert(key, stored);

        // A snapshot is every recurrent layer's state (~61.9 MB for Zen 7, 153 MB for 27B hybrid),
        // so the bound is bytes as well as entries; the newest snapshot always stays.
        while self.paged_recurrent_caches.len() > 1
            && (self.paged_recurrent_caches.len() > self.paged_recurrent_capacity()
                || self.paged_recurrent_bytes() > PAGED_RECURRENT_BUDGET_BYTES)
        {
            let _ = self.paged_recurrent_caches.shift_remove_index(0);
        }
    }

    /// Zero-copy shared lookup of a recurrent-state snapshot for a scoped paged-attention
    /// block-hash prefix key. Multiple concurrent users share the same `Arc` with refcounting.
    pub fn get_paged_recurrent_prefix_shared(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<Arc<Vec<RecurrentStateSnapshot>>> {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }

        let key = PagedRecurrentKey {
            scope: scope.clone(),
            block_hashes: block_hashes.to_vec(),
        };
        let snapshots = self.paged_recurrent_caches.shift_remove(&key)?;
        let out = Arc::clone(&snapshots);
        self.paged_recurrent_caches.insert(key, snapshots);
        Some(out)
    }

    /// Lookup a recurrent-state snapshot for a scoped paged-attention block-hash prefix key.
    /// Returns a cloned snapshot vector (cheap Tensor `Arc` clones) and updates LRU order.
    pub fn get_paged_recurrent_prefix(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<Vec<RecurrentStateSnapshot>> {
        self.get_paged_recurrent_prefix_shared(scope, block_hashes)
            .map(|arc| (*arc).clone())
    }

    /// Lookup a recurrent-state snapshot for an exact scoped paged-attention block-hash key,
    /// validating it before cloning or promoting its LRU position.
    pub fn get_paged_recurrent_prefix_if_valid<F>(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
        is_valid: F,
    ) -> Option<Vec<RecurrentStateSnapshot>>
    where
        F: FnOnce(&[RecurrentStateSnapshot]) -> bool,
    {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }

        let key = PagedRecurrentKey {
            scope: scope.clone(),
            block_hashes: block_hashes.to_vec(),
        };
        let valid = self
            .paged_recurrent_caches
            .get(&key)
            .is_some_and(|snapshots| is_valid(snapshots));
        if !valid {
            return None;
        }
        let snapshots = self.paged_recurrent_caches.shift_remove(&key)?;
        let out = (*snapshots).clone();
        self.paged_recurrent_caches.insert(key, snapshots);
        Some(out)
    }

    /// Zero-copy shared lookup of the longest recurrent-state snapshot matching any non-empty
    /// prefix of `block_hashes` within `scope`.
    pub fn get_longest_paged_recurrent_prefix_shared(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<(usize, Arc<Vec<RecurrentStateSnapshot>>)> {
        if self.no_prefix_cache || !self.has_paged_attention || block_hashes.is_empty() {
            return None;
        }
        for len in (1..=block_hashes.len()).rev() {
            if let Some(snapshots) =
                self.get_paged_recurrent_prefix_shared(scope, &block_hashes[..len])
            {
                return Some((len, snapshots));
            }
        }
        None
    }

    /// Lookup the longest recurrent-state snapshot matching any non-empty prefix of `block_hashes`
    /// within the exact `scope`. Returns `(matched_num_blocks, snapshots)` and updates LRU order.
    pub fn get_longest_paged_recurrent_prefix(
        &mut self,
        scope: &RecurrentPrefixScope,
        block_hashes: &[BlockHash],
    ) -> Option<(usize, Vec<RecurrentStateSnapshot>)> {
        self.get_longest_paged_recurrent_prefix_shared(scope, block_hashes)
            .map(|(len, arc)| (len, (*arc).clone()))
    }

    /// Search for a matching cache given some tokens. Image-containing sequences are now cached too.
    /// Only prefixes stored under the same `salt` match.
    pub fn search_for_matching_cache(
        &mut self,
        toks: &[u32],
        salt: Option<&str>,
        image_hashes: Option<&[u64]>,
        audio_hashes: Option<&[u64]>,
        video_hashes: Option<&[u64]>,
    ) -> Result<Option<MatchingCache>> {
        // Do not search if prefix caching disabled or no tokens
        if self.no_prefix_cache || toks.is_empty() {
            return Ok(None);
        }

        if self.has_paged_attention {
            // For paged attention, prefix caching is handled by the KVCacheManager.
            // PrefixCacheManagerV2 only handles non-paged attention caching.
            return Ok(None);
        }

        let toks = Tokens::new(salt, toks);

        let mut best_match: Option<(usize, &CacheElement, usize, usize, usize)> = None;
        for (k, v) in &self.caches {
            let match_len = v.servable_len(toks.shared_prefix_len(k));
            if match_len == 0 {
                continue;
            }

            let images_match_until = match image_hashes {
                Some(input_hashes) => match &v.image_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            let audios_match_until = match audio_hashes {
                Some(input_hashes) => match &v.audio_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            // Vision/audio models can use repeated placeholder tokens (e.g. <image_soft_token>)
            // that are identical regardless of the actual image/audio content. This means
            // token-level matching can extend through image/audio regions even when the
            // underlying content differs, leaving stale vision/audio encoder outputs in the
            // KV cache. Skip entries where any overlapping images or audios diverge.
            let cached_image_count = v.image_hashes.as_ref().map_or(0, |h| h.len());
            let input_image_count = image_hashes.map_or(0, |h| h.len());
            if images_match_until < input_image_count.min(cached_image_count) {
                continue;
            }

            let cached_audio_count = v.audio_hashes.as_ref().map_or(0, |h| h.len());
            let input_audio_count = audio_hashes.map_or(0, |h| h.len());
            if audios_match_until < input_audio_count.min(cached_audio_count) {
                continue;
            }

            let videos_match_until = match video_hashes {
                Some(input_hashes) => match &v.video_hashes {
                    Some(cached_hashes) => input_hashes
                        .iter()
                        .zip(cached_hashes)
                        .take_while(|(a, b)| a == b)
                        .count(),
                    None => 0,
                },
                None => 0,
            };

            let cached_video_count = v.video_hashes.as_ref().map_or(0, |h| h.len());
            let input_video_count = video_hashes.map_or(0, |h| h.len());
            if videos_match_until < input_video_count.min(cached_video_count) {
                continue;
            }

            // Sliding/rotating caches only retain a fixed tail. If a cache has already
            // truncated older tokens, it can still safely serve an exact extension of the
            // cached prefix, but it cannot be rewound to an earlier logical length. Skip such
            // candidates here so a rolled-over cache does not block a shorter valid prefix hit.
            if !v.can_rewind_to(match_len) {
                continue;
            }

            if best_match
                .as_ref()
                .is_none_or(|(len, _, _, _, _)| match_len > *len)
            {
                best_match = Some((
                    match_len,
                    v,
                    images_match_until,
                    audios_match_until,
                    videos_match_until,
                ));
            }
        }

        if let Some((
            match_len,
            cache_element,
            images_match_until,
            audios_match_until,
            videos_match_until,
        )) = best_match
        {
            let new_toks = toks.toks[match_len..].to_vec();
            if new_toks.is_empty() {
                return Ok(None);
            }

            let mut cache = cache_element.clone();
            // Count how many input images are not already cached
            let images_to_keep = if let Some(input_hashes) = image_hashes {
                input_hashes.len().saturating_sub(images_match_until)
            } else {
                0
            };
            let audios_to_keep = if let Some(input_hashes) = audio_hashes {
                input_hashes.len().saturating_sub(audios_match_until)
            } else {
                0
            };
            let videos_to_keep = if let Some(input_hashes) = video_hashes {
                input_hashes.len().saturating_sub(videos_match_until)
            } else {
                0
            };
            for layer in cache.cache.iter_mut().flatten() {
                if layer.current_seq_len() == 0 {
                    continue;
                }
                if layer.try_set_len(match_len).is_err() {
                    return Ok(None);
                }
            }
            for layer in cache.cache.iter_mut().flatten() {
                if layer.current_seq_len() == 0 {
                    continue;
                }
                layer.set_len(match_len)?;
                detach_kv_layer(layer, match_len)?;
            }
            let detached_recurrent = match cache.recurrent_snapshots {
                Some(snaps) => Some(deep_copy_recurrent_snapshots(&snaps)?),
                None => None,
            };
            return Ok(Some(MatchingCache::Normal {
                normal: cache.cache,
                recurrent_snapshots: detached_recurrent,
                images_to_keep,
                audios_to_keep,
                videos_to_keep,
                toks: new_toks,
                offset: match_len,
            }));
        }

        Ok(None)
    }
}

/// Allocate an owned, contiguous backing buffer for `layer` holding `0..active_len` with fresh
/// `CACHE_GROW_SIZE` headroom so in-place `SingleCache::append` on a restored or live sequence
/// can never alias or overwrite a cached prefix entry or another concurrent request.
fn detach_kv_layer(layer: &mut KvCache, active_len: usize) -> Result<()> {
    match layer {
        KvCache::Normal { k, v } => {
            if let Some(kd) = k.current_data()? {
                let cap = (active_len + crate::kv_cache::NormalCache::CACHE_GROW_SIZE)
                    .min(k.max_seq_len)
                    .max(active_len);
                let mut shape = kd.dims().to_vec();
                shape[k.dim] = cap;
                let buf = hanzo_ml::Tensor::zeros(shape, kd.dtype(), kd.device())?;
                if active_len > 0 {
                    buf.slice_set(&kd.contiguous()?, k.dim, 0)?;
                }
                k.all_data = Some(buf);
                k.capacity_seq_len = cap;
            }
            if let Some(vd) = v.current_data()? {
                let cap = (active_len + crate::kv_cache::NormalCache::CACHE_GROW_SIZE)
                    .min(v.max_seq_len)
                    .max(active_len);
                let mut shape = vd.dims().to_vec();
                shape[v.dim] = cap;
                let buf = hanzo_ml::Tensor::zeros(shape, vd.dtype(), vd.device())?;
                if active_len > 0 {
                    buf.slice_set(&vd.contiguous()?, v.dim, 0)?;
                }
                v.all_data = Some(buf);
                v.capacity_seq_len = cap;
            }
        }
        KvCache::Rotating { k, v } => {
            if let Some(kd) = k.all_data.as_ref() {
                k.all_data = Some(kd.copy()?);
            }
            if let Some(vd) = v.all_data.as_ref() {
                v.all_data = Some(vd.copy()?);
            }
        }
        KvCache::Shared { .. } => {}
    }
    Ok(())
}

/// Deep-copy every GDN/Conv1D snapshot tensor so concurrent prefix hits never alias mutable state.
fn deep_copy_recurrent_snapshots(
    snaps: &[RecurrentStateSnapshot],
) -> Result<Vec<RecurrentStateSnapshot>> {
    let mut out = Vec::with_capacity(snaps.len());
    for s in snaps {
        out.push(s.deep_copy()?);
    }
    Ok(out)
}

// ===========================================================================
// Disk-spill prefix framing: CacheElement <-> bytes, plus spill/restore glue.
//
// A prefix is the layer-ordered `Vec<Option<KvCache>>` (Normal/Rotating attention
// KV), optional recurrent-state snapshots (hybrid models), and the modality hash
// vectors used during matching. The per-layer tensor encoding is owned by
// `KvCache::to_payload`; this layer adds the prefix-level framing on top, reusing
// the same bounds-checked `ByteReader`. PagedAttention KV lives in the separate
// GPU block pool (`paged_attention::KVCacheManager`) and is not covered here.
//
// `.kv` files are an untrusted-input trust boundary read at cold start, so the
// payload carries a model fingerprint (rejected on mismatch) and every count and
// dimension is bounded against `RestoreLimits` before any allocation.
//
// Layout (little-endian):
//   [u8 version]
//   [u64 fingerprint]      model identity; reject if != live model
//   [u32 n_layers]         bounded by model layers
//     per layer: [u8 present] (0/1); if 1: [u64 len][KvCache::to_payload bytes]
//   [u8 has_recurrent]
//     if 1: [u32 n] per snapshot: [u64 blob_len][safetensors {conv,recurrent}][u64 seqlen_offset]
//   image, audio, video hashes (in order):
//     [u8 present] (0/1); if 1: [u32 count][count * u64]
// ===========================================================================

const PREFIX_PAYLOAD_VERSION: u8 = 1;

fn write_recurrent_snapshot(out: &mut Vec<u8>, snap: &RecurrentStateSnapshot) -> Result<()> {
    if snap.is_empty() {
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        return Ok(());
    }
    // narrow()/gather views may be non-contiguous; safetensors needs a flat copy.
    let conv = snap.conv_state.contiguous()?;
    let recurrent = snap.recurrent_state.contiguous()?;
    let blob = safetensors::serialize(
        [
            ("conv".to_string(), &conv),
            ("recurrent".to_string(), &recurrent),
        ],
        None,
    )
    .map_err(|e| hanzo_ml::Error::Msg(format!("prefix payload: recurrent encode failed: {e}")))?;
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&blob);
    out.extend_from_slice(&(snap.seqlen_offset as u64).to_le_bytes());
    Ok(())
}

fn read_recurrent_snapshot(
    r: &mut ByteReader<'_>,
    device: &Device,
    limits: &RestoreLimits,
) -> Result<RecurrentStateSnapshot> {
    let blob_len = usize_from_u64(r.read_u64()?)?;
    if blob_len == 0 {
        let seqlen_offset = usize_from_u64(r.read_u64()?)?;
        if seqlen_offset != 0 {
            hanzo_ml::bail!(
                "prefix payload: empty recurrent blob has non-zero offset {seqlen_offset}"
            );
        }
        return RecurrentStateSnapshot::empty(hanzo_ml::DType::BF16, hanzo_ml::DType::F32);
    }
    if blob_len as u64 > limits.max_payload_bytes {
        hanzo_ml::bail!(
            "prefix payload: recurrent blob_len {blob_len} exceeds budget {}",
            limits.max_payload_bytes
        );
    }
    let blob = r.read_bytes(blob_len)?;
    let mut map = hanzo_ml::safetensors::load_buffer(blob, device)?;
    let conv_state = map
        .remove("conv")
        .ok_or_else(|| hanzo_ml::Error::Msg("prefix payload: missing conv state".into()))?;
    let recurrent_state = map
        .remove("recurrent")
        .ok_or_else(|| hanzo_ml::Error::Msg("prefix payload: missing recurrent state".into()))?;
    let seqlen_offset = usize_from_u64(r.read_u64()?)?;
    Ok(RecurrentStateSnapshot {
        conv_state,
        recurrent_state,
        seqlen_offset,
    })
}

fn write_hashes(out: &mut Vec<u8>, hashes: Option<&[u64]>) {
    match hashes {
        Some(h) => {
            out.push(1u8);
            out.extend_from_slice(&(h.len() as u32).to_le_bytes());
            for &x in h {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        None => out.push(0u8),
    }
}

fn read_hashes(r: &mut ByteReader<'_>, limits: &RestoreLimits) -> Result<Option<Vec<u64>>> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let n = usize_from_u64(u64::from(r.read_u32()?))?;
            // A prefix can't carry more modality items than it has tokens.
            if n > limits.max_seq_len {
                hanzo_ml::bail!(
                    "prefix payload: hash count {n} exceeds model max context {}",
                    limits.max_seq_len
                );
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(r.read_u64()?);
            }
            Ok(Some(v))
        }
        other => hanzo_ml::bail!("prefix payload: bad hash flag {other}"),
    }
}

fn usize_from_u64(v: u64) -> Result<usize> {
    usize::try_from(v)
        .map_err(|_| hanzo_ml::Error::Msg("prefix payload: length exceeds usize".into()))
}

/// Encode tokens as little-endian `u32` bytes — the content the disk key hashes
/// and the `rendered_text` field carries so a cold start can recover the prefix.
fn tokens_to_le_bytes(toks: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(toks.len() * 4);
    for &t in toks {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

/// Inverse of [`tokens_to_le_bytes`]; `None` if the byte length is not a multiple
/// of 4 (a corrupt or foreign entry).
fn tokens_from_le_bytes(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
    )
}

/// Serialize a prefix (tagged with the live-model `fingerprint`) and persist it
/// under the content key of its token bytes.
fn spill_prefix(
    disk: &DiskKvCache,
    fingerprint: u64,
    toks: &[u32],
    element: &CacheElement,
) -> Result<()> {
    let payload = element.to_bytes(fingerprint)?;
    let token_bytes = tokens_to_le_bytes(toks);
    let key = key_for_bytes(&token_bytes);
    let header = KvcHeader::new(
        0,
        SaveReason::Evict,
        u32::try_from(toks.len()).unwrap_or(u32::MAX),
        0,
    );
    disk.save(&key, header, &token_bytes, &payload)
        .map_err(|e| hanzo_ml::Error::Msg(format!("kv spill save failed: {e}")))
}

#[cfg(test)]
mod tests {
    use hanzo_ml::{DType, Device, Tensor};

    use super::{
        key_for_bytes, tokens_to_le_bytes, CacheElement, DiskKvCache, MatchingCache,
        PrefixCacheManagerV2,
    };
    use crate::kv_cache::{
        KvCache, RecurrentStateSnapshot, RestoreLimits, RotatingCache, SingleCache,
    };

    /// Generous, fingerprint-0 limits for the happy-path disk tests.
    fn test_limits() -> RestoreLimits {
        RestoreLimits {
            fingerprint: 0,
            max_layers: 4096,
            max_seq_len: 1 << 20,
            max_payload_bytes: 1 << 32,
        }
    }

    fn make_cache_tensor(len: usize) -> hanzo_ml::Result<Tensor> {
        Tensor::zeros((1, 1, len, 1), DType::F32, &Device::Cpu)
    }

    fn make_rotating_kv_cache(
        logical_len: usize,
        sliding_window: usize,
    ) -> hanzo_ml::Result<KvCache> {
        let src = make_cache_tensor(logical_len)?;
        let mut k = RotatingCache::new(2, sliding_window, sliding_window);
        let mut v = RotatingCache::new(2, sliding_window, sliding_window);
        let _ = k.append(&src)?;
        let _ = v.append(&src)?;
        Ok(KvCache::Rotating { k, v })
    }

    fn make_normal_kv_cache(logical_len: usize) -> hanzo_ml::Result<KvCache> {
        let src = make_cache_tensor(logical_len)?;
        let mut k = SingleCache::new(2, logical_len, logical_len);
        let mut v = SingleCache::new(2, logical_len, logical_len);
        k.append(&src)?;
        v.append(&src)?;
        Ok(KvCache::Normal { k, v })
    }

    #[test]
    fn skips_rolled_over_rotating_candidate_that_cannot_rewind() -> hanzo_ml::Result<()> {
        let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);

        prefix_cacher.caches.insert(
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10].into(),
            CacheElement {
                cache: vec![Some(make_rotating_kv_cache(10, 4)?)],
                recurrent_snapshots: None,
                audio_hashes: None,
                image_hashes: None,
                video_hashes: None,
            },
        );
        prefix_cacher.caches.insert(
            vec![1, 2, 3, 4, 5, 9].into(),
            CacheElement {
                cache: vec![Some(make_normal_kv_cache(6)?)],
                recurrent_snapshots: None,
                audio_hashes: None,
                image_hashes: None,
                video_hashes: None,
            },
        );

        let hit = prefix_cacher.search_for_matching_cache(
            &[1, 2, 3, 4, 5, 6, 7, 99],
            None,
            None,
            None,
            None,
        )?;

        match hit {
            Some(MatchingCache::Normal { toks, offset, .. }) => {
                assert_eq!(offset, 5);
                assert_eq!(toks, vec![6, 7, 99]);
            }
            None => panic!("expected a shorter valid prefix-cache hit"),
        }

        Ok(())
    }

    /// A finished hybrid sequence is cached with state that consumed all but its last sampled
    /// token. It serves that length and no other: a longer match is cut back to it, and a match
    /// that ends earlier would restore state holding tokens the new request never sent.
    #[test]
    fn a_recurrent_snapshot_serves_only_the_prefix_it_consumed() -> hanzo_ml::Result<()> {
        let snapshot = |consumed: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
            Ok(RecurrentStateSnapshot {
                conv_state: Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?,
                recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
                seqlen_offset: consumed,
            })
        };
        let cached = |consumed: usize| -> hanzo_ml::Result<PrefixCacheManagerV2> {
            let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);
            prefix_cacher.caches.insert(
                vec![1, 2, 3, 4, 5, 6, 7, 8].into(),
                CacheElement {
                    cache: vec![Some(make_normal_kv_cache(8)?)],
                    recurrent_snapshots: Some(vec![snapshot(consumed)?, snapshot(consumed)?]),
                    audio_hashes: None,
                    image_hashes: None,
                    video_hashes: None,
                },
            );
            Ok(prefix_cacher)
        };

        // The next turn repeats all eight tokens; the state consumed seven of them.
        let hit = cached(7)?.search_for_matching_cache(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            None,
            None,
            None,
            None,
        )?;
        match hit {
            Some(MatchingCache::Normal {
                toks,
                offset,
                recurrent_snapshots,
                ..
            }) => {
                assert_eq!(offset, 7, "the hit must stop where the state stopped");
                assert_eq!(toks, vec![8, 9, 10]);
                assert_eq!(recurrent_snapshots.unwrap()[0].seqlen_offset, 7);
            }
            None => panic!("a match that reaches the snapshot must hit"),
        }

        // The request diverges at token 5: the state holds tokens it never sent.
        let miss =
            cached(7)?.search_for_matching_cache(&[1, 2, 3, 4, 99], None, None, None, None)?;
        assert!(
            miss.is_none(),
            "restored recurrent state past the shared prefix"
        );
        Ok(())
    }

    #[test]
    fn looped_model_prefix_cache_hits_with_unused_higher_pass_banks() -> hanzo_ml::Result<()> {
        let snap = |consumed: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
            Ok(RecurrentStateSnapshot {
                conv_state: Tensor::zeros((1, 2, 3), DType::F32, &Device::Cpu)?,
                recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
                seqlen_offset: consumed,
            })
        };
        let mut active_kv = KvCache::new_normal(2, 32, 32);
        let k = Tensor::zeros((1, 1, 8, 4), DType::F32, &Device::Cpu)?;
        let v = Tensor::zeros((1, 1, 8, 4), DType::F32, &Device::Cpu)?;
        active_kv.append(&k, &v)?;
        // Higher-pass attention bank untouched on passes=1 (seq_len == 0).
        let unused_kv = KvCache::new_normal(2, 32, 32);

        let mut prefix_cacher = PrefixCacheManagerV2::new(4, false, false);
        prefix_cacher.caches.insert(
            vec![1, 2, 3, 4, 5, 6, 7, 8].into(),
            CacheElement {
                cache: vec![Some(active_kv), Some(unused_kv)],
                recurrent_snapshots: Some(vec![snap(7)?, snap(0)?, snap(7)?]),
                audio_hashes: None,
                image_hashes: None,
                video_hashes: None,
            },
        );

        let hit = prefix_cacher.search_for_matching_cache(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            None,
            None,
            None,
            None,
        )?;
        match hit {
            Some(MatchingCache::Normal {
                normal,
                toks,
                offset,
                recurrent_snapshots,
                ..
            }) => {
                assert_eq!(offset, 7);
                assert_eq!(toks, vec![8, 9, 10]);
                assert_eq!(normal[0].as_ref().unwrap().current_seq_len(), 7);
                assert_eq!(normal[1].as_ref().unwrap().current_seq_len(), 0);
                let snaps = recurrent_snapshots.unwrap();
                assert_eq!(snaps[0].seqlen_offset, 7);
                assert_eq!(snaps[1].seqlen_offset, 0);
                assert_eq!(snaps[2].seqlen_offset, 7);
            }
            None => panic!("looped model prefix cache with unused higher-pass banks must hit"),
        }
        Ok(())
    }

    #[test]
    fn allows_exact_extension_from_rolled_over_rotating_cache() -> hanzo_ml::Result<()> {
        let mut prefix_cacher = PrefixCacheManagerV2::new(1, false, false);

        prefix_cacher.caches.insert(
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10].into(),
            CacheElement {
                cache: vec![Some(make_rotating_kv_cache(10, 4)?)],
                recurrent_snapshots: None,
                audio_hashes: None,
                image_hashes: None,
                video_hashes: None,
            },
        );

        let hit = prefix_cacher.search_for_matching_cache(
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            None,
            None,
            None,
            None,
        )?;

        match hit {
            Some(MatchingCache::Normal { toks, offset, .. }) => {
                assert_eq!(offset, 10);
                assert_eq!(toks, vec![11]);
            }
            None => panic!("expected exact-extension prefix-cache hit"),
        }

        Ok(())
    }

    fn element_with(layers: Vec<Option<KvCache>>) -> CacheElement {
        CacheElement {
            cache: layers,
            recurrent_snapshots: None,
            audio_hashes: None,
            image_hashes: None,
            video_hashes: None,
        }
    }

    fn vals(kv: &KvCache, get_v: bool) -> Vec<f32> {
        let t = if get_v { kv.v() } else { kv.k() }.unwrap().unwrap();
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn cache_element_round_trips_bytes() -> hanzo_ml::Result<()> {
        let element = CacheElement {
            cache: vec![
                Some(make_normal_kv_cache(6)?),
                None,
                Some(make_normal_kv_cache(3)?),
            ],
            recurrent_snapshots: None,
            audio_hashes: Some(vec![7, 8]),
            image_hashes: Some(vec![42]),
            video_hashes: None,
        };

        let bytes = element.to_bytes(0)?;
        let back = CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits())?;

        assert_eq!(back.cache.len(), 3);
        assert!(back.cache[1].is_none(), "None layer preserved");
        assert_eq!(back.image_hashes, Some(vec![42]));
        assert_eq!(back.audio_hashes, Some(vec![7, 8]));
        assert_eq!(back.video_hashes, None);

        for (a, b) in element.cache.iter().zip(&back.cache) {
            match (a, b) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.current_seq_len(), b.current_seq_len());
                    assert_eq!(vals(a, false), vals(b, false));
                    assert_eq!(vals(a, true), vals(b, true));
                }
                (None, None) => {}
                _ => panic!("layer presence mismatch across round-trip"),
            }
        }
        Ok(())
    }

    #[test]
    fn evict_spills_to_disk_and_load_restores() -> hanzo_ml::Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        // n_on_device = 0 => the single prefix overflows and must spill.
        let mut mgr =
            PrefixCacheManagerV2::new(0, false, false).with_disk_cache(disk, test_limits());

        let toks = vec![10u32, 20, 30, 40];
        let original = element_with(vec![Some(make_normal_kv_cache(4)?)]);
        mgr.caches.insert(toks.clone().into(), original.clone());

        assert_eq!(mgr.evict_caches()?, 1, "the overflow prefix is evicted");
        assert!(mgr.caches.is_empty(), "evicted prefix left memory");
        assert_eq!(mgr.counts(), (0, 0, 1), "a spill counts as an eviction");

        // The spill file exists on disk under the token content key.
        let key = key_for_bytes(&tokens_to_le_bytes(&toks));
        assert!(
            tmp.path().join(format!("{key}.kv")).exists(),
            "spill file present on disk"
        );

        // load_from_disk restores a cache whose tensors equal the original.
        let (restored_toks, restored) = mgr
            .load_from_disk(&key, &Device::Cpu)?
            .expect("restore hit");
        assert_eq!(restored_toks, toks, "tokens recovered from disk key");
        let orig_kv = original.cache[0].as_ref().unwrap();
        let rest_kv = restored.cache[0].as_ref().unwrap();
        assert_eq!(orig_kv.current_seq_len(), rest_kv.current_seq_len());
        assert_eq!(vals(orig_kv, false), vals(rest_kv, false));
        assert_eq!(vals(orig_kv, true), vals(rest_kv, true));
        Ok(())
    }

    /// Stores and evictions count sequences; the paged and disabled modes hold none.
    #[test]
    fn counts_stores_and_evictions() -> hanzo_ml::Result<()> {
        let mut mgr = PrefixCacheManagerV2::new(0, false, false);
        assert!(mgr.holds_sequences());
        let mut seq = crate::sequence::test_sequence(vec![1, 2, 3], None);
        mgr.add_sequence(&mut seq, None);
        assert_eq!(mgr.counts(), (1, 1, 0));
        assert_eq!(mgr.evict_all_caches()?, 1);
        assert_eq!(mgr.counts(), (0, 1, 1));
        assert!(!PrefixCacheManagerV2::new(4, false, true).holds_sequences());
        assert!(!PrefixCacheManagerV2::new(4, true, false).holds_sequences());
        Ok(())
    }

    #[test]
    fn evict_without_disk_keeps_path_unchanged() -> hanzo_ml::Result<()> {
        // No disk store: the device-gated drop path runs. CPU-resident test caches
        // are never device-resident, so nothing is evicted — byte-identical to the
        // original behavior.
        let mut mgr = PrefixCacheManagerV2::new(0, false, false);
        mgr.caches.insert(
            vec![1u32, 2, 3].into(),
            element_with(vec![Some(make_normal_kv_cache(3)?)]),
        );
        assert_eq!(mgr.evict_caches()?, 0);
        assert_eq!(
            mgr.caches.len(),
            1,
            "CPU prefix retained without a disk store"
        );
        Ok(())
    }

    #[test]
    fn restore_from_disk_repopulates_memory() -> hanzo_ml::Result<()> {
        let tmp = tempfile::tempdir().unwrap();

        // First manager spills two prefixes to disk on eviction.
        {
            let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
            let mut mgr =
                PrefixCacheManagerV2::new(0, false, false).with_disk_cache(disk, test_limits());
            mgr.caches.insert(
                vec![1u32, 2, 3].into(),
                element_with(vec![Some(make_normal_kv_cache(3)?)]),
            );
            mgr.caches.insert(
                vec![9u32, 8].into(),
                element_with(vec![Some(make_normal_kv_cache(2)?)]),
            );
            assert_eq!(mgr.evict_caches()?, 2);
        }

        // A fresh manager (cold start) restores them from disk and serves matches.
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        let mut mgr2 =
            PrefixCacheManagerV2::new(8, false, false).with_disk_cache(disk, test_limits());
        assert_eq!(mgr2.restore_from_disk(&Device::Cpu)?, 2);

        let hit = mgr2.search_for_matching_cache(&[1, 2, 3, 99], None, None, None, None)?;
        match hit {
            Some(MatchingCache::Normal { toks, offset, .. }) => {
                assert_eq!(offset, 3);
                assert_eq!(toks, vec![99]);
            }
            None => panic!("restored prefix should match"),
        }
        Ok(())
    }

    /// The sequence-level cache keys every prefix by its request's salt, in memory and on disk.
    mod kv_isolation {
        use super::{test_limits, DiskKvCache, PrefixCacheManagerV2};
        use crate::sequence::test_sequence;
        use hanzo_ml::Device;

        fn store(mgr: &mut PrefixCacheManagerV2, salt: Option<&str>, tokens: &[u32]) {
            let mut seq = test_sequence(tokens.to_vec(), None);
            seq.set_cache_salt(salt.map(str::to_owned));
            mgr.add_sequence(&mut seq, None);
        }

        fn hit(mgr: &mut PrefixCacheManagerV2, salt: Option<&str>, tokens: &[u32]) -> bool {
            mgr.search_for_matching_cache(tokens, salt, None, None, None)
                .unwrap()
                .is_some()
        }

        #[test]
        fn a_salted_prefix_serves_only_its_salt() {
            let mut mgr = PrefixCacheManagerV2::new(8, false, false);
            store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
            assert!(hit(&mut mgr, Some("acme"), &[1, 2, 3, 4, 5]));
            assert!(!hit(&mut mgr, Some("evil"), &[1, 2, 3, 4, 5]));
            assert!(!hit(&mut mgr, None, &[1, 2, 3, 4, 5]));
        }

        #[test]
        fn tenants_with_identical_prompts_keep_separate_entries() {
            let mut mgr = PrefixCacheManagerV2::new(8, false, false);
            store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
            store(&mut mgr, Some("evil"), &[1, 2, 3, 4]);
            store(&mut mgr, None, &[1, 2, 3, 4]);
            assert_eq!(mgr.counts().0, 3, "one tenant's entry replaced another's");
        }

        /// A spill file is keyed by its tokens alone and restores unsalted, so a salted prefix
        /// must never reach disk.
        #[test]
        fn a_salted_prefix_never_spills() -> hanzo_ml::Result<()> {
            let tmp = tempfile::tempdir().unwrap();
            {
                let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
                let mut mgr =
                    PrefixCacheManagerV2::new(0, false, false).with_disk_cache(disk, test_limits());
                store(&mut mgr, Some("acme"), &[1, 2, 3, 4]);
                store(&mut mgr, None, &[9, 8, 7]);
                assert_eq!(mgr.evict_caches()?, 2);
            }
            let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
            let mut restored =
                PrefixCacheManagerV2::new(8, false, false).with_disk_cache(disk, test_limits());
            assert_eq!(restored.restore_from_disk(&Device::Cpu)?, 1);
            assert!(hit(&mut restored, None, &[9, 8, 7, 6]));
            for salt in [None, Some("acme"), Some("evil")] {
                assert!(!hit(&mut restored, salt, &[1, 2, 3, 4, 5]));
            }
            Ok(())
        }
    }

    // --- Negative / fuzz: crafted payloads must Err or skip, never OOM/panic. ---

    #[test]
    fn prefix_oversized_n_layers_is_rejected_not_allocated() {
        // version + matching fingerprint(0) + absurd n_layers. Must error at the
        // bound check before any `Vec::with_capacity`/allocation.
        let mut bytes = vec![super::PREFIX_PAYLOAD_VERSION];
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits()).is_err());
    }

    #[test]
    fn prefix_foreign_fingerprint_is_rejected() -> hanzo_ml::Result<()> {
        let element = element_with(vec![Some(make_normal_kv_cache(3)?)]);
        let bytes = element.to_bytes(0xDEAD_BEEF)?;
        // Live model fingerprint 0 != payload's 0xDEADBEEF -> reject.
        assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &test_limits()).is_err());
        // Same bytes with the matching fingerprint deserialize fine.
        let matching = RestoreLimits {
            fingerprint: 0xDEAD_BEEF,
            ..test_limits()
        };
        assert!(CacheElement::from_bytes(&bytes, &Device::Cpu, &matching).is_ok());
        Ok(())
    }

    #[test]
    fn restore_skips_foreign_model_spill() -> hanzo_ml::Result<()> {
        let tmp = tempfile::tempdir().unwrap();
        // Spill under "model A" (fingerprint 111).
        {
            let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
            let limits_a = RestoreLimits {
                fingerprint: 111,
                ..test_limits()
            };
            let mut mgr =
                PrefixCacheManagerV2::new(0, false, false).with_disk_cache(disk, limits_a);
            mgr.caches.insert(
                vec![1u32, 2, 3].into(),
                element_with(vec![Some(make_normal_kv_cache(3)?)]),
            );
            assert_eq!(mgr.evict_caches()?, 1);
        }
        // Cold start as "model B" (fingerprint 222): the entry must be skipped,
        // never restored, and never panic/OOM.
        let disk = DiskKvCache::new(tmp.path(), 64).unwrap();
        let limits_b = RestoreLimits {
            fingerprint: 222,
            ..test_limits()
        };
        let mut mgr_b = PrefixCacheManagerV2::new(8, false, false).with_disk_cache(disk, limits_b);
        assert_eq!(
            mgr_b.restore_from_disk(&Device::Cpu)?,
            0,
            "foreign-model KV must not restore"
        );
        assert!(mgr_b
            .search_for_matching_cache(&[1, 2, 3, 9], None, None, None, None)?
            .is_none());
        Ok(())
    }

    #[test]
    fn prefix_hit_detaches_kv_backing_buffer() -> hanzo_ml::Result<()> {
        let mut mgr = PrefixCacheManagerV2::new(8, false, false);
        let cached_kv = make_normal_kv_cache(4)?;
        let orig_k = cached_kv.k()?.unwrap().flatten_all()?.to_vec1::<f32>()?;
        mgr.caches.insert(
            vec![10u32, 20, 30, 40].into(),
            element_with(vec![Some(cached_kv)]),
        );

        let hit = mgr.search_for_matching_cache(&[10, 20, 99], None, None, None, None)?;
        let mut restored = match hit {
            Some(MatchingCache::Normal { normal, offset, .. }) => {
                assert_eq!(offset, 2);
                normal
            }
            None => panic!("expected prefix hit"),
        };
        let layer = restored[0].as_mut().unwrap();
        let new_k = Tensor::full(999.0f32, (1, 1, 1, 1), &Device::Cpu)?;
        let new_v = Tensor::full(-999.0f32, (1, 1, 1, 1), &Device::Cpu)?;
        layer.append(&new_k, &new_v)?;

        // Cached entry at position 2 must remain untouched despite in-place append on restored copy.
        let key = super::Tokens::from(vec![10u32, 20, 30, 40]);
        let still_cached = mgr.caches.get(&key).unwrap().cache[0]
            .as_ref()
            .unwrap()
            .k()?
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(still_cached, orig_k);
        Ok(())
    }

    #[test]
    fn prefix_concurrent_dual_hits_and_eviction_isolation() -> hanzo_ml::Result<()> {
        // Two concurrent requests hit the same cached hybrid prefix (KV + GDN recurrent snapshot),
        // diverge with distinct in-place appends, and the cached prefix is evicted while both
        // requests remain live. Neither request nor the cache may alias each other.
        let mut mgr = PrefixCacheManagerV2::new(0, false, false);
        let mut cached_kv = KvCache::new_normal(2, 64, 8);
        for step in 0..4usize {
            let v = Tensor::full(step as f32, (1, 1, 1, 1), &Device::Cpu)?;
            cached_kv.append(&v, &v)?;
        }
        let rec_snap = RecurrentStateSnapshot {
            conv_state: Tensor::full(1.5f32, (1, 4, 4), &Device::Cpu)?,
            recurrent_state: Tensor::full(2.5f32, (1, 2, 4, 4), &Device::Cpu)?,
            seqlen_offset: 4,
        };
        let mut elem = element_with(vec![Some(cached_kv)]);
        elem.recurrent_snapshots = Some(vec![rec_snap]);
        mgr.caches.insert(vec![10u32, 20, 30, 40].into(), elem);

        // Recurrent snapshots only serve exact-length prefix hits (len == 4).
        let hit_a =
            mgr.search_for_matching_cache(&[10, 20, 30, 40, 101], None, None, None, None)?;
        let hit_b =
            mgr.search_for_matching_cache(&[10, 20, 30, 40, 202], None, None, None, None)?;

        let (mut kv_a, rec_a) = match hit_a {
            Some(MatchingCache::Normal {
                normal,
                recurrent_snapshots,
                offset,
                ..
            }) => {
                assert_eq!(offset, 4);
                (normal, recurrent_snapshots.unwrap())
            }
            None => panic!("expected hit A"),
        };
        let (mut kv_b, rec_b) = match hit_b {
            Some(MatchingCache::Normal {
                normal,
                recurrent_snapshots,
                offset,
                ..
            }) => {
                assert_eq!(offset, 4);
                (normal, recurrent_snapshots.unwrap())
            }
            None => panic!("expected hit B"),
        };

        // Mutate A and B independently in-place
        kv_a[0].as_mut().unwrap().append(
            &Tensor::full(111.0f32, (1, 1, 1, 1), &Device::Cpu)?,
            &Tensor::full(-111.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        )?;
        kv_b[0].as_mut().unwrap().append(
            &Tensor::full(222.0f32, (1, 1, 1, 1), &Device::Cpu)?,
            &Tensor::full(-222.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        )?;
        rec_a[0].recurrent_state.slice_set(
            &Tensor::full(77.0f32, (1, 1, 4, 4), &Device::Cpu)?,
            1,
            0,
        )?;

        // Evict/drop the cached prefix while both live requests remain active.
        mgr.caches.clear();
        assert!(mgr.caches.is_empty());

        let a_k: Vec<f32> = kv_a[0]
            .as_ref()
            .unwrap()
            .k()?
            .unwrap()
            .flatten_all()?
            .to_vec1()?;
        let b_k: Vec<f32> = kv_b[0]
            .as_ref()
            .unwrap()
            .k()?
            .unwrap()
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(a_k[4], 111.0);
        assert_eq!(b_k[4], 222.0);
        // B's recurrent snapshot must be unaffected by A's in-place mutation.
        let b_rec: Vec<f32> = rec_b[0].recurrent_state.flatten_all()?.to_vec1()?;
        assert!(b_rec.iter().all(|&x| (x - 2.5).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn prefix_add_sequence_isolates_live_sequence_mutations() -> hanzo_ml::Result<()> {
        let mut mgr = PrefixCacheManagerV2::new(8, false, false);
        let mut seq = crate::sequence::test_sequence(vec![7, 8, 9, 10], None);
        let mut kv = KvCache::new_normal(2, 64, 8);
        for step in 0..4usize {
            let v = Tensor::full(step as f32, (1, 1, 1, 1), &Device::Cpu)?;
            kv.append(&v, &v)?;
        }
        let expected_k = kv.k()?.unwrap().flatten_all()?.to_vec1::<f32>()?;
        *seq.normal_cache() = vec![Some(kv)];
        mgr.add_sequence(&mut seq, None);

        // Mutate the live sequence's KV cache after storing into PrefixCacheManagerV2.
        seq.normal_cache()[0].as_mut().unwrap().append(
            &Tensor::full(555.0f32, (1, 1, 1, 1), &Device::Cpu)?,
            &Tensor::full(-555.0f32, (1, 1, 1, 1), &Device::Cpu)?,
        )?;

        let key = super::Tokens::from(vec![7u32, 8, 9, 10]);
        let cached_k = mgr.caches.get(&key).unwrap().cache[0]
            .as_ref()
            .unwrap()
            .k()?
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(cached_k, expected_k);
        Ok(())
    }

    fn test_recurrent_snapshot(offset: usize) -> hanzo_ml::Result<RecurrentStateSnapshot> {
        Ok(RecurrentStateSnapshot {
            conv_state: Tensor::full(offset as f32, (1, 2, 3), &Device::Cpu)?,
            recurrent_state: Tensor::full(offset as f32, (1, 1, 2, 2), &Device::Cpu)?,
            seqlen_offset: offset,
        })
    }

    #[test]
    fn paged_recurrent_prefix_reuses_exact_1248_boundary_after_demand_capture(
    ) -> hanzo_ml::Result<()> {
        use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

        const BLOCK_SIZE: usize = 32;
        const SHARED_LEN: usize = 1248; // 39 * 32
        const PROMPT_LEN: usize = 1310; // 40 * 32 + 30

        let mut mgr = PrefixCacheManagerV2::new(8, false, true);
        let scope = super::RecurrentPrefixScope {
            model_fingerprint: 0x2e06_0001,
            quantization: Some("gguf:Q4_K_M|kv:F8E4M3".into()),
            adapter: None,
            cache_salt: Some("tenant-alpha".into()),
        };
        let extra = salt_keys(scope.cache_salt.as_deref());

        let req1: Vec<u32> = (0..PROMPT_LEN as u32).collect();
        let mut req2 = req1.clone();
        // Diverge after the 1,248-token shared system prompt (inside block 39: 1248..1280).
        for tok in &mut req2[SHARED_LEN..] {
            *tok += 100_000;
        }
        let mut req3 = req1.clone();
        for tok in &mut req3[SHARED_LEN..] {
            *tok += 200_000;
        }

        let hashes1 = compute_block_hashes(&req1, BLOCK_SIZE, &[], &extra);
        let hashes2 = compute_block_hashes(&req2, BLOCK_SIZE, &[], &extra);
        let hashes3 = compute_block_hashes(&req3, BLOCK_SIZE, &[], &extra);
        assert_eq!(hashes1.len(), 40);
        assert_eq!(hashes1[..39], hashes2[..39]);
        assert_ne!(hashes1[39], hashes2[39]);

        // Request 1 only snapshots at aligned=1280 (block 40).
        mgr.add_paged_recurrent_prefix(
            scope.clone(),
            hashes1[..40].to_vec(),
            vec![test_recurrent_snapshot(1280)?],
        );

        // Request 2 hits KV prefix cache at 1248 (39 blocks) -> initial miss at <= 39 blocks.
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&scope, &hashes2[..39])
            .is_none());

        // Demand-driven fallback prefill of Request 2 captures both the shared 1248 boundary
        // (block 39) and its own 1280 boundary (block 40).
        mgr.add_paged_recurrent_prefix(
            scope.clone(),
            hashes2[..39].to_vec(),
            vec![test_recurrent_snapshot(1248)?],
        );
        mgr.add_paged_recurrent_prefix(
            scope.clone(),
            hashes2[..40].to_vec(),
            vec![test_recurrent_snapshot(1280)?],
        );

        // Request 3 (same 1248-token prefix, new user suffix) hits exact snapshot at 39 blocks!
        let (matched_blocks, restored) = mgr
            .get_longest_paged_recurrent_prefix(&scope, &hashes3[..39])
            .expect("expected recurrent snapshot reuse at len=1248");
        assert_eq!(matched_blocks, 39);
        assert_eq!(restored[0].seqlen_offset, SHARED_LEN);
        Ok(())
    }

    #[test]
    fn paged_recurrent_prefix_strictly_isolates_tenant_model_adapter_quant_and_tokens(
    ) -> hanzo_ml::Result<()> {
        use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

        const BLOCK_SIZE: usize = 32;
        let mut mgr = PrefixCacheManagerV2::new(8, false, true);

        let base_scope = super::RecurrentPrefixScope {
            model_fingerprint: 0x1111_2222,
            quantization: Some("gguf:Q4_K_M|kv:F8E4M3".into()),
            adapter: Some("lora-a".into()),
            cache_salt: Some("tenant-a".into()),
        };
        let toks: Vec<u32> = (0..128u32).collect();
        let hashes = compute_block_hashes(
            &toks,
            BLOCK_SIZE,
            &[],
            &salt_keys(base_scope.cache_salt.as_deref()),
        );
        mgr.add_paged_recurrent_prefix(
            base_scope.clone(),
            hashes.clone(),
            vec![test_recurrent_snapshot(128)?],
        );

        // Positive control: identical scope and prefix tokens reuse the snapshot.
        let (matched, snaps) = mgr
            .get_longest_paged_recurrent_prefix(&base_scope, &hashes)
            .expect("matching scope+tokens must hit");
        assert_eq!(matched, 4);
        assert_eq!(snaps[0].seqlen_offset, 128);

        // 1. Mismatched tenant/session salt (even if caller accidentally passes same block hashes).
        let other_tenant = super::RecurrentPrefixScope {
            cache_salt: Some("tenant-b".into()),
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&other_tenant, &hashes)
            .is_none());
        let unsalted = super::RecurrentPrefixScope {
            cache_salt: None,
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&unsalted, &hashes)
            .is_none());

        // 2. Mismatched model / architecture fingerprint.
        let other_model = super::RecurrentPrefixScope {
            model_fingerprint: 0x9999_8888,
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&other_model, &hashes)
            .is_none());

        // 3. Mismatched LoRA / adapter.
        let other_adapter = super::RecurrentPrefixScope {
            adapter: Some("lora-b".into()),
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&other_adapter, &hashes)
            .is_none());
        let no_adapter = super::RecurrentPrefixScope {
            adapter: None,
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&no_adapter, &hashes)
            .is_none());

        // 4. Mismatched quantization / KV dtype.
        let other_quant = super::RecurrentPrefixScope {
            quantization: Some("gguf:Q8_0|kv:BF16".into()),
            ..base_scope.clone()
        };
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&other_quant, &hashes)
            .is_none());

        // 5. Mismatched prefix tokens (single token flipped in block 0).
        let mut altered_toks = toks.clone();
        altered_toks[0] ^= 1;
        let altered_hashes = compute_block_hashes(
            &altered_toks,
            BLOCK_SIZE,
            &[],
            &salt_keys(base_scope.cache_salt.as_deref()),
        );
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&base_scope, &altered_hashes)
            .is_none());

        // 6. evict_all_caches() (e.g. after ReIsq) clears paged recurrent snapshots.
        mgr.evict_all_caches()?;
        assert!(mgr
            .get_longest_paged_recurrent_prefix(&base_scope, &hashes)
            .is_none());
        Ok(())
    }

    #[test]
    fn switch_linear_adapter_salt_isolates_prefix_and_paged_caches() {
        use super::Tokens;
        use crate::memory::combine_cache_salt;
        use crate::models::zen7_adapters::normalize_adapter_sku;
        use crate::paged_attention::block_hash::{compute_block_hashes, salt_keys};

        let prompt: Vec<u32> = (1..=64).collect();
        let make_salt = |user_salt: Option<&str>, adapter: Option<&str>| -> Option<String> {
            let base = user_salt.map(str::to_string);
            match adapter {
                Some(sku) => {
                    let norm = normalize_adapter_sku(sku);
                    combine_cache_salt(base, Some(format!("switch_adapter:{norm}")))
                }
                None => base,
            }
        };

        let base_salt = make_salt(None, None);
        let coder_salt = make_salt(None, Some("zen7-coder"));
        let coder_org_salt = make_salt(None, Some("zenlm/ZEN7-CODER"));
        let cyber_salt = make_salt(None, Some("zen7-cyber"));

        // Equivalent normalized SKU aliases share cache salt; base / coder / cyber are isolated.
        assert_eq!(coder_salt, coder_org_salt);
        assert_ne!(base_salt, coder_salt);
        assert_ne!(base_salt, cyber_salt);
        assert_ne!(coder_salt, cyber_salt);

        let tok_base = Tokens::new(base_salt.as_deref(), &prompt);
        let tok_coder = Tokens::new(coder_salt.as_deref(), &prompt);
        let tok_coder_org = Tokens::new(coder_org_salt.as_deref(), &prompt);
        let tok_cyber = Tokens::new(cyber_salt.as_deref(), &prompt);

        assert_eq!(tok_base.shared_prefix_len(&tok_coder), 0);
        assert_eq!(tok_base.shared_prefix_len(&tok_cyber), 0);
        assert_eq!(tok_coder.shared_prefix_len(&tok_cyber), 0);
        assert_eq!(tok_coder.shared_prefix_len(&tok_coder_org), prompt.len());

        // Paged attention block hashes must also diverge across base, coder, and cyber.
        let h_base = compute_block_hashes(&prompt, 16, &[], &salt_keys(base_salt.as_deref()));
        let h_coder = compute_block_hashes(&prompt, 16, &[], &salt_keys(coder_salt.as_deref()));
        let h_cyber = compute_block_hashes(&prompt, 16, &[], &salt_keys(cyber_salt.as_deref()));
        assert_ne!(h_base, h_coder);
        assert_ne!(h_base, h_cyber);
        assert_ne!(h_coder, h_cyber);
    }
}

#[cfg(test)]
mod speculative_encoding_prefix_tests {
    use super::*;

    #[test]
    fn multi_turn_prefix_reuse_exceeds_95_percent_for_looped_and_non_looped() {
        // 20-turn conversation sharing a 4000-token system/repo prefix + 100 new tokens per turn.
        let base_prefix: Vec<u32> = (1..=4000).collect();

        // Non-looped salt = None
        let mut prev_tokens = Tokens::new(None, &base_prefix);
        let mut total_prompt_tokens = 0usize;
        let mut total_reused_tokens = 0usize;
        for turn in 1..=20u32 {
            let mut next_toks = prev_tokens.toks.clone();
            next_toks.extend((0..100).map(|i| 10_000 + turn * 100 + i));
            let cur = Tokens::new(None, &next_toks);
            let reused = prev_tokens.shared_prefix_len(&cur);
            total_prompt_tokens += cur.toks.len();
            total_reused_tokens += reused;
            prev_tokens = cur;
        }
        let non_looped_hit = total_reused_tokens as f64 / total_prompt_tokens as f64;
        assert!(
            non_looped_hit > 0.95,
            "non-looped multi-turn prefix reuse {non_looped_hit:.4} must exceed 0.95"
        );

        // Looped salt = Some("passes=3"): identical pass count reuses >95%, different salt isolates cleanly (0).
        let mut prev_loop = Tokens::new(Some("passes=3"), &base_prefix);
        let mut loop_total = 0usize;
        let mut loop_reused = 0usize;
        for turn in 1..=20u32 {
            let mut next_toks = prev_loop.toks.clone();
            next_toks.extend((0..100).map(|i| 20_000 + turn * 100 + i));
            let cur = Tokens::new(Some("passes=3"), &next_toks);
            let cross_pass = Tokens::new(Some("passes=9"), &next_toks);
            assert_eq!(prev_loop.shared_prefix_len(&cross_pass), 0);
            let reused = prev_loop.shared_prefix_len(&cur);
            loop_total += cur.toks.len();
            loop_reused += reused;
            prev_loop = cur;
        }
        let looped_hit = loop_reused as f64 / loop_total as f64;
        assert!(
            looped_hit > 0.95,
            "looped multi-turn prefix reuse {looped_hit:.4} must exceed 0.95"
        );
    }

    #[test]
    fn paged_recurrent_prefix_shares_host_tiered_arc_zero_copy_across_10_users() -> Result<()> {
        use crate::paged_attention::block_hash::compute_block_hashes;
        use hanzo_ml::Tensor;

        let mut mgr =
            PrefixCacheManagerV2::new(8, false, true).with_host_tiered_recurrent_prefixes(true);
        let scope = RecurrentPrefixScope {
            model_fingerprint: 0x7777,
            quantization: Some("nvfp4|kv:F8E4M3".into()),
            adapter: None,
            cache_salt: Some("shared-repo".into()),
        };
        let toks: Vec<u32> = (1..=128).collect();
        let hashes = compute_block_hashes(&toks, 16, &[], &[]);
        let snap = vec![RecurrentStateSnapshot {
            conv_state: Tensor::full(1.0f32, (1, 16, 4), &Device::Cpu)?,
            recurrent_state: Tensor::full(2.0f32, (1, 4, 8, 8), &Device::Cpu)?,
            seqlen_offset: 128,
        }];
        mgr.add_paged_recurrent_prefix(scope.clone(), hashes.clone(), snap);
        assert_eq!(mgr.paged_recurrent_gpu_bytes(), 0);
        assert!(mgr.paged_recurrent_host_bytes() > 0);

        // 10 concurrent users receive zero-copy Arc handles to the exact same host buffer.
        let mut refs = Vec::with_capacity(10);
        for _ in 0..10 {
            let (matched, shared) = mgr
                .get_longest_paged_recurrent_prefix_shared(&scope, &hashes)
                .expect("prefix hit");
            assert_eq!(matched, hashes.len());
            refs.push(shared);
        }
        let first_ptr = Arc::as_ptr(&refs[0]);
        for r in &refs[1..] {
            assert_eq!(Arc::as_ptr(r), first_ptr);
        }
        // 10 live user handles + 1 resident in PrefixCacheManagerV2 = 11.
        assert_eq!(Arc::strong_count(&refs[0]), 11);
        Ok(())
    }
}
