//! Native Rust **Zen 8** Runtime: `TTT-E2E` Online Fast-Weight Adaptation +
//! `DeltaProduct` Rank-`k` Householder Recurrent State Transition.
//!
//! 100% opt-in (`Zen8RuntimeConfig::default().enabled == false`): existing Zen 7 checkpoints and
//! inference paths remain completely unchanged and zero-overhead unless explicitly activated via
//! [`Zen8RuntimeConfig`] or `HANZO_ZEN8_*` environment variables.

pub mod deltaproduct;
pub mod gdn_hook;
pub mod ttt_e2e;

use std::sync::{OnceLock, RwLock};

use hanzo_ml::{Device, Result};
use serde::{Deserialize, Serialize};

use crate::kv_cache::RecurrentStateSnapshot;

pub use deltaproduct::{
    DeltaProductConfig, DeltaProductSnapshot, DeltaProductState, DeltaProductStepReport,
    DeltaProductWrite,
};
pub use gdn_hook::{Zen8GdnForwardHook, Zen8GdnHookSnapshot, Zen8GdnLayerReport};
pub use ttt_e2e::{
    KaiEntropyGateDecision, TttE2eAdaptReport, TttE2eConfig, TttE2eFastWeights, TttE2eGradients,
    TttE2eSnapshot,
};

/// Master opt-in environment variable activating the Zen 8 runtime (`1` / `true`). Default OFF.
pub const ENV_HANZO_ZEN8_ENABLED: &str = "HANZO_ZEN8_ENABLED";
/// Environment variable overriding `DeltaProductConfig::rank_k` (e.g. `2` or `4`).
pub const ENV_HANZO_ZEN8_DELTAPRODUCT_RANK: &str = "HANZO_ZEN8_DELTAPRODUCT_RANK";
/// Environment variable overriding `TttE2eConfig::inner_steps` (`K`).
pub const ENV_HANZO_ZEN8_TTT_E2E_STEPS: &str = "HANZO_ZEN8_TTT_E2E_STEPS";
/// Environment variable overriding `TttE2eConfig::kai_entropy_threshold` (`(0.0, 1.0]`).
pub const ENV_HANZO_ZEN8_KAI_ENTROPY_THRESHOLD: &str = "HANZO_ZEN8_KAI_ENTROPY_THRESHOLD";

/// Runtime activation surface allowing any Zen 7 / Zen 8 checkpoint to opt into online
/// `TTT-E2E` fast-weight adaptation and/or rank-`k` `DeltaProduct` GDN recurrent transitions
/// without impacting baseline Zen 7 inference when disabled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Zen8RuntimeConfig {
    /// Master opt-in switch (`false` by default -> bit-identical Zen 7 behavior).
    pub enabled: bool,
    /// Optional `TTT-E2E` online fast-weight overlay configuration.
    pub ttt_e2e: Option<TttE2eConfig>,
    /// Optional rank-`k` Householder `DeltaProduct` GDN recurrent transition configuration.
    pub deltaproduct: Option<DeltaProductConfig>,
    /// Number of recurrent GDN layers managed by [`Zen8SessionRuntime`] when `deltaproduct` is set.
    pub num_recurrent_layers: usize,
}

impl Default for Zen8RuntimeConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl Zen8RuntimeConfig {
    /// Disabled runtime configuration (strictly zero overhead on Zen 7 inference).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ttt_e2e: None,
            deltaproduct: None,
            num_recurrent_layers: 0,
        }
    }

    /// Compact enabled Zen 8 runtime preset (`TTT-E2E` + rank-2 `DeltaProduct`).
    pub fn zen8_default() -> Self {
        Self {
            enabled: true,
            ttt_e2e: Some(TttE2eConfig::default()),
            deltaproduct: Some(DeltaProductConfig::default()),
            num_recurrent_layers: 1,
        }
    }

    /// Production Zen 8 35B checkpoint preset (`30` GDN layers with rank-2 `DeltaProduct` +
    /// `d_model = 2048` `TTT-E2E` fast-weight overlay).
    pub fn zen8_35b() -> Self {
        Self {
            enabled: true,
            ttt_e2e: Some(TttE2eConfig::zen8_35b()),
            deltaproduct: Some(DeltaProductConfig::zen8_gdn_35b()),
            num_recurrent_layers: 30,
        }
    }

    /// Parse opt-in runtime configuration from `HANZO_ZEN8_*` environment variables.
    /// Returns [`Self::disabled`] when `HANZO_ZEN8_ENABLED` is unset or falsy.
    pub fn from_env() -> Self {
        let enabled = std::env::var(ENV_HANZO_ZEN8_ENABLED).ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        if !enabled {
            return Self::disabled();
        }
        let mut ttt_cfg = TttE2eConfig::default();
        if let Ok(raw) = std::env::var(ENV_HANZO_ZEN8_TTT_E2E_STEPS) {
            if let Ok(k) = raw.trim().parse::<usize>() {
                ttt_cfg.inner_steps = k;
            }
        }
        if let Ok(raw) = std::env::var(ENV_HANZO_ZEN8_KAI_ENTROPY_THRESHOLD) {
            if let Ok(th) = raw.trim().parse::<f64>() {
                if th.is_finite() && th > 0.0 && th <= 1.0 {
                    ttt_cfg.kai_entropy_threshold = th;
                }
            }
        }
        let mut dp_cfg = DeltaProductConfig::default();
        if let Ok(raw) = std::env::var(ENV_HANZO_ZEN8_DELTAPRODUCT_RANK) {
            if let Ok(rank_k) = raw.trim().parse::<usize>() {
                if (1..=16).contains(&rank_k) {
                    dp_cfg.rank_k = rank_k;
                }
            }
        }
        Self {
            enabled: true,
            ttt_e2e: Some(ttt_cfg),
            deltaproduct: Some(dp_cfg),
            num_recurrent_layers: 1,
        }
    }

    /// Validate all active sub-configurations.
    pub fn validate(&self) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if let Some(ref ttt) = self.ttt_e2e {
            ttt.validate()?;
        }
        if let Some(ref dp) = self.deltaproduct {
            dp.validate()?;
        }
        Ok(())
    }

    /// Whether `TTT-E2E` fast-weight adaptation is active.
    #[inline]
    pub fn ttt_e2e_active(&self) -> bool {
        self.enabled && self.ttt_e2e.is_some()
    }

    /// Whether rank-`k` `DeltaProduct` transitions are active.
    #[inline]
    pub fn deltaproduct_active(&self) -> bool {
        self.enabled && self.deltaproduct.is_some()
    }
}

fn global_zen8_runtime_slot() -> &'static RwLock<Zen8RuntimeConfig> {
    static GLOBAL_ZEN8_RUNTIME: OnceLock<RwLock<Zen8RuntimeConfig>> = OnceLock::new();
    GLOBAL_ZEN8_RUNTIME.get_or_init(|| RwLock::new(Zen8RuntimeConfig::from_env()))
}

/// Read the active process-wide [`Zen8RuntimeConfig`] (defaults to disabled unless opted in).
pub fn active_zen8_runtime_config() -> Zen8RuntimeConfig {
    global_zen8_runtime_slot()
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| Zen8RuntimeConfig::disabled())
}

/// Programmatically override the active process-wide [`Zen8RuntimeConfig`] (validates before
/// installing). Pass `Zen8RuntimeConfig::disabled()` to restore default Zen 7 behavior.
pub fn set_zen8_runtime_config_override(cfg: Zen8RuntimeConfig) -> Result<()> {
    cfg.validate()?;
    if let Ok(mut slot) = global_zen8_runtime_slot().write() {
        *slot = cfg;
    }
    Ok(())
}

/// Combined transactional snapshot of a [`Zen8SessionRuntime`] (`TTT-E2E` fast weights +
/// all per-layer `DeltaProduct` recurrent states).
#[derive(Debug, Clone, PartialEq)]
pub struct Zen8SessionSnapshot {
    pub ttt_e2e: Option<TttE2eSnapshot>,
    pub deltaproduct_layers: Vec<DeltaProductSnapshot>,
}

/// Per-session Zen 8 runtime container pairing an optional [`TttE2eFastWeights`] overlay with
/// per-layer [`DeltaProductState`] banks.
#[derive(Debug, Clone)]
pub struct Zen8SessionRuntime {
    cfg: Zen8RuntimeConfig,
    pub ttt_e2e: Option<TttE2eFastWeights>,
    pub deltaproduct_layers: Vec<DeltaProductState>,
}

impl Zen8SessionRuntime {
    /// Instantiate a per-session Zen 8 runtime from `cfg`.
    /// When `cfg.enabled == false`, allocates zero fast-weight or recurrent buffers.
    pub fn new(cfg: Zen8RuntimeConfig) -> Result<Self> {
        cfg.validate()?;
        if !cfg.enabled {
            return Ok(Self {
                cfg,
                ttt_e2e: None,
                deltaproduct_layers: Vec::new(),
            });
        }
        let ttt_e2e = match &cfg.ttt_e2e {
            Some(c) => Some(TttE2eFastWeights::new(c.clone())?),
            None => None,
        };
        let mut deltaproduct_layers = Vec::new();
        if let Some(ref dp_cfg) = cfg.deltaproduct {
            let n_layers = cfg.num_recurrent_layers.max(1);
            deltaproduct_layers.reserve(n_layers);
            for _ in 0..n_layers {
                deltaproduct_layers.push(DeltaProductState::new(dp_cfg.clone())?);
            }
        }
        Ok(Self {
            cfg,
            ttt_e2e,
            deltaproduct_layers,
        })
    }

    #[inline]
    pub fn config(&self) -> &Zen8RuntimeConfig {
        &self.cfg
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// Capture an atomic bit-exact snapshot of both `TTT-E2E` fast weights and all
    /// `DeltaProduct` recurrent layers.
    pub fn snapshot(&self) -> Zen8SessionSnapshot {
        Zen8SessionSnapshot {
            ttt_e2e: self.ttt_e2e.as_ref().map(TttE2eFastWeights::snapshot),
            deltaproduct_layers: self
                .deltaproduct_layers
                .iter()
                .map(DeltaProductState::snapshot)
                .collect(),
        }
    }

    /// Atomically roll back both `TTT-E2E` fast weights and all `DeltaProduct` recurrent layers
    /// to a captured [`Zen8SessionSnapshot`] (`0.0` drift).
    pub fn rollback(&mut self, snap: &Zen8SessionSnapshot) -> Result<()> {
        if self.deltaproduct_layers.len() != snap.deltaproduct_layers.len() {
            hanzo_ml::bail!(
                "Zen8SessionRuntime::rollback: layer count mismatch ({} vs {})",
                self.deltaproduct_layers.len(),
                snap.deltaproduct_layers.len()
            );
        }
        if let (Some(ref mut fw), Some(ref fw_snap)) = (&mut self.ttt_e2e, &snap.ttt_e2e) {
            fw.rollback(fw_snap)?;
        }
        for (layer, lsnap) in self
            .deltaproduct_layers
            .iter_mut()
            .zip(snap.deltaproduct_layers.iter())
        {
            layer.restore(lsnap)?;
        }
        Ok(())
    }

    /// Export all `DeltaProduct` layer states as GDN prefix-cache [`RecurrentStateSnapshot`]s
    /// for seamless storage/walk-back in `PrefixCacheManagerV2`.
    pub fn export_gdn_prefix_snapshots(
        &self,
        device: &Device,
    ) -> Result<Vec<RecurrentStateSnapshot>> {
        self.deltaproduct_layers
            .iter()
            .map(|layer| layer.snapshot().to_recurrent_state_snapshot(None, device))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen8_runtime_config_default_disabled_and_opt_in_session() -> Result<()> {
        // Default must be disabled so existing Zen 7 inference is completely unaffected
        let default_cfg = Zen8RuntimeConfig::default();
        assert!(!default_cfg.enabled);
        assert!(!default_cfg.ttt_e2e_active());
        assert!(!default_cfg.deltaproduct_active());
        let disabled_session = Zen8SessionRuntime::new(default_cfg)?;
        assert!(!disabled_session.is_enabled());
        assert!(disabled_session.ttt_e2e.is_none());
        assert!(disabled_session.deltaproduct_layers.is_empty());

        // Opt-in Zen 8 session wires both TTT-E2E and multi-layer DeltaProduct cleanly
        let cfg = Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: Some(TttE2eConfig {
                d_model: 8,
                d_hidden: 8,
                inner_steps: 4,
                ..TttE2eConfig::default()
            }),
            deltaproduct: Some(DeltaProductConfig::rank2(2, 8, 8)),
            num_recurrent_layers: 3,
        };
        let mut session = Zen8SessionRuntime::new(cfg)?;
        assert!(session.is_enabled());
        assert!(session.ttt_e2e.is_some());
        assert_eq!(session.deltaproduct_layers.len(), 3);

        let snap0 = session.snapshot();
        let k = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let v = vec![0.5; 8];
        for layer in &mut session.deltaproduct_layers {
            let writes = vec![
                vec![DeltaProductWrite {
                    key: &k,
                    value: &v,
                    beta: 1.0,
                }];
                2
            ];
            layer.step_uniform_alpha(0.99, &writes, None)?;
        }
        let gdn_snaps = session.export_gdn_prefix_snapshots(&Device::Cpu)?;
        assert_eq!(gdn_snaps.len(), 3);
        assert!(gdn_snaps.iter().all(|s| s.seqlen_offset == 1));

        session.rollback(&snap0)?;
        assert!(session
            .deltaproduct_layers
            .iter()
            .all(|l| l.seqlen_offset() == 0));
        Ok(())
    }
}
