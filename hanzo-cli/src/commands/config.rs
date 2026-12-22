//! Run hanzo-cli from a full TOML configuration.

use anyhow::Result;
use tracing::info;

use hanzo_engine::initialize_logging;
use hanzo_server_core::{
    decisions::KaiRuntime,
    router::RouterBuilder,
    server::{ModelConfig, ServerBuilder},
};

use crate::args::{MatformerSelection, RuntimeOptions};
use crate::commands::run::interactive_mode;
#[cfg(feature = "code-execution")]
use crate::commands::serve::build_code_exec_config;
use crate::commands::serve::{
    apply_agent_mode, convert_to_model_selected, default_sandbox_profile, extract_sandbox_settings,
    load_mcp_config, log_agent_runtime, log_api_surfaces, start_advertiser, validate_agent_options,
};
use crate::config::{load_cli_config, CliConfig};
use crate::embed::EmbeddedServerHandle;
use crate::ui::build_ui_router;

/// Execute the CLI using a TOML configuration file.
pub async fn run_from_config(path: std::path::PathBuf) -> Result<()> {
    initialize_logging();

    let config = load_cli_config(&path)?;

    match config {
        CliConfig::Serve(cfg) => start_serve_config(*cfg).await?.wait_for_signal().await,
        CliConfig::Run(cfg) => run_run_config(*cfg).await,
    }
}

pub(crate) async fn start_serve_config(
    cfg: crate::config::ServeConfig,
) -> Result<EmbeddedServerHandle> {
    let crate::config::ServeConfig {
        global,
        mut runtime,
        server,
        paged_attn,
        sandbox,
        models,
        default_model_id,
        kai,
    } = cfg;

    let global = global.to_global_options()?;
    let defaults = server.defaults.clone().validated()?;
    if defaults.has_served_names() {
        anyhow::bail!(
            "served_name names the one model `hanzo serve` loads; a config names each model with its model_id"
        );
    }
    apply_agent_mode(&mut runtime);
    validate_agent_options(&runtime)?;
    let (prompt_lookup_ngram, gamma) = prompt_lookup(&runtime)?;
    log_agent_runtime(&runtime, server.max_tool_rounds);

    let (
        paged_attn,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        paged_ctxt_len,
        paged_attn_block_size,
        paged_cache_type,
    ) = paged_attn.into_builder_flags();

    let (model_configs, cpu) = build_model_configs(&models, &runtime, &global.token_source).await?;

    let mut builder = ServerBuilder::new()
        .with_max_seqs_optional(runtime.max_seqs)
        .with_no_kv_cache(runtime.no_kv_cache)
        .with_token_source(global.token_source)
        .with_interactive_mode(false)
        .with_prefix_cache_n(runtime.prefix_cache_n)
        .set_paged_attn(paged_attn)
        .with_cpu(cpu)
        .with_enable_search(runtime.enable_search)
        .with_seed_optional(global.seed)
        .with_log_optional(global.log.as_ref().map(|p| p.to_string_lossy().to_string()))
        .with_chat_template_optional(
            runtime
                .chat_template
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
        )
        .with_jinja_explicit_optional(
            runtime
                .jinja_explicit
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
        )
        .with_paged_attn_gpu_mem_optional(paged_attn_gpu_mem)
        .with_paged_attn_gpu_mem_usage_optional(paged_attn_gpu_mem_usage)
        .with_paged_ctxt_len_optional(paged_ctxt_len)
        .with_paged_attn_block_size_optional(paged_attn_block_size)
        .with_prefill_chunk_size_optional(runtime.prefill_chunk_size)
        .with_mtp_config_optional(runtime.mtp_config())
        .with_prompt_lookup_optional(prompt_lookup_ngram, gamma)
        .with_sa_bypass_threshold_optional(runtime.sa_bypass_threshold)
        .with_dflash_optional(runtime.dflash.clone(), runtime.dflash_block_size)
        .with_no_dflash(runtime.no_dflash)
        .with_lsa_optional(runtime.lsa_config())
        .with_no_lsa(runtime.no_lsa)
        .with_qsa_sliding_window_optional(runtime.qsa_sliding_window_config())
        .with_zen8_ttt_optional(runtime.zen8_ttt_config())
        .with_paged_attn_cache_type(paged_cache_type);

    for config in model_configs {
        builder = builder.add_model_config(config);
    }

    if let Some(default_model_id) = default_model_id.clone() {
        builder = builder.with_default_model_id(default_model_id);
    }

    let sandbox_profile = default_sandbox_profile(&runtime);

    if let Some(model) = runtime.search_embedding_model {
        builder = builder.with_search_embedding_model(model.into());
    }

    let mcp_client_config = load_mcp_config(runtime.mcp_config.as_deref())?;
    builder = builder.with_mcp_config_optional(mcp_client_config);

    let sandbox_policy = extract_sandbox_settings(sandbox, sandbox_profile);

    #[cfg(feature = "code-execution")]
    {
        builder = builder
            .with_code_exec_config_optional(build_code_exec_config(&runtime, sandbox_policy));
    }
    #[cfg(not(feature = "code-execution"))]
    let _ = sandbox_policy;

    let hanzo = builder.build().await?;
    let hanzo_for_ui = hanzo.clone();
    let hanzo_for_mdns = hanzo.clone();
    let hanzo_for_handle = hanzo.clone();

    let default_zen7_model = default_model_id
        .clone()
        .or_else(|| hanzo.get_default_model_id().ok().flatten());
    let kai_cfg = resolve_config_kai(
        kai,
        server.no_ui,
        is_managed_by_hanzod(),
        cpu,
        server.port,
        default_zen7_model,
    );
    let kai_runtime = if kai_cfg.is_enabled() {
        let rt = tokio::task::spawn_blocking(move || KaiRuntime::load(&kai_cfg)).await??;
        let ids: Vec<&str> = rt.models().iter().map(|m| m.id.as_str()).collect();
        info!(
            "Kai in-process decisions loaded from {}: [{}]",
            rt.library_path().display(),
            ids.join(", ")
        );
        Some(rt)
    } else {
        None
    };
    let kai_model_ids: Vec<String> = kai_runtime
        .as_ref()
        .map(|rt| rt.models().iter().map(|m| m.id.clone()).collect())
        .unwrap_or_default();

    let mut app = RouterBuilder::new()
        .with_hanzo(hanzo)
        .with_max_tool_rounds_optional(server.max_tool_rounds)
        .with_tool_dispatch_url_optional(server.tool_dispatch_url.clone())
        .with_defaults(defaults)
        .with_kai_optional(kai_runtime)
        .build()
        .await?;

    if !server.no_ui {
        let enable_code_execution = {
            #[cfg(feature = "code-execution")]
            {
                runtime.enable_code_execution
            }
            #[cfg(not(feature = "code-execution"))]
            {
                false
            }
        };
        let ui_router = build_ui_router(
            hanzo_for_ui,
            runtime.enable_search,
            runtime.search_embedding_model.map(|m| m.into()),
            enable_code_execution,
            server.tool_dispatch_url.clone(),
        )
        .await?;
        app = app.nest("/ui", ui_router);
        info!("UI available at http://{}:{}/ui", server.host, server.port);
    }

    let listener =
        tokio::net::TcpListener::bind(format!("{}:{}", server.host, server.port)).await?;
    let bound_port = listener.local_addr()?.port();

    info!("Server listening on http://{}:{}", server.host, bound_port);
    log_api_surfaces(&server.host, bound_port);

    let advertiser = start_advertiser(&server, bound_port, hanzo_for_mdns, kai_model_ids.clone());

    EmbeddedServerHandle::spawn(
        server.host,
        listener,
        app,
        hanzo_for_handle,
        kai_model_ids,
        advertiser,
    )
}

async fn run_run_config(cfg: crate::config::RunConfig) -> Result<()> {
    let crate::config::RunConfig {
        global,
        mut runtime,
        paged_attn,
        sandbox,
        models,
        thinking,
    } = cfg;

    let global = global.to_global_options()?;
    apply_agent_mode(&mut runtime);
    validate_agent_options(&runtime)?;
    let (prompt_lookup_ngram, gamma) = prompt_lookup(&runtime)?;
    log_agent_runtime(&runtime, None);

    let (
        paged_attn,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        paged_ctxt_len,
        paged_attn_block_size,
        paged_cache_type,
    ) = paged_attn.into_builder_flags();

    let (model_configs, cpu) = build_model_configs(&models, &runtime, &global.token_source).await?;

    let mut builder = ServerBuilder::new()
        .with_max_seqs_optional(runtime.max_seqs)
        .with_no_kv_cache(runtime.no_kv_cache)
        .with_token_source(global.token_source)
        .with_interactive_mode(true)
        .with_prefix_cache_n(runtime.prefix_cache_n)
        .set_paged_attn(paged_attn)
        .with_cpu(cpu)
        .with_enable_search(runtime.enable_search)
        .with_seed_optional(global.seed)
        .with_log_optional(global.log.as_ref().map(|p| p.to_string_lossy().to_string()))
        .with_chat_template_optional(
            runtime
                .chat_template
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
        )
        .with_jinja_explicit_optional(
            runtime
                .jinja_explicit
                .as_ref()
                .map(|p| p.to_string_lossy().to_string()),
        )
        .with_paged_attn_gpu_mem_optional(paged_attn_gpu_mem)
        .with_paged_attn_gpu_mem_usage_optional(paged_attn_gpu_mem_usage)
        .with_paged_ctxt_len_optional(paged_ctxt_len)
        .with_paged_attn_block_size_optional(paged_attn_block_size)
        .with_prefill_chunk_size_optional(runtime.prefill_chunk_size)
        .with_mtp_config_optional(runtime.mtp_config())
        .with_prompt_lookup_optional(prompt_lookup_ngram, gamma)
        .with_sa_bypass_threshold_optional(runtime.sa_bypass_threshold)
        .with_dflash_optional(runtime.dflash.clone(), runtime.dflash_block_size)
        .with_no_dflash(runtime.no_dflash)
        .with_lsa_optional(runtime.lsa_config())
        .with_no_lsa(runtime.no_lsa)
        .with_qsa_sliding_window_optional(runtime.qsa_sliding_window_config())
        .with_zen8_ttt_optional(runtime.zen8_ttt_config())
        .with_paged_attn_cache_type(paged_cache_type);

    for config in model_configs {
        builder = builder.add_model_config(config);
    }

    let sandbox_profile = default_sandbox_profile(&runtime);

    if let Some(model) = runtime.search_embedding_model {
        builder = builder.with_search_embedding_model(model.into());
    }

    let mcp_client_config = load_mcp_config(runtime.mcp_config.as_deref())?;
    builder = builder.with_mcp_config_optional(mcp_client_config);

    let sandbox_policy = extract_sandbox_settings(sandbox, sandbox_profile);

    #[cfg(feature = "code-execution")]
    {
        builder = builder
            .with_code_exec_config_optional(build_code_exec_config(&runtime, sandbox_policy));
    }
    #[cfg(not(feature = "code-execution"))]
    let _ = sandbox_policy;

    let hanzo = builder.build().await?;

    #[cfg(feature = "code-execution")]
    let do_code_exec = runtime.enable_code_execution;
    #[cfg(not(feature = "code-execution"))]
    let do_code_exec = false;

    info!("Model(s) loaded, starting interactive mode...");

    interactive_mode(
        hanzo.clone(),
        runtime.enable_search,
        do_code_exec,
        runtime.code_exec_permission.into(),
        thinking,
    )
    .await;

    Ok(())
}

/// Most draft tokens one verify step may carry: the step feeds the last accepted token plus
/// `gamma` drafts, and the DSL verify trail (`DSL_GDN_VERIFY_MAX_TOKENS`) holds 8.
const MAX_GAMMA: usize = 7;

/// The prompt-lookup drafter `[runtime]` asks for, as the `(prompt_lookup_ngram, gamma)` pair
/// `--prompt-lookup-ngram N --gamma G` hands the builder. A gamma past [`MAX_GAMMA`] is refused.
fn prompt_lookup(runtime: &RuntimeOptions) -> Result<(Option<usize>, usize)> {
    let gamma = runtime.gamma();
    if gamma > MAX_GAMMA {
        anyhow::bail!(
            "[runtime] gamma = {gamma} exceeds {MAX_GAMMA}: a verify step carries the last accepted \
             token plus gamma drafts, and the DSL verify trail holds {} tokens",
            MAX_GAMMA + 1
        );
    }
    Ok((runtime.prompt_lookup_ngram, gamma))
}

async fn build_model_configs(
    models: &[crate::config::ModelEntry],
    runtime: &RuntimeOptions,
    token_source: &hanzo_engine::TokenSource,
) -> Result<(Vec<ModelConfig>, bool)> {
    let mut cpu_setting: Option<bool> = None;
    let mut configs = Vec::new();

    for entry in models {
        if let Some(cpu) = entry.device.cpu {
            match cpu_setting {
                None => cpu_setting = Some(cpu),
                Some(existing) if existing != cpu => {
                    anyhow::bail!(
                        "cpu must be consistent across all models (found both true and false)"
                    );
                }
                _ => {}
            }
        }
    }

    let cpu = cpu_setting.unwrap_or(false);

    for entry in models {
        let mut model_type = crate::args::resolve_zen_model(entry.to_model_type(cpu))?;
        let matformer = MatformerSelection {
            config_path: entry
                .matformer_config_path
                .clone()
                .or_else(|| runtime.matformer_config_path.clone()),
            slice_name: entry
                .matformer_slice_name
                .clone()
                .or_else(|| runtime.matformer_slice_name.clone()),
        };
        crate::commands::serve::apply_quant_resolution(&mut model_type, token_source, &matformer)
            .await?;
        let model_selected = convert_to_model_selected(&model_type, &matformer)?;

        let resolved_loader_id = crate::commands::serve::model_id_of(&model_type);
        let primary_key = entry
            .alias
            .clone()
            .unwrap_or_else(|| entry.model_id.clone());
        let mut config = ModelConfig::new(primary_key, model_selected);
        if let Some(alias) = entry.alias.as_ref() {
            config = config.with_alias(alias.clone());
        } else if resolved_loader_id != entry.model_id {
            config = config.with_alias(entry.model_id.clone());
        }

        if let Some(chat_template) = entry.chat_template.as_ref() {
            config = config.with_chat_template(chat_template.to_string_lossy().to_string());
        }

        if let Some(jinja_explicit) = entry.jinja_explicit.as_ref() {
            config = config.with_jinja_explicit(jinja_explicit.to_string_lossy().to_string());
        }

        if let Some(device_layers) = entry.device.device_layers.clone() {
            config = config.with_num_device_layers(device_layers);
        }

        if let Some(isq) = crate::commands::serve::extract_isq_setting(&model_type) {
            config = config.with_in_situ_quant(isq);
        }

        configs.push(config);
    }

    Ok((configs, cpu))
}

fn is_managed_by_hanzod() -> bool {
    std::env::var("HANZO_MANAGED_BY_HANZOD")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(false)
}

/// Resolve Kai runtime configuration for `hanzo-engine from-config`.
///
/// Unlike interactive `hanzo serve`, `from-config` is declarative and frequently spawned as a
/// child process by `hanzod` (which owns Kai on `:8082` and exports `HANZO_KAI_MODELS` /
/// `HANZO_KAI_ADDR` in its environment). Inheriting `HANZO_KAI_*` env vars unconditionally causes
/// double-loading Kai models and crashing with `EADDRINUSE` on `:8082`.
///
/// Rules:
/// - Only enable Kai in `from-config` when `[kai]` is explicitly configured in the TOML.
/// - Never inherit `HANZO_KAI_*` env vars when `[kai]` is empty, or when `managed_by_hanzod` or
///   `no_ui` indicates `hanzod` already owns Kai.
pub(crate) fn resolve_config_kai(
    kai: hanzo_server_core::decisions::KaiConfig,
    no_ui: bool,
    managed_by_hanzod: bool,
    cpu: bool,
    server_port: u16,
    default_zen7_model: Option<String>,
) -> hanzo_server_core::decisions::KaiConfig {
    if !kai.is_enabled() {
        return kai;
    }
    if managed_by_hanzod || no_ui {
        return kai.with_server_defaults(cpu, server_port, default_zen7_model);
    }
    kai.with_env_fallbacks()
        .with_server_defaults(cpu, server_port, default_zen7_model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::DEFAULT_GAMMA;
    use crate::config::CliConfig;

    fn runtime_of(runtime: &str) -> RuntimeOptions {
        let text = format!(
            "command = \"serve\"\n\n[runtime]\n{runtime}\n\n[[models]]\nkind = \"text\"\nmodel_id = \"/data/models/zen7-gguf\"\n"
        );
        let CliConfig::Serve(cfg) = toml::from_str(&text).expect("TOML must parse") else {
            panic!("expected serve config");
        };
        cfg.runtime
    }

    #[test]
    fn prompt_lookup_ngram_sets_the_drafter() {
        let runtime = runtime_of("prompt_lookup_ngram = 3");
        assert_eq!(
            prompt_lookup(&runtime).expect("default gamma is in range"),
            (Some(3), DEFAULT_GAMMA)
        );
        assert_eq!(
            prompt_lookup(&runtime_of("")).unwrap(),
            (None, DEFAULT_GAMMA)
        );
    }

    #[test]
    fn gamma_past_the_verify_trail_is_refused() {
        let runtime = runtime_of("prompt_lookup_ngram = 3\ngamma = 7");
        assert_eq!(prompt_lookup(&runtime).unwrap(), (Some(3), 7));

        let err = prompt_lookup(&runtime_of("prompt_lookup_ngram = 3\ngamma = 9"))
            .expect_err("gamma = 9 must be refused");
        assert!(err.to_string().contains("gamma = 9 exceeds 7"), "{err}");
    }

    #[test]
    fn dflash_and_lsa_options_parse_and_wire_from_config() {
        let runtime = runtime_of(
            "dflash = \"/data/models/zen7-dflash2\"\ndflash_block_size = 16\nlsa = true\nlsa_min_seq_len = 16384\nlsa_top_k = 4096\nlsa_top_p = 1024",
        );
        assert_eq!(runtime.dflash.as_deref(), Some("/data/models/zen7-dflash2"));
        assert_eq!(runtime.dflash_block_size, 16);
        let lsa = runtime
            .lsa_config()
            .expect("lsa = true must produce LsaConfig");
        assert_eq!(lsa.min_seq_len, 16384);
        assert_eq!(lsa.top_k, 4096);
        assert_eq!(lsa.top_p, 1024);
        assert_eq!(lsa.window_size, 1024);
        assert_eq!(lsa.sink_size, 64);

        let custom = runtime_of(
            "lsa = true\nlsa_min_seq_len = 24576\nlsa_top_k = 6144\nlsa_top_p = 768\nlsa_window_size = 2048\nlsa_sink_size = 128",
        );
        let custom_lsa = custom
            .lsa_config()
            .expect("explicit lsa overrides must produce LsaConfig");
        assert_eq!(custom_lsa.min_seq_len, 24576);
        assert_eq!(custom_lsa.top_k, 6144);
        assert_eq!(custom_lsa.top_p, 768);
        assert_eq!(custom_lsa.window_size, 2048);
        assert_eq!(custom_lsa.sink_size, 128);

        // Verify ServerBuilder accepts the exact wiring used by `from-config`.
        let _builder = ServerBuilder::new()
            .with_dflash_optional(runtime.dflash.clone(), runtime.dflash_block_size)
            .with_lsa_optional(runtime.lsa_config());
    }

    #[test]
    fn from_config_does_not_inherit_hanzod_kai_env_when_toml_omits_kai() {
        // Simulate hanzod spawning `hanzo-engine from-config` with HANZO_KAI_MODELS in env
        // while the TOML has no `[kai]` section.
        let empty_kai = hanzo_server_core::decisions::KaiConfig::default();
        assert!(!empty_kai.is_enabled());

        // Even with env vars present, empty TOML `[kai]` MUST stay disabled (prevents double-load
        // and port 8082 EADDRINUSE crash).
        let resolved_managed = resolve_config_kai(
            empty_kai.clone(),
            true,
            true,
            false,
            36900,
            Some("zen7".into()),
        );
        assert!(
            !resolved_managed.is_enabled(),
            "from-config must never inherit HANZO_KAI_* env vars when [kai] is absent from TOML"
        );

        let resolved_standalone =
            resolve_config_kai(empty_kai, false, false, false, 36900, Some("zen7".into()));
        assert!(
            !resolved_standalone.is_enabled(),
            "from-config without explicit [kai] must remain disabled"
        );

        // Explicit `[kai]` models in TOML remain enabled and receive server defaults.
        let mut explicit_kai = hanzo_server_core::decisions::KaiConfig::default();
        explicit_kai.models = vec!["kai-2".to_string()];
        let resolved_explicit =
            resolve_config_kai(explicit_kai, true, true, false, 36900, Some("zen7".into()));
        assert!(resolved_explicit.is_enabled());
        assert_eq!(resolved_explicit.models, vec!["kai-2".to_string()]);
        assert_eq!(
            resolved_explicit.zen7_url.as_deref(),
            Some("http://127.0.0.1:36900")
        );
    }

    #[test]
    fn no_dflash_and_no_lsa_flags_parse_from_toml() {
        let runtime = runtime_of(
            "no_dflash = true
no_lsa = true",
        );
        assert!(runtime.no_dflash);
        assert!(runtime.no_lsa);
        assert!(runtime.lsa_config().is_none());
    }

    #[test]
    fn qsa_unlimited_window_flags_parse_from_toml_and_default_off() {
        let default_rt = RuntimeOptions::default();
        assert!(!default_rt.qsa_unlimited_window);
        assert!(default_rt.qsa_sliding_window_config().is_none());

        let rt = runtime_of(
            "qsa_unlimited_window = true\nqsa_sink_tokens = 32\nqsa_landmark_tokens = 512\nqsa_window_tokens = 8192\nqsa_prefill_chunk = 2048",
        );
        let cfg = rt
            .qsa_sliding_window_config()
            .expect("qsa_unlimited_window = true must produce QsaSlidingWindowConfig");
        assert!(cfg.enabled);
        assert_eq!(cfg.sink_tokens, 32);
        assert_eq!(cfg.landmark_tokens, 512);
        assert_eq!(cfg.window_tokens, 8192);
        assert_eq!(cfg.prefill_chunk_tokens, Some(2048));
        assert_eq!(cfg.effective_prefill_chunk_tokens(), 2048);
    }

    #[test]
    fn zen8_ttt_eviction_and_overlay_flags_parse_from_toml_and_default_off() {
        let default_rt = RuntimeOptions::default();
        assert!(!default_rt.zen8_ttt_eviction);
        assert!(default_rt.zen8_overlay.is_none());
        assert!(default_rt.zen8_ttt_config().is_none());

        let rt = runtime_of(
            "zen8_ttt_eviction = true\nzen8_overlay = \"/tmp/zen8_overlay.safetensors\"\nzen8_ttt_ff_dim = 256\nzen8_kai_tau_gen = 0.3\nzen8_kai_surprise_floor = 0.08\nzen8_inner_lr = 0.9\nzen8_max_gate = 2.5",
        );
        let cfg = rt
            .zen8_ttt_config()
            .expect("zen8_ttt_eviction = true must produce Zen8TttConfig");
        assert!(cfg.enabled);
        assert_eq!(
            cfg.overlay_path.as_deref(),
            Some(std::path::Path::new("/tmp/zen8_overlay.safetensors"))
        );
        assert_eq!(cfg.mem_ff_dim, 256);
        assert!((cfg.kai_tau_gen - 0.3).abs() < 1e-6);
        assert!((cfg.kai_surprise_floor - 0.08).abs() < 1e-6);
        assert!((cfg.inner_lr - 0.9).abs() < 1e-6);
        assert!((cfg.max_gate - 2.5).abs() < 1e-6);
    }
}
