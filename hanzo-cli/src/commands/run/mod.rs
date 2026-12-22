//! Interactive mode command implementation

mod interactive;

pub(crate) use interactive::interactive_mode;
use interactive::OneshotInput;

use anyhow::Result;
use tracing::info;

use hanzo_engine::initialize_logging;
use hanzo_server_core::server::ServerBuilder;

#[cfg(feature = "code-execution")]
use super::serve::build_code_exec_config;
use super::serve::{
    apply_agent_mode, apply_quant_resolution, apply_sku_alias_resolution,
    convert_to_model_selected, default_sandbox_profile, extract_device_settings,
    extract_isq_setting, extract_paged_attn_settings, extract_sandbox_settings, load_mcp_config,
    log_agent_runtime, validate_agent_options,
};
use crate::args::{AgentCliOptions, GlobalOptions, ModelType, RuntimeOptions, SandboxOptions};

/// Run the model in interactive or one-shot mode
#[allow(clippy::too_many_arguments)]
pub async fn run_interactive(
    mut model_type: ModelType,
    mut runtime: RuntimeOptions,
    agent_options: AgentCliOptions,
    sandbox: SandboxOptions,
    global: GlobalOptions,
    thinking: Option<bool>,
    input: Option<String>,
    images: Vec<String>,
    videos: Vec<String>,
    audios: Vec<String>,
) -> Result<()> {
    initialize_logging();

    agent_options.apply_to(&mut runtime);
    apply_agent_mode(&mut runtime);
    validate_agent_options(&runtime)?;
    log_agent_runtime(&runtime, None);

    // Convert our clean args to ModelSelected
    let matformer = runtime.matformer_selection();
    apply_sku_alias_resolution(&mut model_type);
    apply_quant_resolution(&mut model_type, &global.token_source, &matformer).await?;
    let model_selected = convert_to_model_selected(&model_type, &matformer)?;
    // Inherit the target's context window for the speculative draft (before model_selected is moved).
    let (draft_max_seq_len, draft_max_batch_size) = model_selected.max_dims();

    // Extract settings
    let (
        paged_attn,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        paged_ctxt_len,
        paged_attn_block_size,
        paged_cache_type,
    ) = extract_paged_attn_settings(&model_type);
    let (cpu, device_layers) = extract_device_settings(&model_type);
    let isq = extract_isq_setting(&model_type);

    // Build the Hanzo instance
    let mut builder = ServerBuilder::new()
        .with_model(model_selected)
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
        .with_num_device_layers_optional(device_layers)
        .with_in_situ_quant_optional(isq)
        .with_paged_attn_gpu_mem_optional(paged_attn_gpu_mem)
        .with_paged_attn_gpu_mem_usage_optional(paged_attn_gpu_mem_usage)
        .with_paged_ctxt_len_optional(paged_ctxt_len)
        .with_paged_attn_block_size_optional(paged_attn_block_size)
        .with_prefill_chunk_size_optional(runtime.prefill_chunk_size)
        .with_mtp_config_optional(runtime.mtp_config())
        .with_draft_model_optional(
            runtime.draft_model_selected(draft_max_seq_len, draft_max_batch_size),
            runtime.gamma(),
        )
        .with_prompt_lookup_optional(runtime.prompt_lookup_ngram, runtime.gamma())
        .with_sa_bypass_threshold_optional(runtime.sa_bypass_threshold)
        .with_dflash_optional(runtime.dflash.clone(), runtime.dflash_block_size)
        .with_no_dflash(runtime.no_dflash)
        .with_lsa_optional(runtime.lsa_config())
        .with_no_lsa(runtime.no_lsa)
        .with_qsa_sliding_window_optional(runtime.qsa_sliding_window_config())
        .with_zen8_ttt_optional(runtime.zen8_ttt_config())
        .with_paged_attn_cache_type(paged_cache_type);

    let sandbox_profile = default_sandbox_profile(&runtime);

    if let Some(model) = runtime.search_embedding_model {
        builder = builder.with_search_embedding_model(model.into());
    }

    let mcp_client_config = load_mcp_config(runtime.mcp_config.as_deref())?;
    builder = builder.with_mcp_config_optional(mcp_client_config);

    let sandbox_policy = extract_sandbox_settings(sandbox, sandbox_profile);

    #[cfg(feature = "code-execution")]
    {
        let config = build_code_exec_config(&runtime, sandbox_policy);
        builder = builder.with_code_exec_config_optional(config);
    }
    #[cfg(not(feature = "code-execution"))]
    let _ = sandbox_policy;

    let hanzo = builder.build().await?;

    if let Some(text) = input {
        info!("Model loaded, running one-shot mode...");
        #[cfg(feature = "code-execution")]
        let do_code_exec = runtime.enable_code_execution;
        #[cfg(not(feature = "code-execution"))]
        let do_code_exec = false;

        interactive::oneshot_mode(
            hanzo.clone(),
            runtime.enable_search,
            do_code_exec,
            runtime.code_exec_permission.into(),
            thinking,
            OneshotInput {
                text,
                images,
                videos,
                audios,
            },
        )
        .await;
    } else {
        #[cfg(feature = "code-execution")]
        let do_code_exec = runtime.enable_code_execution;
        #[cfg(not(feature = "code-execution"))]
        let do_code_exec = false;

        info!("Model loaded, starting interactive mode...");
        interactive::interactive_mode(
            hanzo.clone(),
            runtime.enable_search,
            do_code_exec,
            runtime.code_exec_permission.into(),
            thinking,
        )
        .await;
    }

    Ok(())
}
