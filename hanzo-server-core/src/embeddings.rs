//! OpenAI-compatible embeddings endpoint.

use anyhow::{anyhow, Context, Error as AnyhowError, Result};
use axum::{
    extract::{Json, State},
    http,
    response::IntoResponse,
};
use base64::{prelude::BASE64_STANDARD, Engine};
use futures::future::join_all;
use hanzo_engine::{
    Constraint, Hanzo, NormalRequest, Request, RequestMessage, Response, SamplingParams,
};
use tokio::sync::mpsc::Receiver;

use crate::{
    handler_core::{
        base_process_non_streaming_response, create_response_channel, send_request_with_model,
        ErrorToResponse, JsonError,
    },
    openai::{
        EmbeddingData, EmbeddingEncodingFormat, EmbeddingInput, EmbeddingRequest,
        EmbeddingResponse, EmbeddingUsage, EmbeddingVector,
    },
    types::{ExtractedState, SharedState},
    util::{parse_image_url, sanitize_error_message, validate_model_name},
};

/// Represents different types of embeddings responses.
pub enum EmbeddingResponder {
    Json(EmbeddingResponse),
    InternalError(AnyhowError),
    ValidationError(AnyhowError),
}

struct EmbeddingWithUsage {
    embedding: Vec<f32>,
    prompt_tokens: usize,
    total_tokens: usize,
    numerics: String,
}

impl IntoResponse for EmbeddingResponder {
    fn into_response(self) -> axum::response::Response {
        match self {
            EmbeddingResponder::Json(s) => Json(s).into_response(),
            EmbeddingResponder::InternalError(e) => {
                JsonError::new(sanitize_error_message(e.root_cause()))
                    .to_response(http::StatusCode::INTERNAL_SERVER_ERROR)
            }
            EmbeddingResponder::ValidationError(e) => {
                JsonError::new(sanitize_error_message(e.root_cause()))
                    .to_response(http::StatusCode::UNPROCESSABLE_ENTITY)
            }
        }
    }
}

#[utoipa::path(
    post,
    tag = "Hanzo",
    path = "/v1/embeddings",
    request_body = EmbeddingRequest,
    responses((status = 200, description = "Embeddings", body = EmbeddingResponse))
)]
pub async fn embeddings(
    State(state): ExtractedState,
    Json(oairequest): Json<EmbeddingRequest>,
) -> EmbeddingResponder {
    let repr =
        serde_json::to_string(&oairequest).expect("Serialization of embedding request failed.");
    Hanzo::maybe_log_request(state.clone(), repr);

    if let Err(e) = validate_model_name(&oairequest.model, state.clone()) {
        return validation_error(e);
    }

    if oairequest.dimensions == Some(0) {
        return validation_error(anyhow!("dimensions must be at least 1."));
    }

    let inputs = match normalize_inputs(oairequest.input) {
        Ok(inputs) => inputs,
        Err(e) => return validation_error(e),
    };

    if inputs.is_empty() {
        return validation_error(anyhow!("input must contain at least one entry."));
    }

    let model_override = if oairequest.model == "default" {
        None
    } else {
        Some(oairequest.model.clone())
    };
    let model_id = model_override.as_deref();
    let truncate_sequence = oairequest.truncate_sequence.unwrap_or(false);

    let encoding = oairequest.encoding_format.unwrap_or_default();
    let return_base64 = matches!(encoding, EmbeddingEncodingFormat::Base64);

    let results =
        match inputs {
            Inputs::Prompt(prompts) => {
                join_all(prompts.into_iter().map(|prompt| {
                    fetch_embedding(state.clone(), prompt, model_id, truncate_sequence)
                }))
                .await
            }
            Inputs::Tokens(batches) => {
                join_all(batches.into_iter().map(|tokens| {
                    fetch_embedding_tokens(state.clone(), tokens, model_id, truncate_sequence)
                }))
                .await
            }
            Inputs::Images(image_urls) => {
                join_all(
                    image_urls
                        .into_iter()
                        .map(|image_url| fetch_embedding_image(state.clone(), image_url, model_id)),
                )
                .await
            }
        };

    let mut data = Vec::with_capacity(results.len());
    let mut total_prompt_tokens: usize = 0;
    let mut total_tokens: usize = 0;
    let mut numerics: Option<String> = None;
    for (index, result) in results.into_iter().enumerate() {
        let EmbeddingWithUsage {
            embedding,
            prompt_tokens,
            total_tokens: item_total_tokens,
            numerics: item_numerics,
        } = match result {
            Ok(item) => item,
            Err(e) => {
                Hanzo::maybe_log_error(state.clone(), e.as_ref());
                return failed(e);
            }
        };
        if let Err(e) = reconcile_numerics(&mut numerics, &item_numerics) {
            return validation_error(e);
        }
        let embedding = match oairequest.dimensions {
            Some(dimensions) => match matryoshka(embedding, dimensions) {
                Ok(embedding) => embedding,
                Err(e) => return validation_error(e),
            },
            None => embedding,
        };
        let embedding = if return_base64 {
            EmbeddingVector::Base64(encode_embedding_base64(&embedding))
        } else {
            EmbeddingVector::Float(embedding)
        };
        data.push(EmbeddingData {
            object: "embedding",
            embedding,
            index,
            numerics: item_numerics,
        });
        total_prompt_tokens = total_prompt_tokens.saturating_add(prompt_tokens);
        total_tokens = total_tokens.saturating_add(item_total_tokens);
    }

    let usage = EmbeddingUsage {
        prompt_tokens: saturating_to_u32(total_prompt_tokens),
        total_tokens: saturating_to_u32(total_tokens),
    };

    let response = EmbeddingResponse {
        object: "list",
        data,
        model: oairequest.model,
        numerics: numerics.unwrap_or_else(|| "unknown".to_string()),
        usage,
    };

    Hanzo::maybe_log_response(state.clone(), &response);

    EmbeddingResponder::Json(response)
}

enum Inputs {
    Prompt(Vec<String>),
    Tokens(Vec<Vec<u32>>),
    Images(Vec<String>),
}

impl Inputs {
    fn is_empty(&self) -> bool {
        match self {
            Self::Prompt(x) => x.is_empty(),
            Self::Tokens(x) => x.is_empty(),
            Self::Images(x) => x.is_empty(),
        }
    }
}

fn normalize_inputs(input: EmbeddingInput) -> Result<Inputs> {
    match input {
        EmbeddingInput::Single(s) => Ok(Inputs::Prompt(vec![s])),
        EmbeddingInput::Multiple(items) => Ok(Inputs::Prompt(items)),
        EmbeddingInput::Tokens(t) => Ok(Inputs::Tokens(vec![t])),
        EmbeddingInput::TokensBatch(batch) => Ok(Inputs::Tokens(batch)),
        EmbeddingInput::Image { image_url } => Ok(Inputs::Images(vec![image_url])),
    }
}

async fn fetch_embedding(
    state: SharedState,
    prompt: String,
    model_id: Option<&str>,
    truncate_sequence: bool,
) -> Result<EmbeddingWithUsage> {
    let (tx, mut rx) = create_response_channel(Some(1));

    let request = Request::Normal(Box::new(NormalRequest {
        id: state.next_request_id(),
        messages: RequestMessage::Embedding { prompt },
        sampling_params: SamplingParams::deterministic(),
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        suffix: None,
        constraint: Constraint::None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: model_id.map(|m| m.to_string()),
        truncate_sequence,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));

    send_request_with_model(&state, request, model_id)
        .await
        .context("Failed to dispatch embedding request")?;

    process_embedding_response(&mut rx, state.clone()).await
}

async fn fetch_embedding_tokens(
    state: SharedState,
    tokens: Vec<u32>,
    model_id: Option<&str>,
    truncate_sequence: bool,
) -> Result<EmbeddingWithUsage> {
    let (tx, mut rx) = create_response_channel(Some(1));

    let request = Request::Normal(Box::new(NormalRequest {
        id: state.next_request_id(),
        messages: RequestMessage::EmbeddingTokens { prompt: tokens },
        sampling_params: SamplingParams::deterministic(),
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        suffix: None,
        constraint: Constraint::None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: model_id.map(|m| m.to_string()),
        truncate_sequence,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));

    send_request_with_model(&state, request, model_id)
        .await
        .context("Failed to dispatch embedding request")?;

    process_embedding_response(&mut rx, state.clone()).await
}

async fn fetch_embedding_image(
    state: SharedState,
    image_url: String,
    model_id: Option<&str>,
) -> Result<EmbeddingWithUsage> {
    let image = parse_image_url(&image_url)
        .await
        .context("Failed to load embedding image")?;

    let (tx, mut rx) = create_response_channel(Some(1));

    let request = Request::Normal(Box::new(NormalRequest {
        id: state.next_request_id(),
        messages: RequestMessage::EmbeddingImage {
            images: vec![image],
        },
        sampling_params: SamplingParams::deterministic(),
        response: tx,
        return_logprobs: false,
        is_streaming: false,
        suffix: None,
        constraint: Constraint::None,
        tool_choice: None,
        tools: None,
        logits_processors: None,
        return_raw_logits: false,
        web_search_options: None,
        enable_code_execution: false,
        code_execution_permission: None,
        code_execution_approval_notifier: None,
        agent_permission: None,
        agent_approval_handler: None,
        agent_approval_notifier: None,
        max_tool_rounds: None,
        tool_dispatch_url: None,
        model_id: model_id.map(|m| m.to_string()),
        truncate_sequence: false,
        session_id: None,
        files: None,
        cache_salt: None,
        memory_namespaces: None,
        memory_banks: None,
        passes: None,
        session_memory: None,
        latent_edit: None,
        inference_policy: None,
    }));

    send_request_with_model(&state, request, model_id)
        .await
        .context("Failed to dispatch embedding request")?;

    process_embedding_response(&mut rx, state.clone()).await
}

async fn process_embedding_response(
    rx: &mut Receiver<Response>,
    state: SharedState,
) -> Result<EmbeddingWithUsage> {
    base_process_non_streaming_response(
        rx,
        state.clone(),
        |_, response| match response {
            Response::Embeddings {
                embeddings,
                prompt_tokens,
                total_tokens,
                numerics,
            } => Ok(EmbeddingWithUsage {
                embedding: embeddings,
                prompt_tokens,
                total_tokens,
                numerics,
            }),
            Response::ValidationError(e) => Err(Refused(e.to_string()).into()),
            Response::InternalError(e) => Err(anyhow!(e)),
            Response::ModelError(msg, _) => Err(anyhow!(msg)),
            Response::Done(_)
            | Response::Chunk(_)
            | Response::CompletionDone(_)
            | Response::CompletionChunk(_)
            | Response::CompletionModelError(_, _)
            | Response::ImageGeneration(_)
            | Response::Speech { .. }
            | Response::Frames { .. }
            | Response::Transcription { .. }
            | Response::Raw { .. }
            | Response::AgenticToolCallProgress { .. }
            | Response::AgenticToolApprovalRequired { .. }
            | Response::File(_) => Err(anyhow!(
                "Received unexpected response type from embedding request."
            )),
        },
        |_, err| Err(anyhow!(err)),
    )
    .await
}

fn validation_error<E>(err: E) -> EmbeddingResponder
where
    E: Into<AnyhowError>,
{
    let err = err.into();
    EmbeddingResponder::ValidationError(err)
}

/// An input the engine refused: the caller can fix it, so it is a 422 like the handler's own checks.
#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

/// Reconcile the numerics class of one embedding item with the batch's class so far.
///
/// Vectors from different numerics classes must never be mixed in one response, so a
/// batch that spans two classes is refused with a validation error naming both.
fn reconcile_numerics(current: &mut Option<String>, item_numerics: &str) -> Result<()> {
    match current {
        Some(existing) if existing != item_numerics => {
            anyhow::bail!(
                "embedding batch spans numerics classes ({existing} and {item_numerics}); split the request by model"
            );
        }
        _ => {
            *current = Some(item_numerics.to_string());
            Ok(())
        }
    }
}

fn failed(err: AnyhowError) -> EmbeddingResponder {
    if err.downcast_ref::<Refused>().is_some() {
        EmbeddingResponder::ValidationError(err)
    } else {
        EmbeddingResponder::InternalError(err)
    }
}

/// The leading `dimensions` values, L2-normalized again: a Matryoshka-trained model's shorter
/// embedding (OpenAI's `dimensions`). EmbeddingGemma 2 is trained at 768, 512, 256 and 128.
fn matryoshka(mut embedding: Vec<f32>, dimensions: usize) -> Result<Vec<f32>> {
    if dimensions > embedding.len() {
        anyhow::bail!(
            "dimensions ({dimensions}) exceeds the model's {}.",
            embedding.len()
        );
    }
    embedding.truncate(dimensions);
    let norm = embedding
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm > 0. {
        for x in &mut embedding {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
    Ok(embedding)
}

fn encode_embedding_base64(embedding: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(embedding));
    for value in embedding {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    BASE64_STANDARD.encode(bytes)
}

fn saturating_to_u32(value: usize) -> u32 {
    if value > u32::MAX as usize {
        u32::MAX
    } else {
        value as u32
    }
}

#[cfg(test)]
mod tests {
    use super::{failed, matryoshka, reconcile_numerics, Refused};
    use anyhow::anyhow;
    use axum::{http::StatusCode, response::IntoResponse};

    #[test]
    fn numerics_mismatch_is_refused_and_matching_batches_pass() {
        let mut class: Option<String> = None;
        reconcile_numerics(&mut class, "cix-zhouyi-v3-w8a8").unwrap();
        assert_eq!(class.as_deref(), Some("cix-zhouyi-v3-w8a8"));
        // A second item in the same class is accepted.
        reconcile_numerics(&mut class, "cix-zhouyi-v3-w8a8").unwrap();
        // A different class is refused and names both classes.
        let err = reconcile_numerics(&mut class, "fp32")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("cix-zhouyi-v3-w8a8"));
        assert!(err.contains("fp32"));
    }

    #[test]
    fn response_and_item_serialize_the_numerics_field() {
        use crate::openai::{EmbeddingData, EmbeddingResponse, EmbeddingUsage, EmbeddingVector};

        let response = EmbeddingResponse {
            object: "list",
            data: vec![EmbeddingData {
                object: "embedding",
                embedding: EmbeddingVector::Float(vec![0.6, 0.8]),
                index: 0,
                numerics: "cix-zhouyi-v3-w8a8".to_string(),
            }],
            model: "npu-embed".to_string(),
            numerics: "cix-zhouyi-v3-w8a8".to_string(),
            usage: EmbeddingUsage {
                prompt_tokens: 2,
                total_tokens: 2,
            },
        };
        let value = serde_json::to_value(&response).unwrap();
        assert_eq!(value["numerics"], "cix-zhouyi-v3-w8a8");
        assert_eq!(value["data"][0]["numerics"], "cix-zhouyi-v3-w8a8");
    }

    #[test]
    fn an_engine_refusal_is_a_422_and_a_fault_a_500() {
        let refused = failed(Refused("This model embeds text only".into()).into());
        assert_eq!(
            refused.into_response().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        let fault = failed(anyhow!("the engine stopped"));
        assert_eq!(
            fault.into_response().status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn matryoshka_keeps_the_head_at_unit_length() {
        let e = matryoshka(vec![3., 4., 12.], 2).unwrap();
        assert_eq!(e, vec![0.6, 0.8]);
        assert_eq!(matryoshka(vec![1., 0.], 2).unwrap(), vec![1., 0.]);
        assert!(matryoshka(vec![1., 0.], 3).is_err());
    }
}
