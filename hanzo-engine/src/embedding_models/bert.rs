//! BERT-based embedding model for sentence-transformers compatibility
//!
//! This module implements BERT (Bidirectional Encoder Representations from Transformers)
//! for embedding generation, compatible with sentence-transformers models like:
//! - sentence-transformers/all-MiniLM-L6-v2
//! - sentence-transformers/all-mpnet-base-v2
//! - BAAI/bge-small-en-v1.5
//! - BAAI/bge-m3 (XLM-RoBERTa)
//! - thenlper/gte-small
//!
//! RoBERTa/XLM-RoBERTa checkpoints (`model_type` "roberta"/"xlm-roberta") share the
//! encoder but count position ids over non-padding tokens instead of every slot.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use super::cpu_attention::{self, Mask};
use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    device_map::DeviceMapper,
    layers::{embedding, layer_norm, linear, Activation},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, EmbeddingModel, IsqModel, NormalLoadingMetadata,
    },
    serde_default_fn,
};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

const HOST_WORD_TABLE_BYTES: usize = 256 << 20;
#[cfg(feature = "cuda")]
const MIN_FUSED_ROWS: usize = 64;

// Default values for BERT config fields
serde_default_fn!(usize, vocab_size_default, 30522);
serde_default_fn!(usize, hidden_size_default, 768);
serde_default_fn!(usize, num_hidden_layers_default, 12);
serde_default_fn!(usize, num_attention_heads_default, 12);
serde_default_fn!(usize, intermediate_size_default, 3072);
serde_default_fn!(f64, layer_norm_eps_default, 1e-12);
serde_default_fn!(usize, max_position_embeddings_default, 512);
serde_default_fn!(usize, type_vocab_size_default, 2);

fn default_hidden_act() -> Activation {
    Activation::Gelu
}

/// BERT model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BertConfig {
    #[serde(default = "vocab_size_default")]
    pub vocab_size: usize,
    #[serde(default = "hidden_size_default")]
    pub hidden_size: usize,
    #[serde(default = "num_hidden_layers_default")]
    pub num_hidden_layers: usize,
    #[serde(default = "num_attention_heads_default")]
    pub num_attention_heads: usize,
    #[serde(default = "intermediate_size_default")]
    pub intermediate_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "layer_norm_eps_default")]
    pub layer_norm_eps: f64,
    #[serde(default = "max_position_embeddings_default")]
    pub max_position_embeddings: usize,
    #[serde(default = "type_vocab_size_default")]
    pub type_vocab_size: usize,
    /// Pad token ID for masking
    pub pad_token_id: Option<usize>,
    /// HF `model_type` (e.g. "bert", "roberta", "xlm-roberta"); selects the
    /// position-id scheme. Absent means classic BERT.
    pub model_type: Option<String>,
    /// HF `architectures` entry (e.g. "XLMRobertaModel", "RobertaModel"). The
    /// loader records the dispatched architecture here so the position-id scheme
    /// is still correct when `config.json` omits or misspells `model_type`.
    #[serde(default)]
    pub architecture: Option<String>,
}

/// How position ids are built: classic BERT counts every slot from 0;
/// RoBERTa/XLM-R counts only non-padding tokens and pins padding to `padding_idx`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionIdMode {
    Bert,
    Roberta { padding_idx: usize },
}

/// The RoBERTa/XLM-R family shares one position-id scheme and one implicit pad
/// token (HF defaults `pad_token_id` to 1 for both).
const DEFAULT_ROBERTA_PAD_TOKEN_ID: usize = 1;

fn is_roberta_family_name(name: &str) -> bool {
    let normalized: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect();
    // An `architectures` entry carries the HF class suffix (`XLMRobertaModel`,
    // `RobertaForMaskedLM`); compare the family name without it.
    let family = ["formaskedlm", "model"]
        .iter()
        .find_map(|suffix| normalized.strip_suffix(suffix))
        .unwrap_or(&normalized);
    matches!(family, "roberta" | "xlmroberta")
}

impl BertConfig {
    /// Parse a `config.json` payload, recording the first `architectures` entry
    /// in `architecture` when the payload does not spell a RoBERTa-family
    /// `model_type`. The loader decides the position-id scheme, so a
    /// checkpoint that omits or misspells `model_type` but was dispatched
    /// through `XLMRobertaModel`/`RobertaModel` still gets RoBERTa positions.
    pub fn from_json(config: &str) -> Result<Self> {
        #[derive(Deserialize)]
        struct ArchitectureHint {
            #[serde(default)]
            architectures: Vec<String>,
        }
        let mut cfg: Self = serde_json::from_str(config).map_err(hanzo_ml::Error::msg)?;
        if cfg.architecture.is_none() {
            let hint: ArchitectureHint =
                serde_json::from_str(config).map_err(hanzo_ml::Error::msg)?;
            cfg.architecture = hint.architectures.into_iter().next();
        }
        Ok(cfg)
    }

    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// The model-type / architecture names carried by the config, lower-cased
    /// with separators stripped, for family sniffing.
    fn declared_names(&self) -> Vec<String> {
        [self.model_type.as_deref(), self.architecture.as_deref()]
            .into_iter()
            .flatten()
            .map(|name| {
                name.chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .flat_map(|c| c.to_lowercase())
                    .collect::<String>()
            })
            .collect()
    }

    /// True when the config names the RoBERTa / XLM-RoBERTa family via either
    /// `model_type` or the dispatched `architecture`.
    fn is_roberta(&self) -> bool {
        self.declared_names()
            .iter()
            .any(|name| is_roberta_family_name(name))
    }

    /// The effective pad token id for every consumer (position ids, attention
    /// masking). RoBERTa/XLM-R configs that omit `pad_token_id` use HF's
    /// default of 1; classic BERT configs get `None` (no masking) unless set.
    fn effective_pad_token_id(&self) -> Option<usize> {
        self.pad_token_id
            .or_else(|| self.is_roberta().then_some(DEFAULT_ROBERTA_PAD_TOKEN_ID))
    }

    fn position_id_mode(&self) -> PositionIdMode {
        if self.is_roberta() {
            PositionIdMode::Roberta {
                padding_idx: self
                    .effective_pad_token_id()
                    .unwrap_or(DEFAULT_ROBERTA_PAD_TOKEN_ID),
            }
        } else {
            PositionIdMode::Bert
        }
    }
}

/// RoBERTa-style position ids, matching HF `create_position_ids_from_input_ids`:
/// `cumsum(input_ids != pad) * (input_ids != pad) + padding_idx`.
///
/// Note the intentional RoBERTa offset: real tokens count from `padding_idx + 1`
/// (so with `padding_idx = 1` the first real token is at position 2, not 1), while
/// every padding token is pinned to `padding_idx`. This is the documented RoBERTa/
/// XLM-R behavior and is what `BAAI/bge-m3` expects; do not "fix" it to start at 1.
///
/// `input_ids` may be any index dtype the embedding lookup accepts (U8, U32 or
/// I64); the comparison runs in I64 so the pad sentinel cannot wrap or truncate
/// for any of them, and the counting is done in F32 (cumsum is a matmul, which
/// supports float storage only) before the result is cast back to U32 for the
/// lookup.
fn roberta_position_ids(input_ids: &Tensor, padding_idx: usize) -> Result<Tensor> {
    let padding_idx = index_as_i64(padding_idx, "padding_idx")?;
    let ids = input_ids.to_dtype(DType::I64)?;
    let mask = ids.ne(padding_idx)?.to_dtype(DType::F32)?;
    let incremental = mask.cumsum(1)?;
    (incremental * mask)?
        .affine(1.0, padding_idx as f64)?
        .to_dtype(DType::U32)
}

/// Widen a token id to I64 for dtype-agnostic `ne` comparisons against an index
/// tensor; rejects ids that cannot be represented as an i64 index.
fn index_as_i64(value: usize, what: &str) -> Result<i64> {
    i64::try_from(value).map_err(|_| {
        hanzo_ml::Error::Msg(format!("{what} {value} does not fit in an i64 index")).bt()
    })
}

/// BERT embeddings: word + position + token_type + LayerNorm
struct BertEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
    position_id_mode: PositionIdMode,
}

impl BertEmbeddings {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        // Large vocabularies cost hundreds of MiB on discrete GPUs. Transfer only the gathered rows.
        let word_vb = vb.pp("word_embeddings");
        let word_vb = if vb.device().is_cuda()
            && !crate::utils::normal::is_integrated_gpu(vb.device())
            && cfg
                .vocab_size
                .saturating_mul(cfg.hidden_size)
                .saturating_mul(vb.dtype().size_in_bytes())
                >= HOST_WORD_TABLE_BYTES
        {
            word_vb.set_device(Device::Cpu)
        } else {
            word_vb
        };
        let word_embeddings = embedding(cfg.vocab_size, cfg.hidden_size, word_vb, &None)?;
        let position_embeddings = embedding(
            cfg.max_position_embeddings,
            cfg.hidden_size,
            vb.pp("position_embeddings"),
            &None,
        )?;
        let token_type_embeddings = embedding(
            cfg.type_vocab_size,
            cfg.hidden_size,
            vb.pp("token_type_embeddings"),
            &None,
        )?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        let ln = layer_norm(cfg.hidden_size, ln_config, vb.pp("LayerNorm"))?;

        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm: ln,
            position_id_mode: cfg.position_id_mode(),
        })
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        word_ids: &Tensor,
        token_type_ids: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();

        // Word embeddings
        let word_embeds = self.word_embeddings.forward(word_ids)?.to_device(device)?;

        // Position embeddings: classic BERT uses (0, 1, 2, ..., seq_len-1);
        // RoBERTa/XLM-R counts non-padding tokens (see `roberta_position_ids`).
        // Index dtype is U32, matching the word/type embeddings above: the
        // embedding lookup (`index_select`) accepts U8/U32/I64 indices.
        let position_ids = match self.position_id_mode {
            PositionIdMode::Bert => Tensor::arange(0u32, seq_len as u32, device)?
                .unsqueeze(0)?
                .expand((batch_size, seq_len))?,
            PositionIdMode::Roberta { padding_idx } => {
                roberta_position_ids(input_ids, padding_idx)?
            }
        };
        let position_embeds = self.position_embeddings.forward(&position_ids)?;

        // Token type embeddings (default to zeros if not provided)
        let token_type_embeds = match token_type_ids {
            Some(tids) => self.token_type_embeddings.forward(tids)?,
            None => {
                let zeros = Tensor::zeros((batch_size, seq_len), DType::U32, device)?;
                self.token_type_embeddings.forward(&zeros)?
            }
        };

        // Combine embeddings
        let embeddings = (word_embeds + position_embeds)?.add(&token_type_embeds)?;

        // LayerNorm
        self.layer_norm.forward(&embeddings)
    }
}

fn project(layer: &Linear, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dim(0)? * x.dim(1)? >= MIN_FUSED_ROWS {
        if let Some(lt) = hanzo_quant::cublaslt::CUBLASLT_CONTROLLER.get_for_device(x.device()) {
            return lt.cublaslt.linear(layer, x);
        }
    }
    layer.forward(x)
}

/// BERT self-attention (using hanzo_nn::Linear instead of QuantMethod)
struct BertSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
}

impl BertSelfAttention {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let attention_head_size = cfg.head_dim();
        let all_head_size = cfg.num_attention_heads * attention_head_size;

        let query = linear(cfg.hidden_size, all_head_size, vb.pp("query"))?;
        let key = linear(cfg.hidden_size, all_head_size, vb.pp("key"))?;
        let value = linear(cfg.hidden_size, all_head_size, vb.pp("value"))?;

        Ok(Self {
            query,
            key,
            value,
            num_attention_heads: cfg.num_attention_heads,
            attention_head_size,
        })
    }

    fn transpose_for_scores(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, _) = x.dims3()?;
        x.reshape((
            batch_size,
            seq_len,
            self.num_attention_heads,
            self.attention_head_size,
        ))?
        .transpose(1, 2)
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        tracing::debug!("BertSelfAttention input shape: {:?}", hidden_states.shape());

        let query = project(&self.query, hidden_states)?;
        let key = project(&self.key, hidden_states)?;
        let value = project(&self.value, hidden_states)?;

        tracing::debug!("After Q/K/V projection - query shape: {:?}", query.shape());

        let query = self.transpose_for_scores(&query)?;
        let key = self.transpose_for_scores(&key)?;
        let value = self.transpose_for_scores(&value)?;
        let context = if query.device().is_cpu()
            && query.dtype() != DType::F64
            && !query.track_op()
            && !key.track_op()
            && !value.track_op()
        {
            cpu_attention::forward(
                &query,
                &key,
                &value,
                (self.attention_head_size as f32).sqrt().recip(),
                Mask::Bidirectional(attention_mask),
            )?
        } else if query.device().is_cuda() && query.dim(0)? == 1 {
            // A single sequence has a fixed stride between heads. Crossing a batch boundary breaks it.
            self.eager_attention(&query, &key, &value, attention_mask)?
        } else {
            self.eager_attention(
                &query.contiguous()?,
                &key.contiguous()?,
                &value.contiguous()?,
                attention_mask,
            )?
        };
        let context = context.transpose(1, 2)?;
        let (batch_size, seq_len, _, _) = context.dims4()?;
        context.reshape((
            batch_size,
            seq_len,
            self.num_attention_heads * self.attention_head_size,
        ))
    }

    fn eager_attention(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        tracing::debug!(
            "After transpose_for_scores - query shape: {:?}, key shape: {:?}",
            query.shape(),
            key.shape()
        );

        // Scaled dot-product attention
        // key shape: (batch, num_heads, seq_len, head_dim)
        // need to transpose last two dims to get (batch, num_heads, head_dim, seq_len)
        let key_t = key.transpose(2, 3)?;
        let key_t = if key.device().is_cuda() {
            key_t
        } else {
            key_t.contiguous()?
        };
        tracing::debug!("key_t shape: {:?}", key_t.shape());

        let attention_scores = query.matmul(&key_t)?;
        let scale = (self.attention_head_size as f64).sqrt();
        let attention_scores = (attention_scores / scale)?;

        // Apply attention mask if provided
        let attention_scores = match attention_mask {
            Some(mask) => attention_scores.broadcast_add(mask)?,
            None => attention_scores,
        };

        let attention_probs = if attention_scores.device().is_cuda() && !attention_scores.track_op()
        {
            hanzo_nn::ops::softmax_last_dim(&attention_scores)?
        } else {
            hanzo_nn::ops::softmax(&attention_scores, D::Minus1)?
        };

        attention_probs.matmul(value)
    }
}

/// BERT self-output (output projection + residual + layernorm)
struct BertSelfOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl BertSelfOutput {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dense = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("dense"))?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        let layer_norm = layer_norm(cfg.hidden_size, ln_config, vb.pp("LayerNorm"))?;

        Ok(Self { dense, layer_norm })
    }

    fn forward(&self, hidden_states: &Tensor, input_tensor: &Tensor) -> Result<Tensor> {
        let hidden_states = project(&self.dense, hidden_states)?;
        let hidden_states = (hidden_states + input_tensor)?;
        self.layer_norm.forward(&hidden_states)
    }
}

/// Complete BERT attention block
struct BertAttention {
    self_attention: BertSelfAttention,
    output: BertSelfOutput,
}

impl BertAttention {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let self_attention = BertSelfAttention::new(cfg, vb.pp("self"))?;
        let output = BertSelfOutput::new(cfg, vb.pp("output"))?;
        Ok(Self {
            self_attention,
            output,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let self_output = self.self_attention.forward(hidden_states, attention_mask)?;
        self.output.forward(&self_output, hidden_states)
    }
}

/// BERT intermediate layer (FFN expansion)
struct BertIntermediate {
    dense: Linear,
    activation: Activation,
}

impl BertIntermediate {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dense = linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("dense"))?;
        Ok(Self {
            dense,
            activation: cfg.hidden_act,
        })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let hidden_states = project(&self.dense, hidden_states)?;
        self.activation.forward(&hidden_states)
    }
}

/// BERT output layer (FFN contraction + residual + layernorm)
struct BertOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl BertOutput {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dense = linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("dense"))?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_eps,
            ..Default::default()
        };
        let layer_norm = layer_norm(cfg.hidden_size, ln_config, vb.pp("LayerNorm"))?;

        Ok(Self { dense, layer_norm })
    }

    fn forward(&self, hidden_states: &Tensor, input_tensor: &Tensor) -> Result<Tensor> {
        let hidden_states = project(&self.dense, hidden_states)?;
        let hidden_states = (hidden_states + input_tensor)?;
        self.layer_norm.forward(&hidden_states)
    }
}

/// Single BERT encoder layer
struct BertLayer {
    attention: BertAttention,
    intermediate: BertIntermediate,
    output: BertOutput,
}

impl BertLayer {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let attention = BertAttention::new(cfg, vb.pp("attention"))?;
        let intermediate = BertIntermediate::new(cfg, vb.pp("intermediate"))?;
        let output = BertOutput::new(cfg, vb.pp("output"))?;
        Ok(Self {
            attention,
            intermediate,
            output,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let attention_output = self.attention.forward(hidden_states, attention_mask)?;
        let intermediate_output = self.intermediate.forward(&attention_output)?;
        self.output.forward(&intermediate_output, &attention_output)
    }
}

/// BERT encoder (stack of transformer layers)
struct BertEncoder {
    layers: Vec<BertLayer>,
}

impl BertEncoder {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BertLayer::new(cfg, vb.pp(format!("layer.{i}")))?);
        }
        Ok(Self { layers })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let mut hidden_states = hidden_states.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, attention_mask)?;
        }
        Ok(hidden_states)
    }
}

/// Main BERT model for embeddings
pub struct BertEmbeddingModel {
    embeddings: BertEmbeddings,
    encoder: BertEncoder,
    device: Device,
    cfg: BertConfig,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl BertEmbeddingModel {
    pub fn new(
        cfg: &BertConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !matches!(attention_mechanism, AttentionImplementation::Eager) {
            hanzo_ml::bail!("BERT embedding model only supports Eager attention");
        }

        let mapper = normal_loading_metadata.mapper;

        // Sentence-transformers checkpoints keep the encoder at the root; HF
        // RoBERTa/XLM-RoBERTa checkpoints nest it under "roberta.".
        let vb = if vb.contains_tensor("roberta.embeddings.word_embeddings.weight") {
            vb.pp("roberta")
        } else {
            vb
        };
        let embeddings = BertEmbeddings::new(cfg, vb.pp("embeddings"))?;
        let encoder = BertEncoder::new(cfg, vb.pp("encoder"))?;

        Ok(Self {
            embeddings,
            encoder,
            device: normal_loading_metadata.real_device,
            cfg: cfg.clone(),
            mapper,
        })
    }

    /// Create attention mask from input_ids (mask padding tokens)
    fn make_attention_mask(&self, input_ids: &Tensor) -> Result<Option<Tensor>> {
        let (batch_size, seq_len) = input_ids.dims2()?;

        // Create mask based on the effective pad token id (same helper the
        // position ids use, so both agree on the padding token).
        let attention_mask = if let Some(pad_id) = self.cfg.effective_pad_token_id() {
            let pad_id = index_as_i64(pad_id, "pad_token_id")?;
            // 1 for real tokens, 0 for padding
            let mask = input_ids.to_dtype(DType::I64)?.ne(pad_id)?;
            mask.to_dtype(DType::F32)?
        } else {
            // No padding - all ones
            Tensor::ones((batch_size, seq_len), DType::F32, input_ids.device())?
        };

        // Expand to [batch_size, 1, 1, seq_len] for broadcasting
        let extended_mask = attention_mask.unsqueeze(1)?.unsqueeze(2)?;

        // Convert to attention bias: 0 -> large negative, 1 -> 0
        // Using -10000.0 instead of NEG_INFINITY to avoid BF16 precision issues
        // (1.0 - mask) * -10000.0
        let ones = Tensor::ones_like(&extended_mask)?;
        let inverted = ones.sub(&extended_mask)?;
        let mask_value = Tensor::new(-10000.0f32, input_ids.device())?;
        let extended_mask = inverted.broadcast_mul(&mask_value)?;

        Ok(Some(extended_mask))
    }
}

fn unpadded_on_host(ids: &Tensor, pad: Option<u32>) -> Result<bool> {
    let Some(pad) = pad else { return Ok(true) };
    Ok(ids.device().is_cpu()
        && ids.dtype() == DType::U32
        && !ids.flatten_all()?.to_vec1::<u32>()?.contains(&pad))
}

impl EmbeddingModel for BertEmbeddingModel {
    fn batch_pad_token(&self) -> Option<u32> {
        self.cfg
            .effective_pad_token_id()
            .and_then(|id| u32::try_from(id).ok())
    }

    fn forward(&self, input_ids: &Tensor, _flash_params: &FlashParams) -> hanzo_ml::Result<Tensor> {
        tracing::debug!(
            "BertEmbeddingModel forward - input_ids shape: {:?}",
            input_ids.shape()
        );

        let table = self.embeddings.word_embeddings.embeddings();
        let word_ids = input_ids.to_device(table.device())?;
        let hidden_states = self.embeddings.forward(input_ids, &word_ids, None)?;
        tracing::debug!(
            "BertEmbeddingModel forward - after embeddings shape: {:?}, dtype: {:?}",
            hidden_states.shape(),
            hidden_states.dtype()
        );

        // The host lookup already has the ids. An all-zero bias would touch every score in every layer.
        let attention_mask = if input_ids.device().is_cuda()
            && unpadded_on_host(&word_ids, self.batch_pad_token())?
        {
            None
        } else {
            self.make_attention_mask(input_ids)?
        };
        let attention_mask = match attention_mask {
            Some(mask) => Some(mask.to_dtype(hidden_states.dtype())?),
            None => None,
        };

        let encoder_output = self
            .encoder
            .forward(&hidden_states, attention_mask.as_ref())?;
        tracing::debug!(
            "BertEmbeddingModel forward - encoder output shape: {:?}",
            encoder_output.shape()
        );

        // Return the full sequence output (pooling is done in the pipeline)
        Ok(encoder_output)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for BertEmbeddingModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        // BERT doesn't use quantized layers in this implementation
        // Could be extended to support ISQ in the future
        (Vec::new(), &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        // Return all model tensors for serialization
        Vec::new()
    }

    fn imatrix_names(&self) -> hanzo_ml::Result<Vec<Option<String>>> {
        Ok(Vec::new())
    }
}

impl AnyMoeBaseModelMixin for BertEmbeddingModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceMapSetting;
    use hanzo_ml::safetensors;
    use indicatif::MultiProgress;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn loading_metadata(device: &Device, num_layers: usize) -> Result<NormalLoadingMetadata> {
        let mapper = DeviceMapSetting::dummy().into_mapper(
            num_layers,
            device,
            None,
            std::slice::from_ref(device),
        )?;
        Ok(NormalLoadingMetadata {
            weights: Vec::new(),
            mapper,
            loading_isq: false,
            real_device: device.clone(),
            multi_progress: Arc::new(MultiProgress::new()),
            matformer_slicing_config: None,
            switch_linear_adapter_layers: Vec::new(),
        })
    }

    // Random-init checkpoint with the exact sentence-transformers BERT tensor keys (no
    // `bert.` prefix, `encoder.layer.{i}`, post-norm blocks). `prefix` nests the whole
    // encoder under e.g. "roberta." for HF-style RoBERTa/XLM-R checkpoints.
    fn write_checkpoint(
        cfg: &BertConfig,
        dir: &std::path::Path,
        prefix: &str,
    ) -> Result<std::path::PathBuf> {
        let mut rng = StdRng::seed_from_u64(0xbe27);
        let mut t = |shape: &[usize]| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng.random_range(-0.08f32..0.08)).collect();
            Tensor::from_vec(data, shape, &Device::Cpu)
        };
        let one = |n: usize| Tensor::ones((n,), DType::F32, &Device::Cpu);
        let zero = |n: usize| Tensor::zeros((n,), DType::F32, &Device::Cpu);
        let h = cfg.hidden_size;
        let i = cfg.intermediate_size;
        let mut ts = std::collections::HashMap::new();
        ts.insert(
            format!("{prefix}embeddings.word_embeddings.weight"),
            t(&[cfg.vocab_size, h])?,
        );
        ts.insert(
            format!("{prefix}embeddings.position_embeddings.weight"),
            t(&[cfg.max_position_embeddings, h])?,
        );
        ts.insert(
            format!("{prefix}embeddings.token_type_embeddings.weight"),
            t(&[cfg.type_vocab_size, h])?,
        );
        ts.insert(format!("{prefix}embeddings.LayerNorm.weight"), one(h)?);
        ts.insert(format!("{prefix}embeddings.LayerNorm.bias"), zero(h)?);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}encoder.layer.{l}");
            for proj in ["query", "key", "value"] {
                ts.insert(format!("{p}.attention.self.{proj}.weight"), t(&[h, h])?);
                ts.insert(format!("{p}.attention.self.{proj}.bias"), zero(h)?);
            }
            ts.insert(format!("{p}.attention.output.dense.weight"), t(&[h, h])?);
            ts.insert(format!("{p}.attention.output.dense.bias"), zero(h)?);
            ts.insert(format!("{p}.attention.output.LayerNorm.weight"), one(h)?);
            ts.insert(format!("{p}.attention.output.LayerNorm.bias"), zero(h)?);
            ts.insert(format!("{p}.intermediate.dense.weight"), t(&[i, h])?);
            ts.insert(format!("{p}.intermediate.dense.bias"), zero(i)?);
            ts.insert(format!("{p}.output.dense.weight"), t(&[h, i])?);
            ts.insert(format!("{p}.output.dense.bias"), zero(h)?);
            ts.insert(format!("{p}.output.LayerNorm.weight"), one(h)?);
            ts.insert(format!("{p}.output.LayerNorm.bias"), zero(h)?);
        }
        let path = dir.join("model.safetensors");
        safetensors::save(&ts, &path)?;
        Ok(path)
    }

    fn load_toy(
        path: &std::path::Path,
        cfg: &BertConfig,
        device: &Device,
    ) -> Result<BertEmbeddingModel> {
        let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
            vec![path.to_path_buf()],
            Vec::new(),
            Some(DType::F32),
            device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
        )?;
        let metadata = loading_metadata(device, cfg.num_hidden_layers)?;
        BertEmbeddingModel::new(cfg, vb, false, metadata, AttentionImplementation::Eager)
    }

    // Mean-pool over tokens then L2-normalize — the sentence-transformers default that the
    // pipeline applies on top of the model's token states.
    fn mean_pool_norm(hidden: &Tensor) -> Result<Tensor> {
        let pooled = hidden.mean(1)?; // (b, hidden)
        let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
        pooled.broadcast_div(&norm)
    }

    #[test]
    fn bert_registry_dispatch() {
        use crate::pipeline::EmbeddingLoaderType;
        assert_eq!(
            EmbeddingLoaderType::from_causal_lm_name("BertModel").unwrap(),
            EmbeddingLoaderType::Bert
        );
        assert_eq!(
            EmbeddingLoaderType::from_causal_lm_name("BertForMaskedLM").unwrap(),
            EmbeddingLoaderType::Bert
        );
    }

    #[test]
    fn xlmr_registry_dispatch() {
        use crate::pipeline::EmbeddingLoaderType;
        for name in [
            "XLMRobertaModel",
            "XLMRobertaForMaskedLM",
            "RobertaModel",
            "RobertaForMaskedLM",
        ] {
            assert_eq!(
                EmbeddingLoaderType::from_causal_lm_name(name).unwrap(),
                EmbeddingLoaderType::Bert
            );
        }
        for name in ["xlmroberta", "roberta", "bert"] {
            assert_eq!(
                name.parse::<EmbeddingLoaderType>().unwrap(),
                EmbeddingLoaderType::Bert
            );
            let de: EmbeddingLoaderType = serde_json::from_str(&format!("\"{name}\"")).unwrap();
            assert_eq!(de, EmbeddingLoaderType::Bert);
        }
    }

    #[test]
    fn roberta_position_ids_match_hf() -> Result<()> {
        let device = Device::Cpu;
        // Hand-computed against HF `create_position_ids_from_input_ids` with
        // padding_idx 1: positions = cumsum(ids != pad) * (ids != pad) + pad.
        // Real tokens start at padding_idx + 1 = 2 (the RoBERTa offset); pads stay at 1.
        let ids = Tensor::from_vec(
            vec![
                0u32, 5, 6, 2, // no padding
                0, 5, 1, 1, // trailing padding
                1, 1, 1, 1, // all padding
                0, 1, 5, 6, // padding in the middle
            ],
            (4, 4),
            &device,
        )?;
        let pos = roberta_position_ids(&ids, 1)?;
        assert_eq!(
            pos.to_vec2::<u32>()?,
            vec![
                vec![2, 3, 4, 5],
                vec![2, 3, 1, 1],
                vec![1, 1, 1, 1],
                vec![2, 1, 3, 4],
            ]
        );

        // Same formula with padding_idx 0.
        let ids = Tensor::from_vec(vec![0u32, 5, 6, 0, 3, 4, 0, 0], (2, 4), &device)?;
        let pos = roberta_position_ids(&ids, 0)?;
        assert_eq!(
            pos.to_vec2::<u32>()?,
            vec![vec![0, 1, 2, 0], vec![1, 2, 0, 0]]
        );

        // The formula must not depend on the input_ids dtype: the embedding lookup
        // accepts U8, U32 and I64 indices, so all three must produce identical ids.
        let as_u8 = Tensor::from_vec(
            vec![0u8, 5, 6, 2, 0, 5, 1, 1, 1, 1, 1, 1, 0, 1, 5, 6],
            (4, 4),
            &device,
        )?;
        let as_i64 = Tensor::from_vec(
            vec![0i64, 5, 6, 2, 0, 5, 1, 1, 1, 1, 1, 1, 0, 1, 5, 6],
            (4, 4),
            &device,
        )?;
        let expected = vec![
            vec![2, 3, 4, 5],
            vec![2, 3, 1, 1],
            vec![1, 1, 1, 1],
            vec![2, 1, 3, 4],
        ];
        assert_eq!(roberta_position_ids(&as_u8, 1)?.to_vec2::<u32>()?, expected);
        assert_eq!(
            roberta_position_ids(&as_i64, 1)?.to_vec2::<u32>()?,
            expected
        );
        Ok(())
    }

    #[test]
    fn host_padding_check_preserves_real_zero_and_internal_padding() -> Result<()> {
        let ids = Tensor::new(&[[0u32, 2, 3], [0, 1, 3]], &Device::Cpu)?;
        assert!(unpadded_on_host(&ids.narrow(0, 0, 1)?, Some(1))?);
        assert!(!unpadded_on_host(&ids, Some(1))?);
        assert!(!unpadded_on_host(&ids, Some(0))?);
        assert!(unpadded_on_host(&ids, None)?);
        assert!(!unpadded_on_host(&ids.to_dtype(DType::I64)?, Some(1))?);
        Ok(())
    }

    #[test]
    fn xlmr_toy_forward_cls_pool() -> Result<()> {
        use crate::embedding_models::{Normalize, Pooling};
        use hanzo_ml::IndexOp;

        let device = Device::Cpu;
        // Tiny XLM-R config: single token type, pad 1, RoBERTa position ids.
        let cfg = BertConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 20,
            type_vocab_size: 1,
            pad_token_id: Some(1),
            model_type: Some("xlm-roberta".to_string()),
            architecture: None,
        };
        let flash = FlashParams::empty(true);
        let ids = Tensor::from_vec(vec![0u32, 5, 6, 2], (1, 4), &device)?;
        let pool: Pooling =
            serde_json::from_str(r#"{"embedding_dimension": 16, "pooling_mode": "cls"}"#).unwrap();

        // Both weight layouts: bare (sentence-transformers) and "roberta."-prefixed (HF).
        for prefix in ["", "roberta."] {
            let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
            let path = write_checkpoint(&cfg, dir.path(), prefix)?;
            let model = load_toy(&path, &cfg, &device)?;
            let hidden = model.forward(&ids, &flash)?;
            assert_eq!(hidden.dims3()?, (1, 4, cfg.hidden_size));
            let flat = hidden.flatten_all()?.to_vec1::<f32>()?;
            assert!(
                flat.iter().all(|x| x.is_finite()),
                "embeddings must be finite"
            );

            // CLS pooling (bge-m3's 1_Pooling) picks token 0; Normalize makes it unit length.
            let pooled = pool.forward(&hidden)?;
            let cls = hidden.i((.., 0, ..))?;
            assert_eq!(pooled.to_vec2::<f32>()?, cls.to_vec2::<f32>()?);
            let normed = Normalize.forward(&pooled)?;
            let sq = normed.sqr()?.sum_all()?.to_scalar::<f32>()?;
            assert!(
                (sq - 1.0).abs() < 1e-5,
                "normalized embedding must be unit length"
            );

            // Trailing padding must not move the CLS embedding: pad tokens sit at
            // position padding_idx and are masked out of attention.
            let padded = Tensor::from_vec(vec![0u32, 5, 6, 2, 1, 1], (1, 6), &device)?;
            let cls_padded = pool.forward(&model.forward(&padded, &flash)?)?;
            let diff = (cls_padded - cls)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(
                diff < 1e-5,
                "padding must not change the CLS embedding (diff {diff})"
            );
        }
        Ok(())
    }

    #[test]
    fn xlmr_forward_leading_padding() -> Result<()> {
        use crate::embedding_models::Pooling;
        use hanzo_ml::IndexOp;

        let device = Device::Cpu;
        let cfg = BertConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 20,
            type_vocab_size: 1,
            pad_token_id: Some(1),
            model_type: Some("xlm-roberta".to_string()),
            architecture: None,
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path(), "roberta.")?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(true);

        // Leading padding, no padding, and all padding in one batch. The U32
        // position ids feed the embedding lookup (`index_select` accepts U32),
        // so the forward pass must succeed for every layout without panicking.
        let ids = Tensor::from_vec(
            vec![
                1u32, 1, 5, 6, // leading padding
                0, 5, 6, 2, // no padding
                1, 1, 1, 1, // all padding
            ],
            (3, 4),
            &device,
        )?;
        assert_eq!(
            roberta_position_ids(&ids, 1)?.to_vec2::<u32>()?,
            vec![vec![1, 1, 2, 3], vec![2, 3, 4, 5], vec![1, 1, 1, 1],]
        );

        let hidden = model.forward(&ids, &flash)?;
        assert_eq!(hidden.dims3()?, (3, 4, cfg.hidden_size));
        assert!(
            hidden
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|x| x.is_finite()),
            "embeddings must be finite for leading/all padding"
        );

        // CLS pooling still selects token 0 of each row.
        let pool: Pooling =
            serde_json::from_str(r#"{"embedding_dimension": 16, "pooling_mode": "cls"}"#).unwrap();
        let pooled = pool.forward(&hidden)?;
        assert_eq!(
            pooled.to_vec2::<f32>()?,
            hidden.i((.., 0, ..))?.to_vec2::<f32>()?
        );

        // Leading padding must not move the representations of the real tokens:
        // the pad columns are masked out of attention and pinned to padding_idx,
        // so a sequence run with and without leading padding produces the same
        // hidden state for every non-pad token position.
        // Row 0 is `[1, 1, 5, 6]`; the unpadded `[5, 6]` is its last two columns.
        let unpadded = Tensor::from_vec(vec![5u32, 6], (1, 2), &device)?;
        let unpadded_hidden = model.forward(&unpadded, &flash)?;
        let padded_tokens = hidden.i((0, 2..4, ..))?;
        let unpadded_tokens = unpadded_hidden.i((0, .., ..))?;
        let token_diff = (padded_tokens - unpadded_tokens)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            token_diff < 1e-4,
            "leading padding must not change non-pad token states (diff {token_diff})"
        );

        // The full-sequence (mean-pooled) embedding must also be equal with and
        // without leading padding, once the pad positions are masked out of the
        // pool (sentence-transformers "mean" pooling weights by the attention mask).
        let mean_ignore_pad = |hidden: &Tensor, mask: &[f32]| -> Result<Tensor> {
            let (_, seq_len, _) = hidden.dims3()?;
            let weights = Tensor::from_vec(mask.to_vec(), (1, seq_len, 1), &device)?;
            let weighted = hidden.broadcast_mul(&weights)?;
            let total: f32 = mask.iter().sum();
            weighted.sum(1)?.affine(1.0 / f64::from(total), 0.0)
        };
        let pad_embedding = mean_ignore_pad(&hidden, &[0.0, 0.0, 1.0, 1.0])?.i((0, ..))?;
        let unpadded_embedding = mean_ignore_pad(&unpadded_hidden, &[1.0, 1.0])?.i((0, ..))?;
        let embedding_diff = (pad_embedding - unpadded_embedding)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            embedding_diff < 1e-4,
            "leading padding must not change the mean-pooled embedding (diff {embedding_diff})"
        );
        Ok(())
    }

    #[test]
    fn bert_toy_forward_embeds() -> Result<()> {
        let device = Device::Cpu;
        let cfg = BertConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-12,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            pad_token_id: Some(0),
            model_type: None,
            architecture: None,
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path(), "")?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(true);

        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
        let hidden = model.forward(&ids, &flash)?;
        assert_eq!(hidden.dims3()?, (1, 5, cfg.hidden_size));
        let flat = hidden.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            flat.iter().all(|x| x.is_finite()),
            "embeddings must be finite"
        );

        // Sanity: pooled+normalized embedding of the same sequence is self-identical
        // (cosine == 1), and a different sequence differs (cosine < 1).
        let e1 = mean_pool_norm(&hidden)?;
        let e1b = mean_pool_norm(&model.forward(&ids, &flash)?)?;
        let ids2 = Tensor::from_vec(vec![6u32, 7, 8, 9, 10], (1, 5), &device)?;
        let e2 = mean_pool_norm(&model.forward(&ids2, &flash)?)?;
        let cos =
            |a: &Tensor, b: &Tensor| -> Result<f32> { a.mul(b)?.sum_all()?.to_scalar::<f32>() };
        assert!(
            (cos(&e1, &e1b)? - 1.0).abs() < 1e-5,
            "identical inputs must cosine to 1"
        );
        assert!(cos(&e1, &e2)? < 0.999, "distinct inputs must differ");
        Ok(())
    }

    #[test]
    fn test_bert_config_defaults() {
        let json = r#"{}"#;
        let cfg: BertConfig = serde_json::from_str(json).unwrap();

        assert_eq!(cfg.vocab_size, 30522);
        assert_eq!(cfg.hidden_size, 768);
        assert_eq!(cfg.num_hidden_layers, 12);
        assert_eq!(cfg.num_attention_heads, 12);
        assert_eq!(cfg.intermediate_size, 3072);
    }

    #[test]
    fn test_bert_config_minilm() {
        // all-MiniLM-L6-v2 config
        let json = r#"{
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 6,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "hidden_act": "gelu",
            "max_position_embeddings": 512,
            "type_vocab_size": 2
        }"#;
        let cfg: BertConfig = serde_json::from_str(json).unwrap();

        assert_eq!(cfg.hidden_size, 384);
        assert_eq!(cfg.num_hidden_layers, 6);
        assert_eq!(cfg.head_dim(), 32); // 384 / 12
    }

    #[test]
    fn test_xlmr_config_bge_m3() {
        // BAAI/bge-m3 config (trimmed to the fields this model reads).
        let json = r#"{
            "architectures": ["XLMRobertaModel"],
            "model_type": "xlm-roberta",
            "vocab_size": 250002,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "intermediate_size": 4096,
            "hidden_act": "gelu",
            "max_position_embeddings": 8194,
            "type_vocab_size": 1,
            "pad_token_id": 1
        }"#;
        let cfg: BertConfig = serde_json::from_str(json).unwrap();

        assert_eq!(cfg.vocab_size, 250002);
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.max_position_embeddings, 8194);
        assert_eq!(cfg.type_vocab_size, 1);
        assert_eq!(cfg.head_dim(), 64); // 1024 / 16
        assert_eq!(
            cfg.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );

        // Classic BERT (no model_type) keeps the arange scheme; "roberta" selects
        // the counting scheme just like "xlm-roberta".
        let bert: BertConfig = serde_json::from_str(r#"{"pad_token_id": 0}"#).unwrap();
        assert_eq!(bert.position_id_mode(), PositionIdMode::Bert);
        let roberta: BertConfig =
            serde_json::from_str(r#"{"model_type": "roberta", "pad_token_id": 1}"#).unwrap();
        assert_eq!(
            roberta.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );

        // model_type is matched case-insensitively and with either spelling
        // ("xlm-roberta" / "xlm_roberta" / "XLM-RoBERTa").
        for model_type in ["xlm-roberta", "xlm_roberta", "XLM-RoBERTa", "RoBerta"] {
            let cfg: BertConfig =
                serde_json::from_str(&format!(r#"{{"model_type": "{model_type}"}}"#)).unwrap();
            assert_eq!(
                cfg.position_id_mode(),
                PositionIdMode::Roberta { padding_idx: 1 },
                "model_type {model_type} must select RoBERTa positions"
            );
        }

        // The dispatch path records the architecture from `architectures`, so a
        // RoBERTa-family checkpoint whose config omits or misspells model_type
        // still gets RoBERTa position ids instead of silently falling back to
        // classic BERT positions.
        let no_model_type: BertConfig =
            BertConfig::from_json(r#"{"architectures": ["XLMRobertaModel"], "pad_token_id": 1}"#)
                .unwrap();
        assert_eq!(
            no_model_type.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );
        let roberta_arch: BertConfig =
            BertConfig::from_json(r#"{"architectures": ["RobertaModel"]}"#).unwrap();
        assert_eq!(
            roberta_arch.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );
        let misspelled: BertConfig = BertConfig::from_json(
            r#"{"architectures": ["XLMRobertaForMaskedLM"], "model_type": "xlm_robert"}"#,
        )
        .unwrap();
        assert_eq!(
            misspelled.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );
        let bert_arch: BertConfig =
            BertConfig::from_json(r#"{"architectures": ["BertModel"], "pad_token_id": 0}"#)
                .unwrap();
        assert_eq!(bert_arch.position_id_mode(), PositionIdMode::Bert);
    }

    #[test]
    fn roberta_pad_token_default_is_shared() {
        // A RoBERTa/XLM-R config that omits pad_token_id falls back to HF's
        // default of 1 for both the position ids and attention masking.
        let cfg = BertConfig::from_json(r#"{"model_type": "xlm-roberta"}"#).unwrap();
        assert_eq!(cfg.effective_pad_token_id(), Some(1));
        assert_eq!(
            cfg.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );

        // Classic BERT without pad_token_id keeps no masking (None) and the
        // arange position scheme.
        let bert = BertConfig::from_json(r#"{"model_type": "bert"}"#).unwrap();
        assert_eq!(bert.effective_pad_token_id(), None);
        assert_eq!(bert.position_id_mode(), PositionIdMode::Bert);

        // An explicit pad_token_id always wins for both consumers.
        let explicit =
            BertConfig::from_json(r#"{"model_type": "roberta", "pad_token_id": 0}"#).unwrap();
        assert_eq!(explicit.effective_pad_token_id(), Some(0));
        assert_eq!(
            explicit.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 0 }
        );
    }
    /// Reads a little-endian float32 `.npy` matrix (C order) as rows.
    fn read_npy_f32_rows(path: &std::path::Path) -> Vec<Vec<f32>> {
        let bytes = std::fs::read(path).expect("read reference .npy");
        assert_eq!(&bytes[..6], b"\x93NUMPY", "not an .npy file");
        let (prefix, header_len) = if bytes[6] == 1 {
            (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize + 10)
        } else {
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            (12, len as usize + 12)
        };
        let header = std::str::from_utf8(&bytes[prefix..header_len]).unwrap();
        assert!(
            header.contains("<f4") && header.contains("False"),
            "need C-order <f4: {header}"
        );
        let shape = header.split("shape").nth(1).unwrap();
        let dims: Vec<usize> = shape
            .split(['(', ')'])
            .nth(1)
            .unwrap()
            .split(',')
            .filter_map(|d| d.trim().parse().ok())
            .collect();
        let values: Vec<f32> = bytes[header_len..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(values.len(), dims[0] * dims[1]);
        values.chunks(dims[1]).map(|r| r.to_vec()).collect()
    }

    fn cls_unit(hidden: &Tensor, row: usize) -> Result<Vec<f32>> {
        let cls = hidden
            .get(row)?
            .get(0)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt();
        Ok(cls.iter().map(|x| x / norm).collect())
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
        let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb)
    }

    // Real-weight parity for BAAI/bge-m3 against FP32 sentence-transformers reference
    // vectors (CLS pooling, normalized). Uses the reference token ids so a tokenizer
    // difference cannot hide a model error. Each sentence runs alone and inside one
    // right-padded batch; both must match the reference. Run with:
    //   XLMR_MODEL_DIR=/path/to/bge-m3 (config.json + FP32 model.safetensors)
    //   XLMR_REFERENCE_DIR=/path/to/conformance (bge-m3.jsonl + bge-m3.npy)
    //     cargo test -p hanzo-engine xlmr_bge_m3_real_weights -- --ignored --nocapture
    #[test]
    #[ignore = "requires BAAI/bge-m3 weights and reference vectors; set XLMR_MODEL_DIR and XLMR_REFERENCE_DIR"]
    fn xlmr_bge_m3_real_weights() -> Result<()> {
        let dir = std::env::var("XLMR_MODEL_DIR").expect("set XLMR_MODEL_DIR");
        let refs = std::env::var("XLMR_REFERENCE_DIR").expect("set XLMR_REFERENCE_DIR");
        let dir = std::path::Path::new(&dir);
        let refs = std::path::Path::new(&refs);
        let device = Device::Cpu;

        let config =
            std::fs::read_to_string(dir.join("config.json")).map_err(hanzo_ml::Error::wrap)?;
        let cfg = BertConfig::from_json(&config)?;
        assert_eq!(
            cfg.position_id_mode(),
            PositionIdMode::Roberta { padding_idx: 1 }
        );

        let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
            vec![dir.join("model.safetensors")],
            Vec::new(),
            Some(DType::F32),
            &device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
        )?;
        let metadata = loading_metadata(&device, cfg.num_hidden_layers)?;
        let model =
            BertEmbeddingModel::new(&cfg, vb, false, metadata, AttentionImplementation::Eager)?;

        let rows: Vec<Vec<u32>> = std::fs::read_to_string(refs.join("bge-m3.jsonl"))
            .map_err(hanzo_ml::Error::wrap)?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            // The reference vectors cover the corpus sentences; the truncation
            // probes (truncated: true) carry token ids only.
            .filter(|v| v["truncated"] != serde_json::Value::Bool(true))
            .map(|v| {
                v["token_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_u64().unwrap() as u32)
                    .collect()
            })
            .collect();
        let expected = read_npy_f32_rows(&refs.join("bge-m3.npy"));
        assert_eq!(rows.len(), expected.len());

        let mut min_single = f64::MAX;
        for (ids, want) in rows.iter().zip(&expected) {
            let input = Tensor::from_vec(ids.clone(), (1, ids.len()), &device)?;
            let hidden = model.forward(&input, &FlashParams::empty(true))?;
            min_single = min_single.min(cosine(&cls_unit(&hidden, 0)?, want));
        }

        let max_len = rows.iter().map(Vec::len).max().unwrap();
        let mut padded = Vec::with_capacity(rows.len() * max_len);
        for ids in &rows {
            padded.extend_from_slice(ids);
            padded.extend(std::iter::repeat_n(1u32, max_len - ids.len()));
        }
        let batch = Tensor::from_vec(padded, (rows.len(), max_len), &device)?;
        let hidden = model.forward(&batch, &FlashParams::empty(true))?;
        let mut min_batch = f64::MAX;
        for (i, want) in expected.iter().enumerate() {
            min_batch = min_batch.min(cosine(&cls_unit(&hidden, i)?, want));
        }

        println!(
            "bge-m3: {} sentences, min cosine single {min_single:.6}, padded batch {min_batch:.6}",
            rows.len()
        );
        assert!(min_single >= 0.9999, "single-sentence cosine {min_single}");
        assert!(min_batch >= 0.9999, "padded-batch cosine {min_batch}");
        Ok(())
    }
}
