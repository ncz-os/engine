//! BERT-based embedding model for sentence-transformers compatibility
//!
//! This module implements BERT (Bidirectional Encoder Representations from Transformers)
//! for embedding generation, compatible with sentence-transformers models like:
//! - sentence-transformers/all-MiniLM-L6-v2
//! - sentence-transformers/all-mpnet-base-v2
//! - BAAI/bge-small-en-v1.5
//! - thenlper/gte-small
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use super::cpu_attention::{self, Mask};
use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, SdpaParams},
    device_map::DeviceMapper,
    layers::{embedding, linear, Activation, Sdpa},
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

// Large vocabularies cost hundreds of MiB on discrete GPUs. Transfer only the gathered rows.
pub(crate) fn word_embedding_table(
    vocab_size: usize,
    hidden_size: usize,
    vb: ShardedVarBuilder,
) -> Result<Embedding> {
    let vb = if vb.device().is_cuda()
        && !crate::utils::normal::is_integrated_gpu(vb.device())
        && vocab_size
            .saturating_mul(hidden_size)
            .saturating_mul(vb.dtype().size_in_bytes())
            >= HOST_WORD_TABLE_BYTES
    {
        vb.set_device(Device::Cpu)
    } else {
        vb
    };
    embedding(vocab_size, hidden_size, vb, &None)
}

pub(crate) fn lookup_words(table: &Embedding, input_ids: &Tensor) -> Result<Tensor> {
    let word_ids = input_ids.to_device(table.embeddings().device())?;
    table.forward(&word_ids)?.to_device(input_ids.device())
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
}

impl BertConfig {
    fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// LayerNorm that always accumulates mean/variance/scale in `F32` before casting back to the
/// caller's dtype (matching PyTorch `F.layer_norm` and `llama.cpp`). Prevents FP16 variance
/// overflow on deep post-norm encoders such as BGE-M3 / XLM-RoBERTa-Large.
pub(crate) struct F32LayerNorm {
    inner: LayerNorm,
}

impl F32LayerNorm {
    pub(crate) fn new(size: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let config = LayerNormConfig {
            eps,
            ..Default::default()
        };
        let weight = vb.get(size, "weight")?.to_dtype(DType::F32)?;
        let inner = if config.affine {
            let bias = vb.get(size, "bias")?.to_dtype(DType::F32)?;
            LayerNorm::new(weight, bias, config.eps)
        } else {
            LayerNorm::new_no_bias(weight, config.eps)
        };
        Ok(Self { inner })
    }

    pub(crate) fn forward_f32(&self, xs_f32: &Tensor) -> Result<Tensor> {
        self.inner.forward(xs_f32)
    }

    pub(crate) fn forward_with_residual(
        &self,
        hidden_states: &Tensor,
        residual: &Tensor,
    ) -> Result<Tensor> {
        let orig_dtype = residual.dtype();
        if orig_dtype != DType::F32 {
            let sum = (hidden_states.to_dtype(DType::F32)? + residual.to_dtype(DType::F32)?)?;
            self.inner.forward(&sum)?.to_dtype(orig_dtype)
        } else {
            let sum = (hidden_states + residual)?;
            self.inner.forward(&sum)
        }
    }
}

/// BERT embeddings: word + position + token_type + LayerNorm
struct BertEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: F32LayerNorm,
}

impl BertEmbeddings {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let word_embeddings =
            word_embedding_table(cfg.vocab_size, cfg.hidden_size, vb.pp("word_embeddings"))?;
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
        let ln = F32LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?;

        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm: ln,
        })
    }

    fn forward(&self, input_ids: &Tensor, token_type_ids: Option<&Tensor>) -> Result<Tensor> {
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();

        // Word embeddings
        let word_embeds = lookup_words(&self.word_embeddings, input_ids)?;
        let orig_dtype = word_embeds.dtype();

        // Position embeddings (0, 1, 2, ..., seq_len-1)
        let position_ids = Tensor::arange(0u32, seq_len as u32, device)?
            .unsqueeze(0)?
            .expand((batch_size, seq_len))?;
        let position_embeds = self.position_embeddings.forward(&position_ids)?;

        // Token type embeddings (default to zeros if not provided)
        let token_type_embeds = match token_type_ids {
            Some(tids) => self.token_type_embeddings.forward(tids)?,
            None => {
                let zeros = Tensor::zeros((batch_size, seq_len), DType::U32, device)?;
                self.token_type_embeddings.forward(&zeros)?
            }
        };

        // Sum embeddings and apply LayerNorm in F32 to prevent FP16 overflow.
        if orig_dtype != DType::F32 {
            let sum = ((word_embeds.to_dtype(DType::F32)?
                + position_embeds.to_dtype(DType::F32)?)?
                + token_type_embeds.to_dtype(DType::F32)?)?;
            self.layer_norm.forward_f32(&sum)?.to_dtype(orig_dtype)
        } else {
            let sum = ((word_embeds + position_embeds)? + token_type_embeds)?;
            self.layer_norm.forward_f32(&sum)
        }
    }
}

/// BERT self-attention backed by fused [`Sdpa`] (Metal `steel_attention`, CUDA FlashAttention,
/// or CPU/tiled F32 SDPA).
struct BertSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    num_attention_heads: usize,
    attention_head_size: usize,
    sdpa_params: SdpaParams,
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
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (attention_head_size as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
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

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        tracing::debug!("BertSelfAttention input shape: {:?}", hidden_states.shape());

        let query = project(&self.query, hidden_states)?;
        let key = project(&self.key, hidden_states)?;
        let value = project(&self.value, hidden_states)?;

        let query = self.transpose_for_scores(&query)?.contiguous()?;
        let key = self.transpose_for_scores(&key)?.contiguous()?;
        let value = self.transpose_for_scores(&value)?.contiguous()?;

        if query.device().is_cpu()
            && query.dtype() != DType::F64
            && !query.track_op()
            && !key.track_op()
            && !value.track_op()
        {
            let context = cpu_attention::forward(
                &query,
                &key,
                &value,
                (self.attention_head_size as f32).sqrt().recip(),
                Mask::Bidirectional(attention_mask),
            )?;
            let context = context.transpose(1, 2)?;
            let (batch_size, seq_len, _, _) = context.dims4()?;
            return context.reshape((
                batch_size,
                seq_len,
                self.num_attention_heads * self.attention_head_size,
            ));
        }

        let attn_mask = match attention_mask {
            Some(mask) => AttentionMask::Custom(mask.clone()),
            None => AttentionMask::None,
        };
        let mut bidir_flash = flash_params.clone();
        bidir_flash.causal = false;

        let context = Sdpa.run_attention(
            &query,
            &key,
            &value,
            &attn_mask,
            Some(&bidir_flash),
            &self.sdpa_params,
        )?;
        let context = context.transpose(1, 2)?;
        let (batch_size, seq_len, _, _) = context.dims4()?;
        context.reshape((
            batch_size,
            seq_len,
            self.num_attention_heads * self.attention_head_size,
        ))
    }
}

/// BERT self-output (output projection + F32 residual + F32 layernorm)
struct BertSelfOutput {
    dense: Linear,
    layer_norm: F32LayerNorm,
}

impl BertSelfOutput {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dense = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("dense"))?;
        let layer_norm =
            F32LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?;

        Ok(Self { dense, layer_norm })
    }

    fn forward(&self, hidden_states: &Tensor, input_tensor: &Tensor) -> Result<Tensor> {
        let hidden_states = project(&self.dense, hidden_states)?;
        self.layer_norm
            .forward_with_residual(&hidden_states, input_tensor)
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

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let self_output =
            self.self_attention
                .forward(hidden_states, attention_mask, flash_params)?;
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

/// BERT output layer (FFN contraction + F32 residual + F32 layernorm)
struct BertOutput {
    dense: Linear,
    layer_norm: F32LayerNorm,
}

impl BertOutput {
    fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dense = linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("dense"))?;
        let layer_norm =
            F32LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?;

        Ok(Self { dense, layer_norm })
    }

    fn forward(&self, hidden_states: &Tensor, input_tensor: &Tensor) -> Result<Tensor> {
        let hidden_states = project(&self.dense, hidden_states)?;
        self.layer_norm
            .forward_with_residual(&hidden_states, input_tensor)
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

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let attention_output =
            self.attention
                .forward(hidden_states, attention_mask, flash_params)?;
        let intermediate_output = self.intermediate.forward(&attention_output)?;
        self.output.forward(&intermediate_output, &attention_output)
    }
}

/// BERT encoder (stack of transformer layers)
pub(crate) struct BertEncoder {
    layers: Vec<BertLayer>,
}

impl BertEncoder {
    pub(crate) fn new(cfg: &BertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BertLayer::new(cfg, vb.pp(format!("layer.{i}")))?);
        }
        Ok(Self { layers })
    }

    pub(crate) fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
        flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let mut hidden_states = hidden_states.clone();
        for layer in &self.layers {
            hidden_states = layer.forward(&hidden_states, attention_mask, flash_params)?;
        }
        Ok(hidden_states)
    }
}

/// Create additive attention mask `[batch_size, 1, 1, seq_len]` masking `pad_token_id`.
///
/// Returns `Ok(None)` when `pad_token_id` is absent or no token in `input_ids` equals
/// `pad_token_id`, allowing fused SDPA kernels (Metal `steel_attention`, CUDA FlashAttention,
/// CPU FlashAttention) to run their unmasked O(L) fast path.
pub(crate) fn make_attention_mask(
    input_ids: &Tensor,
    pad_token_id: Option<usize>,
) -> Result<Option<Tensor>> {
    let Some(pad_id) = pad_token_id else {
        return Ok(None);
    };
    let pad_u32 = pad_id as u32;
    let has_pad = input_ids
        .to_vec2::<u32>()?
        .iter()
        .any(|row| row.contains(&pad_u32));
    if !has_pad {
        return Ok(None);
    }

    // 1 for real tokens, 0 for padding
    let attention_mask = input_ids.ne(pad_u32)?.to_dtype(DType::F32)?;

    // Expand to [batch_size, 1, 1, seq_len] for broadcasting
    let extended_mask = attention_mask.unsqueeze(1)?.unsqueeze(2)?;

    // Convert to attention bias: 0 -> large negative, 1 -> 0
    // Using -10000.0 instead of NEG_INFINITY to avoid BF16/F16 precision issues
    // (1.0 - mask) * -10000.0
    let ones = Tensor::ones_like(&extended_mask)?;
    let inverted = ones.sub(&extended_mask)?;
    let mask_value = Tensor::new(-10000.0f32, input_ids.device())?;
    let extended_mask = inverted.broadcast_mul(&mask_value)?;

    Ok(Some(extended_mask))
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

        // Sentence-transformers models don't have "bert." prefix
        // Standard BERT models do, so we try both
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
        make_attention_mask(input_ids, self.cfg.pad_token_id)
    }
}

impl EmbeddingModel for BertEmbeddingModel {
    fn batch_pad_token(&self) -> Option<u32> {
        self.cfg.pad_token_id.and_then(|id| u32::try_from(id).ok())
    }

    fn forward(&self, input_ids: &Tensor, flash_params: &FlashParams) -> hanzo_ml::Result<Tensor> {
        tracing::debug!(
            "BertEmbeddingModel forward - input_ids shape: {:?}",
            input_ids.shape()
        );

        let hidden_states = self.embeddings.forward(input_ids, None)?;
        tracing::debug!(
            "BertEmbeddingModel forward - after embeddings shape: {:?}, dtype: {:?}",
            hidden_states.shape(),
            hidden_states.dtype()
        );

        // Create attention mask and convert to match hidden_states dtype
        let attention_mask = self.make_attention_mask(input_ids)?;
        let attention_mask = match attention_mask {
            Some(mask) => Some(mask.to_dtype(hidden_states.dtype())?),
            None => None,
        };

        let encoder_output =
            self.encoder
                .forward(&hidden_states, attention_mask.as_ref(), flash_params)?;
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
    // `bert.` prefix, `encoder.layer.{i}`, post-norm blocks).
    fn write_checkpoint(cfg: &BertConfig, dir: &std::path::Path) -> Result<std::path::PathBuf> {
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
            "embeddings.word_embeddings.weight".to_string(),
            t(&[cfg.vocab_size, h])?,
        );
        ts.insert(
            "embeddings.position_embeddings.weight".to_string(),
            t(&[cfg.max_position_embeddings, h])?,
        );
        ts.insert(
            "embeddings.token_type_embeddings.weight".to_string(),
            t(&[cfg.type_vocab_size, h])?,
        );
        ts.insert("embeddings.LayerNorm.weight".to_string(), one(h)?);
        ts.insert("embeddings.LayerNorm.bias".to_string(), zero(h)?);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{l}");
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
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path())?;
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
}
