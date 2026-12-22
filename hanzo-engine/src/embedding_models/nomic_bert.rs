//! Nomic-BERT embedding model (`nomic-ai/nomic-embed-text-v1.5`).
//!
//! This implements the `NomicBertModel` architecture (custom code upstream in
//! `nomic-ai/nomic-bert-2048`): a BERT-style bidirectional encoder with rotary position
//! embeddings on the query/key projections instead of absolute position embeddings, a fused
//! bias-free `Wqkv` projection, SwiGLU feed-forward blocks, and post-norm residuals
//! (`prenorm = false`).
//!
//! The model returns the full sequence of token states. The sentence-transformers pipeline
//! applies the `1_Pooling` mean-token pooling and `Normalize` modules from `modules.json` on
//! top, exactly as for the classic BERT encoder.
//!
//! Task prefixes are the caller's responsibility: `nomic-embed-text-v1.5` expects
//! `"search_query: "` for queries and `"search_document: "` for documents prepended to the
//! input text before tokenization. This module does not add them.
//!
//! Tensor names and the SwiGLU gate/up order follow the upstream reference implementation
//! `nomic-ai/nomic-bert-2048`, `modeling_hf_nomic_bert.py` (`NomciBertGatedMLP`:
//! `fc2(fc11(x) * silu(fc12(x)))`, so `fc12` is the gate) and `NomicBertAttention`
//! (`Wqkv` packs `[query, key, value]` along the output dimension).
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use hanzo_ml::{DType, Device, Module, Result, Tensor, D};
use hanzo_nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::Arc};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    device_map::{DeviceMappedMask, DeviceMapper},
    layers::{embedding, layer_norm, linear_b, RotaryEmbedding},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, EmbeddingModel, IsqModel, NormalLoadingMetadata,
    },
    serde_default_fn,
};
use hanzo_quant::{QuantMethod, ShardedVarBuilder};

// Defaults match nomic-ai/nomic-embed-text-v1.5 (config.json).
serde_default_fn!(usize, vocab_size_default, 30528);
serde_default_fn!(usize, n_embd_default, 768);
serde_default_fn!(usize, n_layer_default, 12);
serde_default_fn!(usize, n_head_default, 12);
serde_default_fn!(usize, n_inner_default, 3072);
serde_default_fn!(usize, n_positions_default, 8192);
serde_default_fn!(usize, type_vocab_size_default, 2);
serde_default_fn!(f64, layer_norm_epsilon_default, 1e-12);
serde_default_fn!(f64, rotary_emb_fraction_default, 1.0);
serde_default_fn!(f64, rotary_emb_base_default, 1000.0);

fn default_activation_function() -> String {
    "swiglu".to_string()
}

/// Nomic-BERT model configuration. Field names follow the upstream `nomic_bert` config
/// (`n_embd`, `n_layer`, ...). Published checkpoints also carry BERT-style duplicate fields
/// (`hidden_size`, `max_position_embeddings`, ...); those are ignored here, and the `nomic_bert`
/// names are authoritative (e.g. `n_positions` 8192, not `max_position_embeddings` 2048).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NomicBertConfig {
    #[serde(default = "vocab_size_default")]
    pub vocab_size: usize,
    #[serde(default = "n_embd_default")]
    pub n_embd: usize,
    #[serde(default = "n_layer_default")]
    pub n_layer: usize,
    #[serde(default = "n_head_default")]
    pub n_head: usize,
    #[serde(default = "n_inner_default")]
    pub n_inner: usize,
    #[serde(default = "n_positions_default")]
    pub n_positions: usize,
    #[serde(default = "type_vocab_size_default")]
    pub type_vocab_size: usize,
    #[serde(default = "layer_norm_epsilon_default")]
    pub layer_norm_epsilon: f64,
    #[serde(default = "rotary_emb_fraction_default")]
    pub rotary_emb_fraction: f64,
    #[serde(default = "rotary_emb_base_default")]
    pub rotary_emb_base: f64,
    #[serde(default)]
    pub rotary_emb_interleaved: bool,
    #[serde(default = "default_activation_function")]
    pub activation_function: String,
    #[serde(default)]
    pub qkv_proj_bias: bool,
    #[serde(default)]
    pub mlp_fc1_bias: bool,
    #[serde(default)]
    pub mlp_fc2_bias: bool,
    #[serde(default)]
    pub prenorm: bool,
    /// Pad token ID for masking.
    pub pad_token_id: Option<usize>,
}

impl NomicBertConfig {
    fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Number of head dimensions rotated by RoPE (`rotary_emb_fraction` of the head dim).
    fn rotary_dim(&self) -> usize {
        (self.head_dim() as f64 * self.rotary_emb_fraction) as usize
    }
}

/// Nomic-BERT embeddings: word + token_type, then LayerNorm (`emb_ln`). There are no absolute
/// position embeddings; position information comes from RoPE in the attention layers.
struct NomicBertEmbeddings {
    word_embeddings: Embedding,
    token_type_embeddings: Embedding,
    emb_ln: LayerNorm,
}

impl NomicBertEmbeddings {
    fn new(cfg: &NomicBertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let word_embeddings = embedding(
            cfg.vocab_size,
            cfg.n_embd,
            vb.pp("embeddings").pp("word_embeddings"),
            &None,
        )?;
        let token_type_embeddings = embedding(
            cfg.type_vocab_size,
            cfg.n_embd,
            vb.pp("embeddings").pp("token_type_embeddings"),
            &None,
        )?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_epsilon,
            ..Default::default()
        };
        let emb_ln = layer_norm(cfg.n_embd, ln_config, vb.pp("emb_ln"))?;

        Ok(Self {
            word_embeddings,
            token_type_embeddings,
            emb_ln,
        })
    }

    fn forward(&self, input_ids: &Tensor, token_type_ids: Option<&Tensor>) -> Result<Tensor> {
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();

        let word_embeds = self.word_embeddings.forward(input_ids)?;

        // Token type embeddings (default to zeros if not provided).
        let token_type_embeds = match token_type_ids {
            Some(tids) => self.token_type_embeddings.forward(tids)?,
            None => {
                let zeros = Tensor::zeros((batch_size, seq_len), DType::U32, device)?;
                self.token_type_embeddings.forward(&zeros)?
            }
        };

        let embeddings = (word_embeds + token_type_embeds)?;
        self.emb_ln.forward(&embeddings)
    }
}

/// Nomic-BERT self-attention: fused `Wqkv` projection, RoPE on query/key, scaled dot-product
/// attention, and the bias-controlled output projection.
struct NomicBertSelfAttention {
    wqkv: Linear,
    out_proj: Linear,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    head_dim: usize,
    /// NeoX (rotate-half) layout unless the config asks for interleaved pairs.
    is_neox: bool,
}

impl NomicBertSelfAttention {
    fn new(
        cfg: &NomicBertConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let all_head_size = cfg.n_head * head_dim;

        // Wqkv packs [query, key, value] along the output dimension (3 * hidden). Upstream
        // `NomicBertAttention` builds both Wqkv and out_proj with `bias=config.qkv_proj_bias`.
        let wqkv = linear_b(
            cfg.n_embd,
            3 * all_head_size,
            cfg.qkv_proj_bias,
            vb.pp("Wqkv"),
        )?;
        let out_proj = linear_b(
            all_head_size,
            cfg.n_embd,
            cfg.qkv_proj_bias,
            vb.pp("out_proj"),
        )?;

        Ok(Self {
            wqkv,
            out_proj,
            rotary_emb,
            num_heads: cfg.n_head,
            head_dim,
            is_neox: !cfg.rotary_emb_interleaved,
        })
    }

    fn transpose_for_scores(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, _) = x.dims3()?;
        x.reshape((batch_size, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let (batch_size, seq_len, _) = hidden_states.dims3()?;

        let qkv = self.wqkv.forward(hidden_states)?;
        let qkv = qkv.chunk(3, 2)?;
        let query = self.transpose_for_scores(&qkv[0])?.contiguous()?;
        let key = self.transpose_for_scores(&qkv[1])?.contiguous()?;
        let value = self.transpose_for_scores(&qkv[2])?.contiguous()?;

        // Rotary embeddings on query and key at positions 0..seq_len. The cos/sin cache holds
        // rotary_dim/2 columns, so a fractional rotary_emb_fraction rotates only the leading
        // dimensions and passes the rest through, as in the upstream reference.
        let (cos, sin) = self.rotary_emb.get_cos_sin()?;
        let mut cos = cos.narrow(0, 0, seq_len)?;
        let mut sin = sin.narrow(0, 0, seq_len)?;
        // The CUDA kernel takes one cache row for every token in the batch.
        if query.device().is_cuda() && batch_size > 1 {
            cos = cos.repeat((batch_size, 1))?;
            sin = sin.repeat((batch_size, 1))?;
        }
        let (query, key) =
            crate::layers::apply_rotary_selected_qk(&query, &key, &cos, &sin, self.is_neox)?;

        // Scaled dot-product attention (bidirectional).
        let key_t = key.transpose(2, 3)?.contiguous()?;
        let attention_scores = query.matmul(&key_t)?;
        let scale = (self.head_dim as f64).sqrt();
        let attention_scores = (attention_scores / scale)?;

        let attention_scores = match attention_mask {
            Some(mask) => attention_scores.broadcast_add(mask)?,
            None => attention_scores,
        };

        let attention_probs = hanzo_nn::ops::softmax(&attention_scores, D::Minus1)?;
        let context = attention_probs.matmul(&value)?;
        let context = context.transpose(1, 2)?;
        let context = context.reshape((batch_size, seq_len, self.num_heads * self.head_dim))?;

        self.out_proj.forward(&context)
    }
}

/// SwiGLU feed-forward: `fc2(fc11(x) * silu(fc12(x)))`. `fc12` is the gate (silu applied to
/// it), `fc11` the up projection; see `NomciBertGatedMLP` in the upstream reference.
struct NomicBertMlp {
    fc11: Linear,
    fc12: Linear,
    fc2: Linear,
}

impl NomicBertMlp {
    fn new(cfg: &NomicBertConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let fc11 = linear_b(cfg.n_embd, cfg.n_inner, cfg.mlp_fc1_bias, vb.pp("fc11"))?;
        let fc12 = linear_b(cfg.n_embd, cfg.n_inner, cfg.mlp_fc1_bias, vb.pp("fc12"))?;
        let fc2 = linear_b(cfg.n_inner, cfg.n_embd, cfg.mlp_fc2_bias, vb.pp("fc2"))?;
        Ok(Self { fc11, fc12, fc2 })
    }

    fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let up = self.fc11.forward(hidden_states)?;
        let gate = self.fc12.forward(hidden_states)?.silu()?;
        let hidden_states = up.mul(&gate)?;
        self.fc2.forward(&hidden_states)
    }
}

/// A single post-norm encoder block: attention + residual + `norm1`, then SwiGLU + residual +
/// `norm2` (`prenorm = false`).
struct NomicBertLayer {
    attn: NomicBertSelfAttention,
    mlp: NomicBertMlp,
    norm1: LayerNorm,
    norm2: LayerNorm,
}

impl NomicBertLayer {
    fn new(
        cfg: &NomicBertConfig,
        rotary_emb: Arc<RotaryEmbedding>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let attn = NomicBertSelfAttention::new(cfg, rotary_emb, vb.pp("attn"))?;
        let mlp = NomicBertMlp::new(cfg, vb.pp("mlp"))?;
        let ln_config = LayerNormConfig {
            eps: cfg.layer_norm_epsilon,
            ..Default::default()
        };
        let norm1 = layer_norm(cfg.n_embd, ln_config, vb.pp("norm1"))?;
        let norm2 = layer_norm(cfg.n_embd, ln_config, vb.pp("norm2"))?;
        Ok(Self {
            attn,
            mlp,
            norm1,
            norm2,
        })
    }

    fn forward(&self, hidden_states: &Tensor, attention_mask: Option<&Tensor>) -> Result<Tensor> {
        let attn_output = self.attn.forward(hidden_states, attention_mask)?;
        let hidden_states = self.norm1.forward(&(attn_output + hidden_states)?)?;
        let mlp_output = self.mlp.forward(&hidden_states)?;
        self.norm2.forward(&(mlp_output + hidden_states)?)
    }
}

/// Nomic-BERT encoder (stack of post-norm transformer layers).
struct NomicBertEncoder {
    layers: Vec<NomicBertLayer>,
}

impl NomicBertEncoder {
    fn new(
        cfg: &NomicBertConfig,
        vb: ShardedVarBuilder,
        mapper: &dyn DeviceMapper,
        real_device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        // One RoPE cache per device location, shared by the layers mapped to that device.
        // Build each cache only once (the first layer seen on that device) instead of
        // reallocating and discarding a cos/sin table for every layer.
        let mut ropes: HashMap<_, Arc<RotaryEmbedding>> = HashMap::new();
        for layer_idx in 0..cfg.n_layer {
            let device = mapper.device_for(layer_idx, false).unwrap_or(real_device);
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(device.location()) {
                e.insert(Arc::new(RotaryEmbedding::new_partial(
                    cfg.rotary_emb_base as f32,
                    cfg.rotary_dim(),
                    cfg.n_positions,
                    device,
                    !cfg.rotary_emb_interleaved,
                    dtype,
                )?));
            }
        }

        let vb_l = vb.pp("layers");
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for layer_idx in 0..cfg.n_layer {
            let device = mapper.device_for(layer_idx, false).unwrap_or(real_device);
            let rotary_emb = ropes
                .get(&device.location())
                .expect("No RoPE for device location!")
                .clone();
            layers.push(NomicBertLayer::new(
                cfg,
                rotary_emb,
                mapper.set_device(layer_idx, vb_l.pp(layer_idx), false),
            )?);
        }
        Ok(Self { layers })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &DeviceMappedMask,
        mapper: &dyn DeviceMapper,
    ) -> Result<Tensor> {
        let mut hidden_states = hidden_states.clone();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Move the activations onto this layer's device before running it; layers may be
            // split across devices (and differ from the embeddings device).
            hidden_states = mapper.map(hidden_states, layer_idx)?;
            let mask = attention_mask.get(hidden_states.device());
            hidden_states = layer.forward(&hidden_states, mask.as_option_tensor())?;
        }
        Ok(hidden_states)
    }
}

/// Main Nomic-BERT model for embeddings.
pub struct NomicBertEmbeddingModel {
    embeddings: NomicBertEmbeddings,
    encoder: NomicBertEncoder,
    device: Device,
    cfg: NomicBertConfig,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl NomicBertEmbeddingModel {
    pub fn new(
        cfg: &NomicBertConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !matches!(attention_mechanism, AttentionImplementation::Eager) {
            hanzo_ml::bail!("Nomic-BERT embedding model only supports Eager attention");
        }
        if cfg.prenorm {
            hanzo_ml::bail!(
                "Nomic-BERT embedding model only supports post-norm blocks (prenorm = false)"
            );
        }
        if cfg.activation_function != "swiglu" {
            hanzo_ml::bail!(
                "Nomic-BERT embedding model only supports the `swiglu` activation, got `{}`",
                cfg.activation_function
            );
        }
        if cfg.n_head == 0 || cfg.n_embd == 0 || !cfg.n_embd.is_multiple_of(cfg.n_head) {
            hanzo_ml::bail!("n_embd must be nonzero and divisible by a nonzero n_head");
        }
        let rotary_dim = cfg.rotary_dim();
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > cfg.head_dim() {
            hanzo_ml::bail!(
                "rotary_emb_fraction must yield an even rotary dim within the head dim, got {rotary_dim}"
            );
        }

        let mapper = normal_loading_metadata.mapper;
        let dtype = vb.dtype();

        let embeddings = NomicBertEmbeddings::new(cfg, mapper.set_nm_device(vb.clone(), false))?;
        let encoder = NomicBertEncoder::new(
            cfg,
            vb.pp("encoder"),
            &*mapper,
            &normal_loading_metadata.real_device,
            dtype,
        )?;

        Ok(Self {
            embeddings,
            encoder,
            device: normal_loading_metadata.real_device,
            cfg: cfg.clone(),
            mapper,
        })
    }

    /// Create an additive attention mask from input_ids (mask padding tokens), matching the
    /// classic BERT encoder path.
    fn make_attention_mask(&self, input_ids: &Tensor) -> Result<Option<Tensor>> {
        let (batch_size, seq_len) = input_ids.dims2()?;

        let attention_mask = if let Some(pad_id) = self.cfg.pad_token_id {
            // 1 for real tokens, 0 for padding.
            let mask = input_ids.ne(pad_id as u32)?;
            mask.to_dtype(DType::F32)?
        } else {
            Tensor::ones((batch_size, seq_len), DType::F32, input_ids.device())?
        };

        // Expand to [batch_size, 1, 1, seq_len] for broadcasting.
        let extended_mask = attention_mask.unsqueeze(1)?.unsqueeze(2)?;

        // Convert to attention bias: 0 -> large negative, 1 -> 0. Using -10000.0 instead of
        // NEG_INFINITY to avoid BF16 precision issues.
        let ones = Tensor::ones_like(&extended_mask)?;
        let inverted = ones.sub(&extended_mask)?;
        let mask_value = Tensor::new(-10000.0f32, input_ids.device())?;
        let extended_mask = inverted.broadcast_mul(&mask_value)?;

        Ok(Some(extended_mask))
    }
}

impl EmbeddingModel for NomicBertEmbeddingModel {
    fn forward(&self, input_ids: &Tensor, _flash_params: &FlashParams) -> Result<Tensor> {
        let hidden_states = self.embeddings.forward(input_ids, None)?;

        let attention_mask = self.make_attention_mask(input_ids)?;
        let attention_mask = match attention_mask {
            Some(mask) => AttentionMask::Custom(mask.to_dtype(hidden_states.dtype())?),
            None => AttentionMask::None,
        };
        // Replicate the mask once per unique layer device so each layer's attention runs
        // entirely on its own device, matching the mapped hidden states.
        let attention_mask = DeviceMappedMask::new(attention_mask, &*self.mapper)?;

        // Return the full sequence output (pooling is done in the pipeline).
        // Layers may sit on other devices; callers expect the result on `device()`.
        self.encoder
            .forward(&hidden_states, &attention_mask, &*self.mapper)?
            .to_device(&self.device)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for NomicBertEmbeddingModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        // Nomic-BERT uses plain (unquantized) linears in this implementation.
        (Vec::new(), &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn imatrix_names(&self) -> Result<Vec<Option<String>>> {
        Ok(Vec::new())
    }
}

impl AnyMoeBaseModelMixin for NomicBertEmbeddingModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceMapSetting;
    use hanzo_ml::safetensors;
    use hanzo_ml::IndexOp;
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

    fn toy_config() -> NomicBertConfig {
        NomicBertConfig {
            vocab_size: 24,
            n_embd: 16,
            n_layer: 2,
            n_head: 4,
            n_inner: 32,
            n_positions: 16,
            type_vocab_size: 2,
            layer_norm_epsilon: 1e-12,
            rotary_emb_fraction: 1.0,
            rotary_emb_base: 1000.0,
            rotary_emb_interleaved: false,
            activation_function: "swiglu".to_string(),
            qkv_proj_bias: false,
            mlp_fc1_bias: false,
            mlp_fc2_bias: false,
            prenorm: false,
            pad_token_id: Some(0),
        }
    }

    // Random-init checkpoint with the exact nomic-embed-text-v1.5 tensor keys (no `bert.`
    // prefix, `encoder.layers.{i}`, fused Wqkv, SwiGLU fc11/fc12/fc2, post-norm norm1/norm2).
    fn write_checkpoint(
        cfg: &NomicBertConfig,
        dir: &std::path::Path,
    ) -> Result<std::path::PathBuf> {
        let mut rng = StdRng::seed_from_u64(0x2026_1218);
        let mut t = |shape: &[usize]| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng.random_range(-0.08f32..0.08)).collect();
            Tensor::from_vec(data, shape, &Device::Cpu)
        };
        let one = |n: usize| Tensor::ones((n,), DType::F32, &Device::Cpu);
        let zero = |n: usize| Tensor::zeros((n,), DType::F32, &Device::Cpu);
        let h = cfg.n_embd;
        let i = cfg.n_inner;
        let mut ts = std::collections::HashMap::new();
        ts.insert(
            "embeddings.word_embeddings.weight".to_string(),
            t(&[cfg.vocab_size, h])?,
        );
        ts.insert(
            "embeddings.token_type_embeddings.weight".to_string(),
            t(&[cfg.type_vocab_size, h])?,
        );
        ts.insert("emb_ln.weight".to_string(), one(h)?);
        ts.insert("emb_ln.bias".to_string(), zero(h)?);
        for l in 0..cfg.n_layer {
            let p = format!("encoder.layers.{l}");
            ts.insert(format!("{p}.attn.Wqkv.weight"), t(&[3 * h, h])?);
            ts.insert(format!("{p}.attn.out_proj.weight"), t(&[h, h])?);
            ts.insert(format!("{p}.mlp.fc11.weight"), t(&[i, h])?);
            ts.insert(format!("{p}.mlp.fc12.weight"), t(&[i, h])?);
            ts.insert(format!("{p}.mlp.fc2.weight"), t(&[h, i])?);
            ts.insert(format!("{p}.norm1.weight"), one(h)?);
            ts.insert(format!("{p}.norm1.bias"), zero(h)?);
            ts.insert(format!("{p}.norm2.weight"), one(h)?);
            ts.insert(format!("{p}.norm2.bias"), zero(h)?);
        }
        // Biases are drawn in a second pass so the weight tensors above are identical
        // whether or not bias flags are set (same seed, same weight draw order). This lets
        // tests compare bias-free vs biased models on the very same weights.
        for l in 0..cfg.n_layer {
            let p = format!("encoder.layers.{l}");
            if cfg.qkv_proj_bias {
                ts.insert(format!("{p}.attn.Wqkv.bias"), t(&[3 * h])?);
                ts.insert(format!("{p}.attn.out_proj.bias"), t(&[h])?);
            }
            if cfg.mlp_fc1_bias {
                ts.insert(format!("{p}.mlp.fc11.bias"), t(&[i])?);
                ts.insert(format!("{p}.mlp.fc12.bias"), t(&[i])?);
            }
            if cfg.mlp_fc2_bias {
                ts.insert(format!("{p}.mlp.fc2.bias"), t(&[h])?);
            }
        }
        let path = dir.join("model.safetensors");
        safetensors::save(&ts, &path)?;
        Ok(path)
    }

    fn load_toy(
        path: &std::path::Path,
        cfg: &NomicBertConfig,
        device: &Device,
    ) -> Result<NomicBertEmbeddingModel> {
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
        let metadata = loading_metadata(device, cfg.n_layer)?;
        NomicBertEmbeddingModel::new(cfg, vb, false, metadata, AttentionImplementation::Eager)
    }

    // Mean-pool over tokens then L2-normalize — the sentence-transformers default that the
    // pipeline applies on top of the model's token states.
    fn mean_pool_norm(hidden: &Tensor) -> Result<Tensor> {
        let pooled = hidden.mean(1)?; // (b, hidden)
        let norm = pooled.sqr()?.sum_keepdim(1)?.sqrt()?;
        pooled.broadcast_div(&norm)
    }

    #[test]
    fn nomic_bert_loader_size_accounting() {
        use crate::pipeline::{DeviceMappedModelLoader, NomicBertLoader};

        // Hand-computed element counts for the toy config (h=16, i=32, vocab=24, 2 layers,
        // type_vocab=2, all bias flags false): the loader's byte estimates must equal the
        // checkpoint's actual tensor sizes.
        let cfg = toy_config();
        let config = serde_json::to_string(&cfg).unwrap();
        let loader = NomicBertLoader;

        // Non-mapped: word 24*16 + token_type 2*16 + emb_ln (weight+bias) 2*16 = 448 elems.
        let non_mapped_elems = 24 * 16 + 2 * 16 + 2 * 16;
        assert_eq!(
            loader
                .non_mapped_size_in_bytes(&config, DType::F32, 1, None)
                .unwrap(),
            non_mapped_elems * 4
        );

        // Per layer: Wqkv 3*16*16 + out_proj 16*16 + fc11 32*16 + fc12 32*16 + fc2 16*32
        // + norm1/norm2 (weight+bias each) 4*16 = 2624 elems.
        let per_layer_elems = 3 * 16 * 16 + 16 * 16 + 32 * 16 + 32 * 16 + 16 * 32 + 4 * 16;
        assert_eq!(
            loader
                .layer_sizes_in_bytes(&config, DType::F32, 1, None)
                .unwrap(),
            vec![per_layer_elems * 4; cfg.n_layer]
        );
        assert_eq!(loader.num_layers(&config).unwrap(), cfg.n_layer);

        // Nomic-BERT has no ISQ-quantized weights (`isq_layer_regexes` is empty), so a pack
        // factor > 1 must NOT shrink the estimates: device-map planning has to charge the
        // full unquantized size or it will over-place layers on a device.
        assert_eq!(
            loader
                .non_mapped_size_in_bytes(&config, DType::F32, 4, None)
                .unwrap(),
            non_mapped_elems * 4
        );
        assert_eq!(
            loader
                .layer_sizes_in_bytes(&config, DType::F32, 4, None)
                .unwrap(),
            vec![per_layer_elems * 4; cfg.n_layer]
        );
    }

    #[test]
    fn nomic_bert_registry_dispatch() {
        use crate::pipeline::EmbeddingLoaderType;
        use std::str::FromStr;
        assert_eq!(
            EmbeddingLoaderType::from_causal_lm_name("NomicBertModel").unwrap(),
            EmbeddingLoaderType::NomicBert
        );
        assert_eq!(
            EmbeddingLoaderType::from_str("nomicbert").unwrap(),
            EmbeddingLoaderType::NomicBert
        );
        assert_eq!(EmbeddingLoaderType::NomicBert.to_string(), "nomicbert");
        let ser = serde_json::to_string(&EmbeddingLoaderType::NomicBert).unwrap();
        assert_eq!(ser, "\"nomicbert\"");
        let de: EmbeddingLoaderType = serde_json::from_str(&ser).unwrap();
        assert_eq!(de, EmbeddingLoaderType::NomicBert);
    }

    #[test]
    fn nomic_bert_config_defaults_and_published_layout() {
        let cfg: NomicBertConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(cfg.vocab_size, 30528);
        assert_eq!(cfg.n_embd, 768);
        assert_eq!(cfg.n_layer, 12);
        assert_eq!(cfg.n_head, 12);
        assert_eq!(cfg.n_inner, 3072);
        assert_eq!(cfg.n_positions, 8192);
        assert_eq!(cfg.rotary_emb_base, 1000.0);
        assert_eq!(cfg.rotary_emb_fraction, 1.0);
        assert!(!cfg.rotary_emb_interleaved);
        assert_eq!(cfg.activation_function, "swiglu");
        assert!(!cfg.qkv_proj_bias && !cfg.mlp_fc1_bias && !cfg.mlp_fc2_bias);
        assert!(!cfg.prenorm);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.rotary_dim(), 64);

        // The published config carries both spellings with conflicting values; the nomic_bert
        // names must win and the BERT-style duplicates must not break deserialization.
        let dual: NomicBertConfig = serde_json::from_str(
            r#"{"hidden_size": 768, "n_embd": 768, "num_hidden_layers": 12, "n_layer": 12,
                "num_attention_heads": 12, "n_head": 12, "intermediate_size": 3072, "n_inner": 3072,
                "max_position_embeddings": 2048, "n_positions": 8192,
                "layer_norm_eps": 1e-12, "layer_norm_epsilon": 1e-12,
                "rotary_emb_base": 1000, "rotary_emb_fraction": 1.0, "prenorm": false,
                "qkv_proj_bias": false, "mlp_fc1_bias": false, "mlp_fc2_bias": false,
                "type_vocab_size": 2, "vocab_size": 30528, "pad_token_id": 0}"#,
        )
        .unwrap();
        assert_eq!(dual.n_positions, 8192);
        assert_eq!(dual.n_embd, 768);
        assert_eq!(dual.n_layer, 12);
        assert_eq!(dual.n_head, 12);
        assert_eq!(dual.n_inner, 3072);
        assert_eq!(dual.layer_norm_epsilon, 1e-12);
        assert_eq!(dual.pad_token_id, Some(0));
        assert_eq!(dual.rotary_dim(), 64);
    }

    #[test]
    fn rotary_matches_hand_computed_neox() -> Result<()> {
        // head_dim 4, base 1000: inv_freq = [1000^0, 1000^(-2/4)] = [1, 1/sqrt(1000)].
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new_partial(1000.0, 4, 8, &device, true, DType::F32)?;
        let (cos, sin) = rope.get_cos_sin()?;
        let cos = cos.narrow(0, 0, 2)?;
        let sin = sin.narrow(0, 0, 2)?;

        // One batch, one head, two positions, head_dim 4.
        let q = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
            (1, 1, 2, 4),
            &device,
        )?;
        let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, true)?;
        let got = q_rot.flatten_all()?.to_vec1::<f32>()?;

        // Position 0: angle 0, cos = 1, sin = 0 -> unchanged.
        let expect0 = [1., 2., 3., 4.];
        // Position 1: NeoX rotate-half pairs (x0, x2) at angle 1 and (x1, x3) at 1/sqrt(1000).
        let (c0, s0) = (1f32.cos(), 1f32.sin());
        // Position 1, pair 1: angle = position * inv_freq[1] = 1/sqrt(1000) radians.
        let angle1 = 1f32 / 1000f32.sqrt();
        let (c1, s1) = (angle1.cos(), angle1.sin());
        let (a, b, c, d) = (5f32, 6f32, 7f32, 8f32);
        let expect1 = [
            a * c0 - c * s0,
            b * c1 - d * s1,
            c * c0 + a * s0,
            d * c1 + b * s1,
        ];
        for (i, (g, e)) in got
            .iter()
            .zip(expect0.iter().chain(expect1.iter()))
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-5,
                "rotary mismatch at {i}: got {g}, expected {e}"
            );
        }
        Ok(())
    }

    #[test]
    fn rotary_partial_fraction_passes_rest_through() -> Result<()> {
        // rotary_dim 2 of head_dim 4: only the leading pair rotates; dims 2..4 pass through.
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new_partial(1000.0, 2, 8, &device, true, DType::F32)?;
        let (cos, sin) = rope.get_cos_sin()?;
        let cos = cos.narrow(0, 0, 2)?;
        let sin = sin.narrow(0, 0, 2)?;
        let q = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
            (1, 1, 2, 4),
            &device,
        )?;
        let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, true)?;
        let got = q_rot.flatten_all()?.to_vec1::<f32>()?;
        // Position 0 unchanged; position 1 rotates (5, 6) at angle 1, leaves (7, 8).
        let (c, s) = (1f32.cos(), 1f32.sin());
        let expect = [1., 2., 3., 4., 5. * c - 6. * s, 6. * c + 5. * s, 7., 8.];
        for (i, (g, e)) in got.iter().zip(expect.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-5,
                "partial rotary mismatch at {i}: got {g}, expected {e}"
            );
        }
        Ok(())
    }

    #[test]
    fn nomic_bert_toy_forward_embeds() -> Result<()> {
        let device = Device::Cpu;
        let cfg = toy_config();
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path())?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(true);

        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
        let hidden = model.forward(&ids, &flash)?;
        assert_eq!(hidden.dims3()?, (1, 5, cfg.n_embd));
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

    // Padding masking: in a batch with varying lengths, pad tokens (pad_token_id) must not
    // leak into the real-token outputs. The real positions of a padded row must match the
    // same sequence run on its own (unpadded), because attention to pad keys is masked out.
    #[test]
    fn nomic_bert_padding_mask_batched() -> Result<()> {
        let device = Device::Cpu;
        let cfg = toy_config(); // pad_token_id = Some(0)
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path())?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(true);

        // Row 0: three real tokens then two pads. Row 1: five real tokens.
        let batch = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
        let hidden = model.forward(&batch, &flash)?;
        assert_eq!(hidden.dims3()?, (2, 5, cfg.n_embd));
        assert!(hidden
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|x| x.is_finite()));

        // Standalone short sequence (no padding) for row 0's real tokens.
        let short = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &device)?;
        let short_hidden = model.forward(&short, &flash)?;

        let batched_row0 = hidden.i(0)?.narrow(0, 0, 3)?; // (3, hidden)
        let standalone = short_hidden.i(0)?; // (3, hidden)
        let diff = (batched_row0 - standalone)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff < 1e-4,
            "pad tokens leaked into real-token outputs (max diff {diff})"
        );

        // Determinism: the same batched input must produce identical outputs on a second run.
        let batch_alt = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
        let h2 = model.forward(&batch_alt, &flash)?;
        let d2 = (hidden - h2)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(d2 < 1e-6, "forward must be deterministic");
        Ok(())
    }

    // Pooling and normalization on a padded batch: the pooled+normalized embedding of a
    // padded row (real tokens only, pads excluded from the mean) must match the embedding
    // of the same sequence run unpadded.
    #[test]
    fn nomic_bert_pooled_padded_matches_unpadded() -> Result<()> {
        padded_matches_unpadded(Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn nomic_bert_pooled_padded_matches_unpadded_cuda() -> Result<()> {
        if !hanzo_ml::utils::cuda_is_available() {
            return Ok(());
        }
        padded_matches_unpadded(Device::new_cuda(0)?)
    }

    fn padded_matches_unpadded(device: Device) -> Result<()> {
        let cfg = toy_config(); // pad_token_id = Some(0)
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path())?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(true);

        // Batch of two rows: row 0 has 3 real tokens + 2 pads; row 1 has 5 real tokens.
        let batch = Tensor::from_vec(vec![1u32, 2, 3, 0, 0, 4, 5, 6, 7, 8], (2, 5), &device)?;
        let hidden = model.forward(&batch, &flash)?;

        // Pool row 0 over its 3 real tokens and normalize (keep the batch dim).
        let row0_real = hidden.i(0)?.narrow(0, 0, 3)?.unsqueeze(0)?;
        let pooled_padded = mean_pool_norm(&row0_real)?;

        // Same 3 tokens run alone (no padding).
        let short = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &device)?;
        let short_hidden = model.forward(&short, &flash)?;
        let pooled_unpadded = mean_pool_norm(&short_hidden)?;

        let diff = (pooled_padded - pooled_unpadded.clone())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(
            diff < 1e-4,
            "pooled padded embedding differs from unpadded (max diff {diff})"
        );

        // The normalized embedding must have unit L2 norm.
        let norm = pooled_unpadded
            .sqr()?
            .sum_all()?
            .sqrt()?
            .to_scalar::<f32>()?;
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "embedding must be unit norm, got {norm}"
        );
        Ok(())
    }

    // Interleaved RoPE (rotary_emb_interleaved = true) must run and produce different
    // outputs than the default NeoX layout on the same weights (different rotation pairing).
    #[test]
    fn nomic_bert_interleaved_rotary() -> Result<()> {
        let device = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;

        let mut cfg_neox = toy_config();
        cfg_neox.rotary_emb_interleaved = false;
        let path_neox = write_checkpoint(&cfg_neox, dir.path())?;
        let model_neox = load_toy(&path_neox, &cfg_neox, &device)?;

        let mut cfg_ilv = toy_config();
        cfg_ilv.rotary_emb_interleaved = true;
        // Same weights (write_checkpoint is seed-deterministic and bias-flag independent).
        let path_ilv = dir.path().join("ilv.safetensors");
        {
            let src = write_checkpoint(&cfg_ilv, dir.path())?;
            std::fs::copy(&src, &path_ilv).map_err(hanzo_ml::Error::wrap)?;
        }
        let model_ilv = load_toy(&path_ilv, &cfg_ilv, &device)?;

        let flash = FlashParams::empty(true);
        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
        let h_neox = model_neox.forward(&ids, &flash)?;
        let h_ilv = model_ilv.forward(&ids, &flash)?;
        assert!(h_ilv
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|x| x.is_finite()));
        let diff = (h_neox - h_ilv)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff > 1e-4,
            "interleaved RoPE must differ from NeoX on the same weights (diff {diff})"
        );
        Ok(())
    }

    // Hand-computed interleaved (GPT-J style) RoPE: adjacent pairs (x0,x1),(x2,x3) rotate at
    // inv_freq [1, 1/sqrt(1000)] for head_dim 4, base 1000.
    #[test]
    fn rotary_matches_hand_computed_interleaved() -> Result<()> {
        let device = Device::Cpu;
        let rope = RotaryEmbedding::new_partial(1000.0, 4, 8, &device, false, DType::F32)?;
        let (cos, sin) = rope.get_cos_sin()?;
        let cos = cos.narrow(0, 0, 2)?;
        let sin = sin.narrow(0, 0, 2)?;
        let q = Tensor::from_vec(
            vec![1f32, 2., 3., 4., 5., 6., 7., 8.],
            (1, 1, 2, 4),
            &device,
        )?;
        let (q_rot, _) = crate::layers::apply_rotary_selected_qk(&q, &q, &cos, &sin, false)?;
        let got = q_rot.flatten_all()?.to_vec1::<f32>()?;

        // Position 0: angle 0 -> unchanged.
        let expect0 = [1., 2., 3., 4.];
        // Position 1: pair (5,6) at angle 1, pair (7,8) at angle 1/sqrt(1000).
        let (c0, s0) = (1f32.cos(), 1f32.sin());
        let angle1 = 1f32 / 1000f32.sqrt();
        let (c1, s1) = (angle1.cos(), angle1.sin());
        let (a, b, c, d) = (5f32, 6f32, 7f32, 8f32);
        let expect1 = [
            a * c0 - b * s0,
            b * c0 + a * s0,
            c * c1 - d * s1,
            d * c1 + c * s1,
        ];
        for (i, (g, e)) in got
            .iter()
            .zip(expect0.iter().chain(expect1.iter()))
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-5,
                "interleaved rotary mismatch at {i}: got {g}, expected {e}"
            );
        }
        Ok(())
    }

    // Bias flags: with qkv_proj_bias/mlp_fc1_bias/mlp_fc2_bias = true the model must load the
    // bias tensors and actually use them (outputs differ from the bias-free model on the same
    // weight values).
    #[test]
    fn nomic_bert_bias_flags() -> Result<()> {
        let device = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;

        let cfg_free = toy_config(); // all bias flags false
        let path_free = write_checkpoint(&cfg_free, dir.path())?;
        let model_free = load_toy(&path_free, &cfg_free, &device)?;

        let mut cfg_bias = toy_config();
        cfg_bias.qkv_proj_bias = true;
        cfg_bias.mlp_fc1_bias = true;
        cfg_bias.mlp_fc2_bias = true;
        let path_bias = dir.path().join("bias.safetensors");
        {
            let src = write_checkpoint(&cfg_bias, dir.path())?;
            std::fs::copy(&src, &path_bias).map_err(hanzo_ml::Error::wrap)?;
        }
        let model_bias = load_toy(&path_bias, &cfg_bias, &device)?;

        let flash = FlashParams::empty(true);
        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4, 5], (1, 5), &device)?;
        let h_free = model_free.forward(&ids, &flash)?;
        let h_bias = model_bias.forward(&ids, &flash)?;
        assert_eq!(h_bias.dims3()?, (1, 5, cfg_bias.n_embd));
        assert!(h_bias
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|x| x.is_finite()));
        let diff = (h_free - h_bias)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff > 1e-4,
            "bias tensors must affect the output (diff {diff})"
        );
        Ok(())
    }

    // Constructor validation: invalid configs must be rejected with an error, not panic.
    #[test]
    fn nomic_bert_constructor_validation() -> Result<()> {
        let device = Device::Cpu;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        // A valid toy checkpoint; validation bails before any weight is read, so the weights
        // themselves are irrelevant for these error cases.
        let path = write_checkpoint(&toy_config(), dir.path())?;

        let try_new = |cfg: &NomicBertConfig, attn: AttentionImplementation| -> Result<()> {
            let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
                vec![path.clone()],
                Vec::new(),
                Some(DType::F32),
                &device,
                vec![None],
                true,
                None,
                |_| true,
                Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
            )?;
            let metadata = loading_metadata(&device, cfg.n_layer)?;
            NomicBertEmbeddingModel::new(cfg, vb, false, metadata, attn)?;
            Ok(())
        };

        let mut cfg = toy_config();
        cfg.prenorm = true;
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "prenorm must be rejected"
        );

        let mut cfg = toy_config();
        cfg.activation_function = "gelu".to_string();
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "non-swiglu must be rejected"
        );

        let cfg = toy_config();
        assert!(
            try_new(&cfg, AttentionImplementation::PagedAttention).is_err(),
            "non-Eager attention must be rejected"
        );

        let mut cfg = toy_config();
        cfg.rotary_emb_fraction = 0.0; // rotary_dim 0
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "zero rotary fraction must be rejected"
        );

        let mut cfg = toy_config();
        cfg.rotary_emb_fraction = 0.3; // head_dim 4 * 0.3 = 1 (odd) -> rejected
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "odd rotary dim must be rejected"
        );

        let mut cfg = toy_config();
        cfg.n_head = 0;
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "n_head = 0 must be rejected"
        );

        let mut cfg = toy_config();
        cfg.n_embd = 0;
        cfg.n_head = 0;
        assert!(
            try_new(&cfg, AttentionImplementation::Eager).is_err(),
            "(n_embd=0, n_head=0) must be rejected"
        );

        // The loader's model_config must also reject a zero n_head instead of panicking.
        use crate::pipeline::{DeviceMappedModelLoader, NomicBertLoader};
        let mut cfg = toy_config();
        cfg.n_head = 0;
        let config = serde_json::to_string(&cfg).unwrap();
        assert!(
            NomicBertLoader.model_config(&config).is_err(),
            "model_config must reject n_head = 0"
        );
        Ok(())
    }

    // Numerical parity against an independent scalar f32 reference for a tiny 1-layer model:
    // embeddings + emb_ln, fused Wqkv + NeoX RoPE + scaled dot-product attention + out_proj,
    // post-norm residual, SwiGLU MLP, post-norm residual.
    #[test]
    fn nomic_bert_matches_scalar_reference() -> Result<()> {
        let device = Device::Cpu;
        let cfg = NomicBertConfig {
            vocab_size: 8,
            n_embd: 4,
            n_layer: 1,
            n_head: 2,
            n_inner: 8,
            n_positions: 8,
            type_vocab_size: 2,
            layer_norm_epsilon: 1e-12,
            rotary_emb_fraction: 1.0,
            rotary_emb_base: 1000.0,
            rotary_emb_interleaved: false,
            activation_function: "swiglu".to_string(),
            qkv_proj_bias: false,
            mlp_fc1_bias: false,
            mlp_fc2_bias: false,
            prenorm: false,
            pad_token_id: Some(0),
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path())?;
        let model = load_toy(&path, &cfg, &device)?;

        let ids = [1usize, 2, 3];
        let seq = ids.len();
        let h = cfg.n_embd;
        let nh = cfg.n_head;
        let hd = h / nh; // 2
        let input = Tensor::from_vec(
            ids.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            (1, seq),
            &device,
        )?;
        let got = model
            .forward(&input, &FlashParams::empty(true))?
            .i(0)?
            .to_vec2::<f32>()?; // (seq, h)

        // Load the checkpoint tensors for the reference.
        let ts = safetensors::load(&path, &device)?;
        let v2 = |k: &str| -> Result<Vec<Vec<f32>>> { ts[k].to_vec2::<f32>() };
        let v1 = |k: &str| -> Result<Vec<f32>> { ts[k].to_vec1::<f32>() };
        let word = v2("embeddings.word_embeddings.weight")?;
        let ttype = v2("embeddings.token_type_embeddings.weight")?;
        let ln_w = v1("emb_ln.weight")?;
        let ln_b = v1("emb_ln.bias")?;
        let p = "encoder.layers.0";
        let wqkv = v2(&format!("{p}.attn.Wqkv.weight"))?;
        let out_proj = v2(&format!("{p}.attn.out_proj.weight"))?;
        let fc11 = v2(&format!("{p}.mlp.fc11.weight"))?;
        let fc12 = v2(&format!("{p}.mlp.fc12.weight"))?;
        let fc2 = v2(&format!("{p}.mlp.fc2.weight"))?;
        let n1w = v1(&format!("{p}.norm1.weight"))?;
        let n1b = v1(&format!("{p}.norm1.bias"))?;
        let n2w = v1(&format!("{p}.norm2.weight"))?;
        let n2b = v1(&format!("{p}.norm2.bias"))?;

        let matmul = |w: &[Vec<f32>], x: &[f32]| -> Vec<f32> {
            w.iter()
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let layernorm = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
            let n = x.len() as f32;
            let mean = x.iter().sum::<f32>() / n;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + cfg.layer_norm_epsilon as f32).sqrt();
            x.iter()
                .zip(w)
                .zip(b)
                .map(|((v, w), b)| (v - mean) * inv * w + b)
                .collect()
        };
        let silu = |x: f32| x / (1.0 + (-x).exp());

        // Embeddings + emb_ln.
        let mut x: Vec<Vec<f32>> = ids
            .iter()
            .map(|&id| {
                let e: Vec<f32> = word[id].iter().zip(&ttype[0]).map(|(a, b)| a + b).collect();
                layernorm(&e, &ln_w, &ln_b)
            })
            .collect();

        // Attention. inv_freq[0] = base^0 = 1 for rotary_dim = head_dim = 2.
        let mut q = vec![vec![vec![0f32; hd]; seq]; nh];
        let mut k = vec![vec![vec![0f32; hd]; seq]; nh];
        let mut v = vec![vec![vec![0f32; hd]; seq]; nh];
        for t in 0..seq {
            let qkv = matmul(&wqkv, &x[t]);
            for head in 0..nh {
                for d in 0..hd {
                    q[head][t][d] = qkv[head * hd + d];
                    k[head][t][d] = qkv[h + head * hd + d];
                    v[head][t][d] = qkv[2 * h + head * hd + d];
                }
                // NeoX rotate-half on the full head_dim (rotary_dim = hd = 2): pair (0,1).
                let angle = t as f32; // position * inv_freq[0]
                let (c, s) = (angle.cos(), angle.sin());
                let (q0, q1) = (q[head][t][0], q[head][t][1]);
                q[head][t][0] = q0 * c - q1 * s;
                q[head][t][1] = q1 * c + q0 * s;
                let (k0, k1) = (k[head][t][0], k[head][t][1]);
                k[head][t][0] = k0 * c - k1 * s;
                k[head][t][1] = k1 * c + k0 * s;
            }
        }
        let scale = (hd as f32).sqrt();
        let mut context = vec![vec![0f32; h]; seq];
        for head in 0..nh {
            for t in 0..seq {
                let mut scores = vec![0f32; seq];
                for s in 0..seq {
                    let dot: f32 = (0..hd).map(|d| q[head][t][d] * k[head][s][d]).sum();
                    scores[s] = dot / scale; // no padding -> zero mask bias
                }
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|v| (v - m).exp()).collect();
                let z: f32 = exps.iter().sum();
                for d in 0..hd {
                    let val: f32 = (0..seq).map(|s| exps[s] / z * v[head][s][d]).sum();
                    context[t][head * hd + d] = val;
                }
            }
        }
        // out_proj + residual + norm1.
        for t in 0..seq {
            let attn_out = matmul(&out_proj, &context[t]);
            let r: Vec<f32> = x[t].iter().zip(&attn_out).map(|(a, b)| a + b).collect();
            x[t] = layernorm(&r, &n1w, &n1b);
        }
        // SwiGLU MLP + residual + norm2.
        for xt in x.iter_mut() {
            let up = matmul(&fc11, xt);
            let gate = matmul(&fc12, xt);
            let hidden: Vec<f32> = up.iter().zip(&gate).map(|(u, g)| u * silu(*g)).collect();
            let mlp_out = matmul(&fc2, &hidden);
            let r: Vec<f32> = xt.iter().zip(&mlp_out).map(|(a, b)| a + b).collect();
            *xt = layernorm(&r, &n2w, &n2b);
        }

        for t in 0..seq {
            for d in 0..h {
                let diff = (got[t][d] - x[t][d]).abs();
                assert!(
                    diff < 1e-4,
                    "reference parity mismatch at token {t} dim {d}: got {}, expected {} (diff {diff})",
                    got[t][d], x[t][d]
                );
            }
        }
        Ok(())
    }

    // Real-weight smoke test on a local nomic-embed-text-v1.5 directory (config.json,
    // model.safetensors, tokenizer.json, 1_Pooling/config.json). Ignored by default so CI
    // needs no files; run with:
    //   NOMIC_BERT_MODEL_DIR=/path/to/nomic-embed-text-v1.5 \
    //     cargo test -p hanzo-engine nomic_bert_real_weights -- --ignored
    #[test]
    #[ignore = "requires real nomic-embed-text-v1.5 weights; set NOMIC_BERT_MODEL_DIR"]
    fn nomic_bert_real_weights() -> Result<()> {
        let dir = std::env::var("NOMIC_BERT_MODEL_DIR")
            .expect("set NOMIC_BERT_MODEL_DIR to a nomic-embed-text-v1.5 directory");
        let dir = std::path::Path::new(&dir);
        let device = Device::Cpu;

        let config =
            std::fs::read_to_string(dir.join("config.json")).map_err(hanzo_ml::Error::wrap)?;
        let cfg: NomicBertConfig = serde_json::from_str(&config).map_err(hanzo_ml::Error::wrap)?;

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
        let metadata = loading_metadata(&device, cfg.n_layer)?;
        let model = NomicBertEmbeddingModel::new(
            &cfg,
            vb,
            false,
            metadata,
            AttentionImplementation::Eager,
        )?;

        let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(hanzo_ml::Error::wrap)?;
        // The task prefix is the caller's job; include it here as a caller would.
        let encoding = tokenizer
            .encode(
                "search_document: The quick brown fox jumps over the lazy dog.",
                true,
            )
            .map_err(hanzo_ml::Error::wrap)?;
        let ids = encoding.get_ids().to_vec();
        let seq_len = ids.len();
        let ids = Tensor::from_vec(ids, (1, seq_len), &device)?;

        let hidden = model.forward(&ids, &FlashParams::empty(true))?;
        assert_eq!(hidden.dims3()?, (1, seq_len, cfg.n_embd));

        // The pipeline's 1_Pooling (mean tokens) then Normalize.
        let pooling_json = std::fs::read_to_string(dir.join("1_Pooling").join("config.json"))
            .map_err(hanzo_ml::Error::wrap)?;
        let pooling: crate::embedding_models::Pooling =
            serde_json::from_str(&pooling_json).map_err(hanzo_ml::Error::wrap)?;
        let pooled = pooling.forward(&hidden)?;
        let embed = crate::embedding_models::Normalize.forward(&pooled)?;

        let flat = embed.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            flat.iter().all(|x| x.is_finite()),
            "embedding must be finite"
        );
        let norm: f32 = flat.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "embedding must be unit norm, got {norm}"
        );
        Ok(())
    }
}
