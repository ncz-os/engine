//! XLM-RoBERTa / RoBERTa encoder model for sentence-transformers embeddings.
//!
//! Serves `XLMRobertaModel`, `XLMRobertaForMaskedLM`, `RobertaModel`, and `RobertaForMaskedLM`
//! checkpoints — notably `BAAI/bge-m3` (1024-dim, 24 layers, 16 heads, 250,002 Unigram vocab,
//! 8,192-token context with `max_position_embeddings = 8194`, `pad_token_id = 1`, `layer_norm_eps
//! = 1e-5`, CLS pooling + L2 normalization).
//!
//! Reuses [`BertEncoder`] and [`make_attention_mask`] from [`super::bert`] for the post-norm
//! transformer stack, adding RoBERTa's padding-offset position IDs
//! (`cumsum(input_ids != pad_token_id) * mask + pad_token_id`) and optional `roberta.` weight
//! prefix handling.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::Arc;

use hanzo_ml::{DType, Device, Module, Result, Tensor};
use hanzo_nn::Embedding;
use hanzo_quant::{QuantMethod, ShardedVarBuilder};
use serde::{Deserialize, Serialize};

use super::bert::{
    lookup_words, make_attention_mask, word_embedding_table, BertConfig, BertEncoder, F32LayerNorm,
};
use crate::{
    amoe::AnyMoeBaseModelMixin,
    device_map::DeviceMapper,
    layers::{embedding, Activation},
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, EmbeddingModel, IsqModel, NormalLoadingMetadata,
    },
    serde_default_fn,
};

// Defaults match BAAI/bge-m3 (XLM-RoBERTa-Large, 8192-token context).
serde_default_fn!(usize, vocab_size_default, 250002);
serde_default_fn!(usize, hidden_size_default, 1024);
serde_default_fn!(usize, num_hidden_layers_default, 24);
serde_default_fn!(usize, num_attention_heads_default, 16);
serde_default_fn!(usize, intermediate_size_default, 4096);
serde_default_fn!(f64, layer_norm_eps_default, 1e-5);
serde_default_fn!(usize, max_position_embeddings_default, 8194);
serde_default_fn!(usize, type_vocab_size_default, 1);
serde_default_fn!(usize, pad_token_id_default, 1);

fn default_hidden_act() -> Activation {
    Activation::Gelu
}

fn default_position_embedding_type() -> String {
    "absolute".to_string()
}

/// XLM-RoBERTa / RoBERTa model configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct XLMRobertaConfig {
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
    #[serde(default = "pad_token_id_default")]
    pub pad_token_id: usize,
    #[serde(default = "default_position_embedding_type")]
    pub position_embedding_type: String,
}

impl XLMRobertaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Maximum usable input token length.
    ///
    /// RoBERTa/XLM-RoBERTa reserves indices `0..=pad_token_id` in `position_embeddings`,
    /// starting real token positions at `pad_token_id + 1`. For BGE-M3 (`max_position_embeddings
    /// = 8194`, `pad_token_id = 1`), the maximum sequence length is `8192`.
    pub fn max_seq_len(&self) -> usize {
        self.max_position_embeddings
            .saturating_sub(self.pad_token_id + 1)
    }

    fn to_bert_config(&self) -> BertConfig {
        BertConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            intermediate_size: self.intermediate_size,
            hidden_act: self.hidden_act,
            layer_norm_eps: self.layer_norm_eps,
            max_position_embeddings: self.max_position_embeddings,
            type_vocab_size: self.type_vocab_size,
            pad_token_id: Some(self.pad_token_id),
        }
    }
}

/// RoBERTa / XLM-RoBERTa position IDs from `input_ids` and `pad_token_id`.
///
/// Mirrors Hugging Face `RobertaEmbeddings.create_position_ids_from_input_ids`:
/// non-pad tokens receive `pad_token_id + 1, pad_token_id + 2, ...` and pad tokens receive
/// `pad_token_id`. Computed in O(batch * seq_len) without materializing an `seq_len x seq_len`
/// triangular matrix.
pub(crate) fn create_position_ids_from_input_ids(
    input_ids: &Tensor,
    pad_token_id: u32,
) -> Result<Tensor> {
    let (batch_size, seq_len) = input_ids.dims2()?;
    let rows = input_ids.to_vec2::<u32>()?;
    let mut pos = Vec::with_capacity(batch_size * seq_len);
    for row in rows {
        let mut count = 0u32;
        for id in row {
            if id != pad_token_id {
                count += 1;
                pos.push(count + pad_token_id);
            } else {
                pos.push(pad_token_id);
            }
        }
    }
    Tensor::from_vec(pos, (batch_size, seq_len), input_ids.device())
}

/// XLM-RoBERTa embeddings: word + offset position + token_type + F32 LayerNorm.
struct XLMRobertaEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: F32LayerNorm,
    pad_token_id: u32,
}

impl XLMRobertaEmbeddings {
    fn new(cfg: &XLMRobertaConfig, vb: ShardedVarBuilder) -> Result<Self> {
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
        let layer_norm =
            F32LayerNorm::new(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?;

        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm,
            pad_token_id: cfg.pad_token_id as u32,
        })
    }

    fn forward(&self, input_ids: &Tensor, token_type_ids: Option<&Tensor>) -> Result<Tensor> {
        let (batch_size, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();

        let word_embeds = lookup_words(&self.word_embeddings, input_ids)?;
        let orig_dtype = word_embeds.dtype();
        let position_ids = create_position_ids_from_input_ids(input_ids, self.pad_token_id)?;
        let position_embeds = self.position_embeddings.forward(&position_ids)?;

        let token_type_embeds = match token_type_ids {
            Some(tids) => self.token_type_embeddings.forward(tids)?,
            None => {
                let zeros = Tensor::zeros((batch_size, seq_len), DType::U32, device)?;
                self.token_type_embeddings.forward(&zeros)?
            }
        };

        // Sum embeddings and compute LayerNorm in F32 to prevent FP16 overflow.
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

/// XLM-RoBERTa / RoBERTa model for embeddings (e.g. `BAAI/bge-m3`).
pub struct XLMRobertaEmbeddingModel {
    embeddings: XLMRobertaEmbeddings,
    encoder: BertEncoder,
    device: Device,
    cfg: XLMRobertaConfig,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl XLMRobertaEmbeddingModel {
    pub fn new(
        cfg: &XLMRobertaConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !matches!(attention_mechanism, AttentionImplementation::Eager) {
            hanzo_ml::bail!("XLM-RoBERTa embedding model only supports Eager attention");
        }
        if cfg.position_embedding_type != "absolute" {
            hanzo_ml::bail!(
                "Unsupported XLM-RoBERTa position_embedding_type `{}` (only `absolute` is supported)",
                cfg.position_embedding_type
            );
        }

        // Sentence-transformers checkpoints (such as BAAI/bge-m3) omit the `roberta.` prefix;
        // standard Hugging Face `XLMRobertaForMaskedLM` checkpoints include it.
        let root_vb = if vb.contains_tensor("roberta.embeddings.word_embeddings.weight") {
            vb.pp("roberta")
        } else {
            vb
        };

        let embeddings = XLMRobertaEmbeddings::new(cfg, root_vb.pp("embeddings"))?;
        let bert_cfg = cfg.to_bert_config();
        let encoder = BertEncoder::new(&bert_cfg, root_vb.pp("encoder"))?;

        Ok(Self {
            embeddings,
            encoder,
            device: normal_loading_metadata.real_device,
            cfg: cfg.clone(),
            mapper: normal_loading_metadata.mapper,
        })
    }
}

impl EmbeddingModel for XLMRobertaEmbeddingModel {
    fn batch_pad_token(&self) -> Option<u32> {
        u32::try_from(self.cfg.pad_token_id).ok()
    }

    fn forward(&self, input_ids: &Tensor, flash_params: &FlashParams) -> Result<Tensor> {
        let hidden_states = self.embeddings.forward(input_ids, None)?;
        let attention_mask = match make_attention_mask(input_ids, Some(self.cfg.pad_token_id))? {
            Some(mask) => Some(mask.to_dtype(hidden_states.dtype())?),
            None => None,
        };
        self.encoder
            .forward(&hidden_states, attention_mask.as_ref(), flash_params)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for XLMRobertaEmbeddingModel {
    fn get_layers(
        &mut self,
    ) -> (
        Vec<(&mut Arc<dyn QuantMethod>, Option<usize>)>,
        &dyn DeviceMapper,
    ) {
        (Vec::new(), &*self.mapper)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn imatrix_names(&self) -> Result<Vec<Option<String>>> {
        Ok(Vec::new())
    }
}

impl AnyMoeBaseModelMixin for XLMRobertaEmbeddingModel {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        embedding_models::{Normalize, Pooling},
        pipeline::EmbeddingLoaderType,
        DeviceMapSetting,
    };
    use hanzo_ml::safetensors;
    use indicatif::MultiProgress;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::str::FromStr;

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

    fn write_checkpoint(
        cfg: &XLMRobertaConfig,
        dir: &std::path::Path,
        prefix: &str,
    ) -> Result<std::path::PathBuf> {
        let mut rng = StdRng::seed_from_u64(0xb6e3);
        let mut t = |shape: &[usize]| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng.random_range(-0.25f32..0.25)).collect();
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

    fn load_toy_dtype(
        path: &std::path::Path,
        cfg: &XLMRobertaConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<XLMRobertaEmbeddingModel> {
        let vb = crate::utils::varbuilder_utils::from_mmaped_safetensors(
            vec![path.to_path_buf()],
            Vec::new(),
            Some(dtype),
            device,
            vec![None],
            true,
            None,
            |_| true,
            Arc::new(|_| crate::utils::varbuilder_utils::DeviceForLoadTensor::Base),
        )?;
        let metadata = loading_metadata(device, cfg.num_hidden_layers)?;
        XLMRobertaEmbeddingModel::new(cfg, vb, false, metadata, AttentionImplementation::Eager)
    }

    fn load_toy(
        path: &std::path::Path,
        cfg: &XLMRobertaConfig,
        device: &Device,
    ) -> Result<XLMRobertaEmbeddingModel> {
        load_toy_dtype(path, cfg, device, DType::F32)
    }

    fn matryoshka_truncate(mut v: Vec<f32>, dim: usize) -> Vec<f32> {
        v.truncate(dim);
        let norm = v
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x = (f64::from(*x) / norm) as f32;
            }
        }
        v
    }

    #[test]
    fn xlm_roberta_registry_dispatch() {
        for class in [
            "XLMRobertaModel",
            "XLMRobertaForMaskedLM",
            "RobertaModel",
            "RobertaForMaskedLM",
        ] {
            assert_eq!(
                EmbeddingLoaderType::from_causal_lm_name(class).unwrap(),
                EmbeddingLoaderType::XLMRoberta,
                "class={class}"
            );
        }
        for alias in ["xlm-roberta", "xlmroberta", "roberta", "bge-m3"] {
            assert_eq!(
                EmbeddingLoaderType::from_str(alias).unwrap(),
                EmbeddingLoaderType::XLMRoberta,
                "alias={alias}"
            );
        }
        assert_eq!(EmbeddingLoaderType::XLMRoberta.to_string(), "xlm-roberta");
    }

    #[test]
    fn xlm_roberta_config_bge_m3() {
        // Exact BAAI/bge-m3 config.json fields.
        let json = r#"{
            "architectures": ["XLMRobertaModel"],
            "bos_token_id": 0,
            "eos_token_id": 2,
            "hidden_act": "gelu",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "layer_norm_eps": 1e-05,
            "max_position_embeddings": 8194,
            "model_type": "xlm-roberta",
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "pad_token_id": 1,
            "position_embedding_type": "absolute",
            "type_vocab_size": 1,
            "vocab_size": 250002
        }"#;
        let cfg: XLMRobertaConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.vocab_size, 250002);
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.intermediate_size, 4096);
        assert_eq!(cfg.max_position_embeddings, 8194);
        assert_eq!(cfg.pad_token_id, 1);
        assert_eq!(cfg.type_vocab_size, 1);
        assert!((cfg.layer_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.max_seq_len(), 8192);
    }

    #[test]
    fn xlm_roberta_position_ids_padding_offset() -> Result<()> {
        let device = Device::Cpu;
        // BGE-M3 tokens: 0 = <s>, 1 = <pad>, 2 = </s>
        let unpadded = Tensor::from_vec(vec![0u32, 35378, 2], (1, 3), &device)?;
        assert_eq!(
            create_position_ids_from_input_ids(&unpadded, 1)?.to_vec2::<u32>()?,
            vec![vec![2, 3, 4]]
        );

        let right_padded = Tensor::from_vec(vec![0u32, 35378, 2, 1, 1], (1, 5), &device)?;
        assert_eq!(
            create_position_ids_from_input_ids(&right_padded, 1)?.to_vec2::<u32>()?,
            vec![vec![2, 3, 4, 1, 1]]
        );

        let mixed_batch = Tensor::from_vec(vec![0u32, 5, 6, 2, 0, 5, 2, 1], (2, 4), &device)?;
        assert_eq!(
            create_position_ids_from_input_ids(&mixed_batch, 1)?.to_vec2::<u32>()?,
            vec![vec![2, 3, 4, 5], vec![2, 3, 4, 1]]
        );
        Ok(())
    }

    #[test]
    fn xlm_roberta_forward_cls_pool_norm_and_padding_invariance() -> Result<()> {
        let device = Device::Cpu;
        let cfg = XLMRobertaConfig {
            vocab_size: 32,
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            intermediate_size: 32,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 18,
            type_vocab_size: 1,
            pad_token_id: 1,
            position_embedding_type: "absolute".to_string(),
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path(), "")?;
        let model = load_toy(&path, &cfg, &device)?;
        let flash = FlashParams::empty(false);
        assert_eq!(model.batch_pad_token(), Some(1));

        // Exact BAAI/bge-m3 1_Pooling/config.json layout (CLS pooling) + 2_Normalize.
        let pooling: Pooling = serde_json::from_str(
            r#"{
                "word_embedding_dimension": 16,
                "pooling_mode_cls_token": true,
                "pooling_mode_mean_tokens": false,
                "pooling_mode_max_tokens": false,
                "pooling_mode_mean_sqrt_len_tokens": false
            }"#,
        )
        .unwrap();

        // Sequence with BOS=0, content tokens 4,5, EOS=2 (no padding).
        let unpadded = Tensor::from_vec(vec![0u32, 4, 5, 2], (1, 4), &device)?;
        let hidden = model.forward(&unpadded, &flash)?;
        assert_eq!(hidden.dims3()?, (1, 4, cfg.hidden_size));
        let emb_unpadded = Normalize.forward(&pooling.forward(&hidden)?)?;
        assert_eq!(emb_unpadded.dims2()?, (1, cfg.hidden_size));
        let v1 = emb_unpadded.squeeze(0)?.to_vec1::<f32>()?;
        assert!(v1.iter().all(|x| x.is_finite()));
        let l2: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-5, "CLS+Normalize must have unit norm");

        // Right-padding with pad_token_id=1 must produce the identical CLS embedding
        // (proving both position-ID offset and padding attention masking work together,
        // and that BOS=0 is NOT masked as padding).
        let padded = Tensor::from_vec(vec![0u32, 4, 5, 2, 1, 1], (1, 6), &device)?;
        let emb_padded = Normalize.forward(&pooling.forward(&model.forward(&padded, &flash)?)?)?;
        let v_padded = emb_padded.squeeze(0)?.to_vec1::<f32>()?;
        let max_diff = v1
            .iter()
            .zip(&v_padded)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "pad_token_id=1 right-padding must not perturb CLS embedding (max_diff={max_diff})"
        );

        // Distinct input sequence must produce a distinct unit embedding.
        let other = Tensor::from_vec(vec![0u32, 9, 10, 2], (1, 4), &device)?;
        let emb_other = Normalize.forward(&pooling.forward(&model.forward(&other, &flash)?)?)?;
        let v2 = emb_other.squeeze(0)?.to_vec1::<f32>()?;
        let cos: f32 = v1.iter().zip(&v2).map(|(a, b)| a * b).sum();
        assert!(cos < 0.999, "distinct sequences must differ (cos={cos})");
        Ok(())
    }

    #[test]
    fn xlm_roberta_loads_roberta_prefixed_checkpoint() -> Result<()> {
        let device = Device::Cpu;
        let cfg = XLMRobertaConfig {
            vocab_size: 16,
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            intermediate_size: 16,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 12,
            type_vocab_size: 1,
            pad_token_id: 1,
            position_embedding_type: "absolute".to_string(),
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path(), "roberta.")?;
        let model = load_toy(&path, &cfg, &device)?;
        let ids = Tensor::from_vec(vec![0u32, 3, 4, 2], (1, 4), &device)?;
        let hidden = model.forward(&ids, &FlashParams::empty(false))?;
        assert_eq!(hidden.dims3()?, (1, 4, 8));
        Ok(())
    }

    #[test]
    fn xlm_roberta_bge_m3_1024_dim_cls_and_matryoshka() -> Result<()> {
        let device = Device::Cpu;
        // BGE-M3 output dimensions (hidden_size=1024, 16 heads, head_dim=64) with 1 layer for fast CPU test.
        let cfg = XLMRobertaConfig {
            vocab_size: 16,
            hidden_size: 1024,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            intermediate_size: 1024,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 16,
            type_vocab_size: 1,
            pad_token_id: 1,
            position_embedding_type: "absolute".to_string(),
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = write_checkpoint(&cfg, dir.path(), "")?;
        let model = load_toy(&path, &cfg, &device)?;

        let pooling: Pooling = serde_json::from_str(
            r#"{"word_embedding_dimension": 1024, "pooling_mode_cls_token": true}"#,
        )
        .unwrap();
        let ids = Tensor::from_vec(vec![0u32, 4, 7, 2], (1, 4), &device)?;
        let hidden = model.forward(&ids, &FlashParams::empty(false))?;
        let emb = Normalize.forward(&pooling.forward(&hidden)?)?;
        let vec_1024 = emb.squeeze(0)?.to_vec1::<f32>()?;
        assert_eq!(vec_1024.len(), 1024);
        let norm_1024: f32 = vec_1024.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_1024 - 1.0).abs() < 1e-4);

        for dim in [512usize, 256, 128] {
            let trunc = matryoshka_truncate(vec_1024.clone(), dim);
            assert_eq!(trunc.len(), dim);
            let norm: f32 = trunc.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "dim={dim} norm={norm}");
        }
        Ok(())
    }

    #[test]
    fn xlm_roberta_f16_matches_f32_cosine_parity() -> Result<()> {
        let device = Device::Cpu;
        // Use head_dim=32 (valid Metal/CPU/CUDA fused SDPA head dim) and hidden_size=128 with
        // large embedding/LayerNorm scales so naive F16 LayerNorm/Normalize variance sums would
        // exceed 65504 (F16 max), verifying F32 upcasting preserves >= 0.9999 cosine parity.
        let cfg = XLMRobertaConfig {
            vocab_size: 32,
            hidden_size: 128,
            num_hidden_layers: 3,
            num_attention_heads: 4,
            intermediate_size: 256,
            hidden_act: Activation::Gelu,
            layer_norm_eps: 1e-5,
            max_position_embeddings: 24,
            type_vocab_size: 1,
            pad_token_id: 1,
            position_embedding_type: "absolute".to_string(),
        };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let mut rng = StdRng::seed_from_u64(0xf16b);
        let mut t = |shape: &[usize], scale: f32| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng.random_range(-scale..scale)).collect();
            Tensor::from_vec(data, shape, &Device::Cpu)
        };
        let h = cfg.hidden_size;
        let i = cfg.intermediate_size;
        let mut ts = std::collections::HashMap::new();
        // Large word embeddings ([-40, 40]) so sum(x^2) over h=128 exceeds F16 max (65504).
        ts.insert(
            "embeddings.word_embeddings.weight".to_string(),
            t(&[cfg.vocab_size, h], 40.0)?,
        );
        ts.insert(
            "embeddings.position_embeddings.weight".to_string(),
            t(&[cfg.max_position_embeddings, h], 5.0)?,
        );
        ts.insert(
            "embeddings.token_type_embeddings.weight".to_string(),
            t(&[cfg.type_vocab_size, h], 1.0)?,
        );
        // Scale LayerNorm weights to ~20 so post-LN activations are large too.
        ts.insert(
            "embeddings.LayerNorm.weight".to_string(),
            Tensor::full(20.0f32, (h,), &Device::Cpu)?,
        );
        ts.insert(
            "embeddings.LayerNorm.bias".to_string(),
            Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
        );
        for l in 0..cfg.num_hidden_layers {
            let p = format!("encoder.layer.{l}");
            for proj in ["query", "key", "value"] {
                ts.insert(
                    format!("{p}.attention.self.{proj}.weight"),
                    t(&[h, h], 0.08)?,
                );
                ts.insert(
                    format!("{p}.attention.self.{proj}.bias"),
                    Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
                );
            }
            ts.insert(
                format!("{p}.attention.output.dense.weight"),
                t(&[h, h], 0.08)?,
            );
            ts.insert(
                format!("{p}.attention.output.dense.bias"),
                Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
            );
            ts.insert(
                format!("{p}.attention.output.LayerNorm.weight"),
                Tensor::full(15.0f32, (h,), &Device::Cpu)?,
            );
            ts.insert(
                format!("{p}.attention.output.LayerNorm.bias"),
                Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
            );
            ts.insert(format!("{p}.intermediate.dense.weight"), t(&[i, h], 0.06)?);
            ts.insert(
                format!("{p}.intermediate.dense.bias"),
                Tensor::zeros((i,), DType::F32, &Device::Cpu)?,
            );
            ts.insert(format!("{p}.output.dense.weight"), t(&[h, i], 0.06)?);
            ts.insert(
                format!("{p}.output.dense.bias"),
                Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
            );
            ts.insert(
                format!("{p}.output.LayerNorm.weight"),
                Tensor::full(25.0f32, (h,), &Device::Cpu)?,
            );
            ts.insert(
                format!("{p}.output.LayerNorm.bias"),
                Tensor::zeros((h,), DType::F32, &Device::Cpu)?,
            );
        }
        let path = dir.path().join("model.safetensors");
        safetensors::save(&ts, &path)?;

        let model_f32 = load_toy_dtype(&path, &cfg, &device, DType::F32)?;
        let model_f16 = load_toy_dtype(&path, &cfg, &device, DType::F16)?;
        let pooling: Pooling = serde_json::from_str(
            r#"{"word_embedding_dimension": 128, "pooling_mode_cls_token": true}"#,
        )
        .unwrap();
        let flash = FlashParams::empty(false);

        for seq in [
            vec![0u32, 4, 7, 11, 15, 2],
            vec![0u32, 4, 7, 11, 15, 2, 1, 1],
        ] {
            let ids = Tensor::from_vec(seq.clone(), (1, seq.len()), &device)?;
            let v32 = Normalize
                .forward(&pooling.forward(&model_f32.forward(&ids, &flash)?)?)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            let v16 = Normalize
                .forward(&pooling.forward(&model_f16.forward(&ids, &flash)?)?)?
                .to_dtype(DType::F32)?
                .squeeze(0)?
                .to_vec1::<f32>()?;
            assert!(
                v16.iter().all(|x| x.is_finite()),
                "F16 output must be finite"
            );
            let cos: f32 = v32.iter().zip(&v16).map(|(a, b)| a * b).sum();
            assert!(
                cos >= 0.9999,
                "F16 vs F32 cosine parity below 0.9999 (got {cos} for seq len {})",
                seq.len()
            );
        }
        Ok(())
    }

    #[test]
    fn auto_dtype_prefers_f16_for_xlm_roberta_and_bert_on_gpu() {
        use crate::pipeline::{
            resolve_embedding_auto_dtype, AutoEmbeddingLoader, BertLoader, EmbeddingGemma2Loader,
            EmbeddingModelLoader, XLMRobertaLoader,
        };
        use crate::{ModelDType, TryIntoDType};

        let xlm_cfg = r#"{"architectures": ["XLMRobertaModel"]}"#;
        let bert_cfg = r#"{"architectures": ["BertModel"]}"#;
        let gemma2_cfg = r#"{"architectures": ["EmbeddingGemma2Model"]}"#;

        assert!(XLMRobertaLoader.prefer_f16_auto_dtype(xlm_cfg).unwrap());
        assert!(BertLoader.prefer_f16_auto_dtype(bert_cfg).unwrap());
        assert!(AutoEmbeddingLoader.prefer_f16_auto_dtype(xlm_cfg).unwrap());
        assert!(AutoEmbeddingLoader.prefer_f16_auto_dtype(bert_cfg).unwrap());
        // EmbeddingGemma 2 overflows FP16 and must keep BF16 under Auto.
        assert!(!EmbeddingGemma2Loader
            .prefer_f16_auto_dtype(gemma2_cfg)
            .unwrap());
        assert!(!AutoEmbeddingLoader
            .prefer_f16_auto_dtype(gemma2_cfg)
            .unwrap());

        assert!(ModelDType::Auto.is_auto());
        assert!(!ModelDType::BF16.is_auto());
        assert!(!ModelDType::F32.is_auto());

        // Auto on GPU/Metal steers BF16 -> F16 for XLM-RoBERTa & BERT.
        assert_eq!(
            resolve_embedding_auto_dtype(DType::BF16, ModelDType::Auto.is_auto(), true, true),
            DType::F16
        );
        // Explicit --dtype bf16 is always honored.
        assert_eq!(
            resolve_embedding_auto_dtype(DType::BF16, ModelDType::BF16.is_auto(), true, true),
            DType::BF16
        );
        // CPU keeps F32; EmbeddingGemma 2 keeps BF16 on GPU.
        assert_eq!(
            resolve_embedding_auto_dtype(DType::F32, ModelDType::Auto.is_auto(), true, false),
            DType::F32
        );
        assert_eq!(
            resolve_embedding_auto_dtype(DType::BF16, ModelDType::Auto.is_auto(), false, true),
            DType::BF16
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
        let cfg: XLMRobertaConfig = serde_json::from_str(&config).map_err(hanzo_ml::Error::wrap)?;
        assert_eq!(cfg.pad_token_id, 1);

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
        let model = XLMRobertaEmbeddingModel::new(
            &cfg,
            vb,
            false,
            metadata,
            AttentionImplementation::Eager,
        )?;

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
            let hidden = model.forward(&input, &FlashParams::empty(false))?;
            min_single = min_single.min(cosine(&cls_unit(&hidden, 0)?, want));
        }

        let max_len = rows.iter().map(Vec::len).max().unwrap();
        let mut padded = Vec::with_capacity(rows.len() * max_len);
        for ids in &rows {
            padded.extend_from_slice(ids);
            padded.extend(std::iter::repeat_n(1u32, max_len - ids.len()));
        }
        let batch = Tensor::from_vec(padded, (rows.len(), max_len), &device)?;
        let hidden = model.forward(&batch, &FlashParams::empty(false))?;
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
