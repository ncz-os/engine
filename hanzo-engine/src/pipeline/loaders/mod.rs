mod animation_loaders;
pub(crate) mod auto_device_map;
mod diffusion_loaders;
mod embedding_loaders;
mod multimodal_loaders;
mod normal_loaders;
pub use auto_device_map::AutoDeviceMapParams;
use auto_device_map::NonMappedSubModel;

use std::{
    fmt::{self, Debug},
    path::PathBuf,
    str::FromStr,
    sync::Arc,
};

use anyhow::Result;
use as_any::AsAny;
use hanzo_ml::{DType, Device};
use hanzo_quant::{IsqType, QuantizedConfig};
use serde::Deserialize;
use tokio::sync::Mutex;

pub use normal_loaders::{
    AutoNormalLoader, DeepSeekV2Loader, DeepSeekV3Loader, DeepSeekV4Loader, FalconLoader,
    GLM4Loader, GLM4MoeLiteLoader, GLM4MoeLoader, GPT2Loader, Gemma2Loader, GemmaLoader,
    Glm5MoeLoader, GptOssLoader, GraniteMoeHybridLoader, HunYuanDenseV1Loader, HunYuanMoEV1Loader,
    LlamaLoader, MambaLoader, MiniMaxM2Loader, MistralLoader, MixtralLoader, NormalLoaderType,
    NormalLoadingMetadata, NormalModel, NormalModelLoader, OlmoLoader, Phi2Loader, Phi3Loader,
    Phi3_5MoELoader, Qwen2Loader, Qwen3Loader, Qwen3MoELoader, Qwen3NextLoader, SmolLm3Loader,
    Starcoder2Loader, Zen6Loader,
};

pub use multimodal_loaders::{
    AutoMultimodalLoader, Gemma3Loader, Gemma3nLoader, Gemma4Loader, Idefics2Loader,
    Idefics3Loader, LLaVALoader, LLaVANextLoader, MiniCpmOLoader, Mistral3Loader,
    MultimodalLoaderType, MultimodalModel, MultimodalModelLoader, Phi3VLoader, Phi4MMLoader,
    Qwen2VLLoader, Qwen2_5VLLoader, Qwen3OmniLoader, Qwen3VLLoader, Qwen3VLMoELoader,
    Qwen3_5Loader, Qwen3_5MoeLoader, VLlama4Loader, VLlamaLoader, VoxtralLoader,
};

pub use embedding_loaders::{
    AutoEmbeddingLoader, BertLoader, EmbeddingGemma2Loader, EmbeddingGemmaLoader,
    EmbeddingLoaderType, EmbeddingModel, EmbeddingModelLoader, EmbeddingModule,
    EmbeddingModulePaths, EmbeddingModuleType, NomicBertLoader, Qwen3EmbeddingLoader,
    XLMRobertaLoader,
};

pub use animation_loaders::{
    animation_loader, AnimationComponents, AnimationLoaderType, AnimationModelLoader,
    DitComponents, EchoMimicV3Loader, MuseTalkAnimationLoader, MuseTalkComponents,
};

pub use diffusion_loaders::{
    DiffusionLoaderType, DiffusionModel, DiffusionModelLoader, DiffusionModelPaths,
    DiffusionModelPathsInner, FluxLoader, QwenImageLoader,
};

use crate::{
    matformer::MatformerSliceConfig, paged_attention::ModelConfigLike, DeviceMapMetadata,
    DeviceMapSetting, PagedAttentionConfig, TryIntoDType,
};

use super::{paths::AdapterPaths, Pipeline};

/// `ModelPaths` abstracts the mechanism to get all necessary files for running a model. For
/// example `LocalModelPaths` implements `ModelPaths` when all files are in the local file system.
pub trait ModelPaths: AsAny + Debug + Send + Sync {
    /// Model weights files (multiple files supported).
    fn get_weight_filenames(&self) -> &[PathBuf];

    /// Retrieve the [`PretrainedConfig`] file.
    ///
    /// [`PretrainedConfig`]: https://huggingface.co/docs/transformers/v4.40.2/en/main_classes/configuration#transformers.PretrainedConfig
    fn get_config_filename(&self) -> &PathBuf;

    /// A serialised [`tokenizers.Tokenizer`] HuggingFace object.
    ///
    /// [`tokenizers.Tokenizer`]: https://huggingface.co/docs/transformers/v4.40.2/en/main_classes/tokenizer
    fn get_tokenizer_filename(&self) -> &PathBuf;

    /// File where the content is expected to deserialize to [`ChatTemplate`].
    ///
    /// [`ChatTemplate`]: crate::ChatTemplate
    fn get_template_filename(&self) -> &Option<PathBuf>;

    /// Filepath for general model configuration.
    fn get_gen_conf_filename(&self) -> Option<&PathBuf>;

    /// Get the preprocessor config (for the multimodal models). This is used to pre process images.
    fn get_preprocessor_config(&self) -> &Option<PathBuf>;

    /// Get the processor config (for the multimodal models). This is primarily used for the chat template.
    fn get_processor_config(&self) -> &Option<PathBuf>;

    /// Get the explicit chat template.
    fn get_chat_template_explicit(&self) -> &Option<PathBuf>;

    /// Get adapter paths.
    fn get_adapter_paths(&self) -> &AdapterPaths;

    /// Get embedding model `modules.json` compatible with sentence-transformers
    fn get_modules(&self) -> Option<&[EmbeddingModulePaths]>;
}

#[derive(Clone, Debug)]
/// All local paths and metadata necessary to load a model.
pub struct LocalModelPaths<P: Debug> {
    pub tokenizer_filename: P,
    pub config_filename: P,
    pub template_filename: Option<P>,
    pub filenames: Vec<P>,
    pub adapter_paths: AdapterPaths,
    pub gen_conf: Option<P>,
    pub preprocessor_config: Option<P>,
    pub processor_config: Option<P>,
    pub chat_template_json_filename: Option<P>,
}

impl<P: Debug> LocalModelPaths<P> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokenizer_filename: P,
        config_filename: P,
        template_filename: P,
        filenames: Vec<P>,
        adapter_paths: AdapterPaths,
        gen_conf: Option<P>,
        preprocessor_config: Option<P>,
        processor_config: Option<P>,
        chat_template_json_filename: Option<P>,
    ) -> Self {
        Self {
            tokenizer_filename,
            config_filename,
            template_filename: Some(template_filename),
            filenames,
            adapter_paths,
            gen_conf,
            preprocessor_config,
            processor_config,
            chat_template_json_filename,
        }
    }
}

impl ModelPaths for LocalModelPaths<PathBuf> {
    fn get_config_filename(&self) -> &PathBuf {
        &self.config_filename
    }
    fn get_tokenizer_filename(&self) -> &PathBuf {
        &self.tokenizer_filename
    }
    fn get_weight_filenames(&self) -> &[PathBuf] {
        &self.filenames
    }
    fn get_template_filename(&self) -> &Option<PathBuf> {
        &self.template_filename
    }
    fn get_gen_conf_filename(&self) -> Option<&PathBuf> {
        self.gen_conf.as_ref()
    }
    fn get_preprocessor_config(&self) -> &Option<PathBuf> {
        &self.preprocessor_config
    }
    fn get_processor_config(&self) -> &Option<PathBuf> {
        &self.processor_config
    }
    fn get_chat_template_explicit(&self) -> &Option<PathBuf> {
        &self.chat_template_json_filename
    }
    fn get_adapter_paths(&self) -> &AdapterPaths {
        &self.adapter_paths
    }
    fn get_modules(&self) -> Option<&[EmbeddingModulePaths]> {
        None
    }
}

#[derive(Clone, Debug)]
/// All local paths and metadata necessary to load an embedding model.
pub struct EmbeddingModelPaths<P: Debug> {
    pub tokenizer_filename: P,
    pub config_filename: P,
    pub modules: Vec<EmbeddingModulePaths>,
    pub filenames: Vec<P>,
    pub adapter_paths: AdapterPaths,
}

impl<P: Debug> EmbeddingModelPaths<P> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokenizer_filename: P,
        config_filename: P,
        filenames: Vec<P>,
        adapter_paths: AdapterPaths,
        modules: Vec<EmbeddingModulePaths>,
    ) -> Self {
        Self {
            tokenizer_filename,
            config_filename,
            filenames,
            adapter_paths,
            modules,
        }
    }
}

impl ModelPaths for EmbeddingModelPaths<PathBuf> {
    fn get_config_filename(&self) -> &PathBuf {
        &self.config_filename
    }
    fn get_tokenizer_filename(&self) -> &PathBuf {
        &self.tokenizer_filename
    }
    fn get_weight_filenames(&self) -> &[PathBuf] {
        &self.filenames
    }
    fn get_template_filename(&self) -> &Option<PathBuf> {
        &None
    }
    fn get_gen_conf_filename(&self) -> Option<&PathBuf> {
        None
    }
    fn get_preprocessor_config(&self) -> &Option<PathBuf> {
        &None
    }
    fn get_processor_config(&self) -> &Option<PathBuf> {
        &None
    }
    fn get_chat_template_explicit(&self) -> &Option<PathBuf> {
        &None
    }
    fn get_adapter_paths(&self) -> &AdapterPaths {
        &self.adapter_paths
    }
    fn get_modules(&self) -> Option<&[EmbeddingModulePaths]> {
        Some(&self.modules)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
/// The source of the HF token.
pub enum TokenSource {
    Literal(String),
    EnvVar(String),
    Path(String),
    CacheToken,
    None,
}

impl FromStr for TokenSource {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let parts: Vec<&str> = s.splitn(2, ':').collect();
        match parts[0] {
            "literal" => parts
                .get(1)
                .map(|&value| TokenSource::Literal(value.to_string()))
                .ok_or_else(|| "Expected a value for 'literal'".to_string()),
            "env" => Ok(TokenSource::EnvVar(
                parts
                    .get(1)
                    .unwrap_or(&"HUGGING_FACE_HUB_TOKEN")
                    .to_string(),
            )),
            "path" => parts
                .get(1)
                .map(|&value| TokenSource::Path(value.to_string()))
                .ok_or_else(|| "Expected a value for 'path'".to_string()),
            "cache" => Ok(TokenSource::CacheToken),
            "none" => Ok(TokenSource::None),
            _ => Err("Invalid token source format".to_string()),
        }
    }
}

impl fmt::Display for TokenSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenSource::Literal(value) => write!(f, "literal:{value}"),
            TokenSource::EnvVar(value) => write!(f, "env:{value}"),
            TokenSource::Path(value) => write!(f, "path:{value}"),
            TokenSource::CacheToken => write!(f, "cache"),
            TokenSource::None => write!(f, "none"),
        }
    }
}

/// The kind of model to build.
#[derive(Clone, Default, derive_more::From, strum::Display)]
pub enum ModelKind {
    #[default]
    #[strum(to_string = "normal (no adapters)")]
    Normal,

    #[strum(to_string = "gguf quantized from {quant} (no adapters)")]
    GgufQuantized { quant: QuantizationKind },

    #[strum(to_string = "{adapter}")]
    Adapter { adapter: AdapterKind },

    #[strum(to_string = "{adapter}, gguf quantized from {quant}")]
    GgufAdapter {
        adapter: AdapterKind,
        quant: QuantizationKind,
    },

    #[strum(to_string = "anymoe: target: `{target}`")]
    AnyMoe { target: Box<ModelKind> },
}

#[derive(Clone, Copy, strum::Display, strum::EnumIs, strum::EnumMessage)]
#[strum(serialize_all = "kebab-case")]
pub enum QuantizationKind {
    /// GGML
    Ggml,
    /// GGUF
    Gguf,
    /// GPTQ
    Gptq,
}

#[derive(Clone, Copy, strum::Display, strum::EnumIs, strum::EnumMessage)]
#[strum(serialize_all = "kebab-case")]
pub enum AdapterKind {
    /// LoRA
    Lora,
    /// X-LoRA
    XLora,
}

// For the proper name as formatted via doc comment for a variant
pub trait PrettyName: strum::EnumMessage + ToString {
    fn pretty_name(&self) -> String {
        match self.get_documentation() {
            Some(s) => s.to_string(),
            // Instead of panic via expect(),
            // fallback to default kebab-case:
            None => self.to_string(),
        }
    }
}

impl PrettyName for AdapterKind {}
impl PrettyName for QuantizationKind {}

impl ModelKind {
    // Quantized helpers:
    pub fn is_quantized(&self) -> bool {
        self.quantized_kind().iter().any(|q| q.is_some())
    }

    pub fn is_quantized_and(&self, mut f: impl FnMut(QuantizationKind) -> bool) -> bool {
        self.quantized_kind().iter().any(|q| q.is_some_and(&mut f))
    }

    pub fn quantized_kind(&self) -> Vec<Option<QuantizationKind>> {
        use ModelKind::*;

        match self {
            Normal | Adapter { .. } => vec![None],
            GgufQuantized { quant } | GgufAdapter { quant, .. } => vec![Some(*quant)],
            AnyMoe { target } => target.quantized_kind(),
        }
    }

    // Adapter helpers:
    pub fn is_adapted(&self) -> bool {
        self.adapted_kind().iter().any(|a| a.is_some())
    }

    pub fn is_adapted_and(&self, mut f: impl FnMut(AdapterKind) -> bool) -> bool {
        self.adapted_kind().iter().any(|a| a.is_some_and(&mut f))
    }

    pub fn adapted_kind(&self) -> Vec<Option<AdapterKind>> {
        use ModelKind::*;

        match self {
            Normal | GgufQuantized { .. } => vec![None],
            Adapter { adapter } | GgufAdapter { adapter, .. } => vec![Some(*adapter)],
            AnyMoe { target } => target.adapted_kind(),
        }
    }

    /// The file format the weights were read from: `safetensors`, `gguf`, `ggml` or `gptq`.
    pub fn checkpoint_format(&self) -> &'static str {
        use ModelKind::*;

        match self {
            Normal | Adapter { .. } => "safetensors",
            GgufQuantized { quant } | GgufAdapter { quant, .. } => match quant {
                QuantizationKind::Gguf => "gguf",
                QuantizationKind::Ggml => "ggml",
                QuantizationKind::Gptq => "gptq",
            },
            AnyMoe { target } => target.checkpoint_format(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdapterKind, ModelKind, QuantizationKind};

    #[test]
    fn checkpoint_formats() {
        let gguf = ModelKind::GgufQuantized {
            quant: QuantizationKind::Gguf,
        };
        assert_eq!(ModelKind::Normal.checkpoint_format(), "safetensors");
        assert_eq!(gguf.checkpoint_format(), "gguf");
        assert_eq!(
            ModelKind::GgufAdapter {
                adapter: AdapterKind::Lora,
                quant: QuantizationKind::Ggml,
            }
            .checkpoint_format(),
            "ggml"
        );
        assert_eq!(
            ModelKind::AnyMoe {
                target: Box::new(gguf),
            }
            .checkpoint_format(),
            "gguf"
        );
    }
}

#[derive(Deserialize)]
pub struct QuantizationConfigShim {
    #[serde(default)]
    quantization_config: Option<QuantizedConfig>,
    #[serde(default)]
    quantization: Option<QuantizedConfig>,
}

impl QuantizationConfigShim {
    pub fn get_quant_config_pack_factor(config: &str, dtype: DType) -> Result<usize> {
        let QuantizationConfigShim {
            quantization_config,
            quantization,
        } = serde_json::from_str(config)?;

        if let Some(quantization_config) = quantization_config.or(quantization) {
            Ok(quantization_config.pack_factor(dtype))
        } else {
            Ok(1)
        }
    }

    /// Merge NVIDIA ModelOpt's sibling `hf_quant_config.json` into `config.json` in memory when
    /// `config.json` omits `quantization_config`/`quantization`.
    ///
    /// Official NVIDIA ModelOpt NVFP4 checkpoints (e.g. `nvidia/Llama-3.3-70B-Instruct-NVFP4`)
    /// often store their quantization recipe only in `hf_quant_config.json` (`producer.name =
    /// "modelopt"`, `quantization = { quant_algo, quantized_layers, exclude_modules, ... }`).
    pub fn merge_sibling_hf_quant_config(
        config_path: &std::path::Path,
        config: String,
    ) -> Result<String> {
        let Some(parent) = config_path.parent() else {
            return Ok(config);
        };
        let hf_quant_path = parent.join("hf_quant_config.json");
        let hf_quant = hf_quant_path
            .is_file()
            .then(|| std::fs::read_to_string(&hf_quant_path))
            .transpose()?;
        Self::merge_hf_quant_config(config, hf_quant.as_deref())
    }

    /// [`Self::merge_sibling_hf_quant_config`] over text already read: `hf_quant` is the
    /// `hf_quant_config.json` beside `config`, when there is one.
    pub fn merge_hf_quant_config(config: String, hf_quant: Option<&str>) -> Result<String> {
        let Some(raw_hf) = hf_quant else {
            return Ok(config);
        };
        let mut root: serde_json::Value = serde_json::from_str(&config)?;
        let Some(obj) = root.as_object_mut() else {
            return Ok(config);
        };
        if obj.get("quantization_config").is_some_and(|v| !v.is_null())
            || obj.get("quantization").is_some_and(|v| !v.is_null())
        {
            return Ok(config);
        }
        let hf_val: serde_json::Value = serde_json::from_str(raw_hf)?;
        let producer_is_modelopt = hf_val
            .get("producer")
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("modelopt"));
        let Some(mut quant_obj) = hf_val
            .get("quantization")
            .and_then(|q| q.as_object())
            .cloned()
        else {
            return Ok(config);
        };
        if producer_is_modelopt && !quant_obj.contains_key("quant_method") {
            quant_obj.insert(
                "quant_method".to_string(),
                serde_json::Value::String("modelopt".to_string()),
            );
        }
        if !quant_obj.contains_key("quant_method") {
            return Ok(config);
        }
        obj.insert(
            "quantization_config".to_string(),
            serde_json::Value::Object(quant_obj),
        );
        Ok(serde_json::to_string(&root)?)
    }

    /// Refuse in-situ quantization (`--isq`) over a pre-quantized NVFP4 checkpoint (`modelopt` or
    /// `compressed-tensors`) so users receive an explicit error rather than silently dequantizing
    /// or re-quantizing NVFP4 weights.
    pub fn reject_isq_for_nvfp4(config: &str, in_situ_quant: Option<IsqType>) -> Result<()> {
        let Some(isq) = in_situ_quant else {
            return Ok(());
        };
        let QuantizationConfigShim {
            quantization_config,
            quantization,
        } = serde_json::from_str(config)?;
        if let Some(qcfg) = quantization_config.or(quantization) {
            if qcfg.is_nvfp4() {
                anyhow::bail!(
                    "Cannot apply in-situ quantization (--isq {isq:?}) over a pre-quantized NVFP4 checkpoint (quant_method: `{}`). Remove --isq / --quant to load NVFP4 natively.",
                    qcfg.name()
                );
            }
        }
        Ok(())
    }
}

pub trait DeviceMappedModelLoader {
    /// Maximum activation size of non-mapped parts of this model.
    /// Useful for the multimodal models which may prefer to keep the vison components on the GPU.
    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize>;
    /// Maximum activation size of mapped parts of the model
    fn mapped_max_act_size_elems(
        &self,
        config: &str,
        params: &AutoDeviceMapParams,
    ) -> Result<usize>;
    /// weight_pack_factor only applies to quantized weights.
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: usize,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize>;
    /// weight_pack_factor only applies to quantized weights.
    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: usize,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>>;
    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        None
    }
    /// Device bytes of one sequence's recurrent state (a hybrid's linear-attention layers and
    /// any side pool), held for every concurrent sequence outside the paged KV cache. Zero for a
    /// model without recurrent layers.
    fn recurrent_state_bytes_per_seq(&self, _config: &str) -> Result<usize> {
        Ok(0)
    }
    fn num_layers(&self, config: &str) -> Result<usize>;
    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>>;

    #[allow(clippy::too_many_arguments)]
    fn get_device_layers(
        &self,
        config: &str,
        num_layers: usize,
        layer_sizes_in_bytes: Vec<usize>,
        non_mapped_size_in_bytes: usize,
        total_model_size_in_bytes: usize,
        devices: &[Device],
        dtype: DType,
        params: &AutoDeviceMapParams,
        paged_attn_config: Option<&PagedAttentionConfig>,
    ) -> Result<DeviceMapMetadata>
    where
        Self: Sized,
    {
        auto_device_map::get_device_layers(
            self,
            config,
            num_layers,
            layer_sizes_in_bytes,
            non_mapped_size_in_bytes,
            total_model_size_in_bytes,
            devices,
            dtype,
            params,
            paged_attn_config,
        )
    }
}

/// The `Loader` trait abstracts the loading process. The primary entrypoint is the
/// `load_model` method.
///
/// # Example
/// ```no_run
/// use hanzo_engine::{Loader, TokenSource, DeviceMapSetting, AutoDeviceMapParams, ModelDType};
/// use hanzo_ml::Device;
///
/// let loader: Box<dyn Loader> = todo!();
/// let pipeline = loader.load_model_from_hf(
///     None,
///     TokenSource::CacheToken,
///     &ModelDType::Auto,
///     &Device::cuda_if_available(0).unwrap(),
///     false,
///     DeviceMapSetting::Auto(AutoDeviceMapParams::default_text()),
///     None,
///     None,
/// ).unwrap();
/// ```
pub trait Loader: Send + Sync {
    /// If `revision` is None, then it defaults to `main`.
    /// If `dtype` is None, then it defaults to the model default (usually BF16).
    /// If model is not found on HF, will attempt to resolve locally.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>>;

    /// Load a model from the specified paths.
    /// Also initializes `DEBUG`.
    #[allow(
        clippy::type_complexity,
        clippy::too_many_arguments,
        clippy::borrowed_box
    )]
    fn load_model_from_path(
        &self,
        paths: &Box<dyn ModelPaths>,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>>;

    fn get_id(&self) -> String;
    fn get_kind(&self) -> ModelKind;
}

#[cfg(test)]
mod hf_quant_config_tests {
    use super::QuantizationConfigShim;

    #[test]
    fn merges_sibling_modelopt_hf_quant_config_when_config_json_omits_it() {
        let dir = std::env::temp_dir().join(format!("hanzo-hf-quant-merge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        let base_cfg = r#"{"model_type":"llama","hidden_size":4096}"#;
        std::fs::write(&cfg_path, base_cfg).unwrap();
        std::fs::write(
            dir.join("hf_quant_config.json"),
            r#"{
                "producer": {"name": "modelopt", "version": "0.48.0"},
                "quantization": {
                    "quant_algo": "NVFP4",
                    "exclude_modules": ["lm_head"]
                }
            }"#,
        )
        .unwrap();

        let merged =
            QuantizationConfigShim::merge_sibling_hf_quant_config(&cfg_path, base_cfg.to_string())
                .unwrap();
        let err =
            QuantizationConfigShim::reject_isq_for_nvfp4(&merged, Some(hanzo_quant::IsqType::Q4K))
                .expect_err("merged NVFP4 config must reject --isq");
        assert!(err.to_string().contains("modelopt"));
        assert_eq!(
            QuantizationConfigShim::get_quant_config_pack_factor(&merged, hanzo_ml::DType::BF16)
                .unwrap(),
            4
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
