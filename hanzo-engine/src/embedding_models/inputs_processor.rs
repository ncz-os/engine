use std::{any::Any, sync::Arc};

use anyhow::Result;
use hanzo_ml::{Device, Tensor};
use tokenizers::Tokenizer;

use crate::{
    device_map::DeviceMapper,
    pipeline::{
        text_models_inputs_processor::{make_flash_params, FlashParams, PagedAttentionMeta},
        InputProcessorOutput, InputsProcessor, InputsProcessorType, MessagesAction, Processor,
    },
    sequence::Sequence,
};

pub struct ModelInputs {
    pub input_ids: Tensor,
    pub flash_meta: FlashParams,
    pub lengths: Option<Vec<usize>>,
}

#[derive(Clone)]
pub struct EmbeddingProcessor {
    pub has_causal_attention: bool,
    pub pad_token: Option<u32>,
}

impl EmbeddingProcessor {
    pub fn make_prompt_chunk(
        &self,
        chunk_offset_toks: usize,
        toks: &[&[u32]],
        device: &Device,
        mapper: Option<&dyn DeviceMapper>,
    ) -> Result<ModelInputs> {
        let width = toks
            .iter()
            .map(|seq| seq.len())
            .max()
            .expect("No sequences");
        let lengths = (self.pad_token.is_some() && toks.iter().any(|seq| seq.len() != width))
            .then(|| toks.iter().map(|seq| seq.len()).collect());
        let mut ids = Vec::with_capacity(toks.len() * width);
        for seq in toks {
            ids.extend_from_slice(seq);
            ids.resize(
                ids.len() + (width - seq.len()),
                self.pad_token.unwrap_or_default(),
            );
        }
        let input_ids = Tensor::from_vec(ids, (toks.len(), width), device)?;
        let flash_meta = if crate::using_flash_attn() {
            let mut q = vec![u32::try_from(width)?; toks.len() + 1];
            let mut k = vec![u32::try_from(width + chunk_offset_toks)?; toks.len() + 1];
            q[0] = 0;
            k[0] = 0;
            make_flash_params(device, mapper, &q, &k, None, self.has_causal_attention)?
        } else {
            FlashParams::empty(self.has_causal_attention)
        };
        Ok(ModelInputs {
            input_ids,
            flash_meta,
            lengths,
        })
    }
}

impl InputsProcessor for EmbeddingProcessor {
    fn process_inputs(
        &self,
        _: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        _is_xlora: bool,
        device: &Device,
        _no_kv_cache: bool,
        _last_n_context_len: Option<(usize, usize)>,
        _return_raw_logits: bool,
        _sliding_window: Option<usize>,
        _: Option<Arc<dyn Any>>,
        _paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> Result<InputProcessorOutput> {
        assert!(is_prompt);

        let toks: Vec<_> = input_seqs.iter().map(|seq| seq.get_toks()).collect();
        let inputs = self.make_prompt_chunk(input_seqs[0].token_offset(), &toks, device, mapper)?;
        Ok(InputProcessorOutput {
            inputs: Box::new(inputs),
            seq_indices: (0..input_seqs.len()).collect(),
        })
    }

    fn get_type(&self) -> InputsProcessorType {
        InputsProcessorType::Embedding
    }
}

impl Processor for EmbeddingProcessor {
    fn inputs_processor(&self) -> Arc<dyn InputsProcessor> {
        Arc::new(self.clone())
    }
    fn embedding_pad_token(&self) -> Option<u32> {
        self.pad_token
    }
    fn get_special_tokens(&self) -> &[&'static str] {
        &[]
    }
    fn template_action(&self) -> MessagesAction {
        MessagesAction::Keep
    }
}
