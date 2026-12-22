use serde::Serialize;

/// Numerics fingerprint for an NPU embedding response.
#[derive(Debug, Clone, Serialize)]
pub struct NpuEmbeddingResponse {
    pub model_id: String,
    pub numerics: String,
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
}

impl NpuEmbeddingResponse {
    pub fn new(model_id: impl Into<String>, numerics: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            numerics: numerics.into(),
            embeddings: Vec::new(),
            prompt_tokens: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_new_sets_fields() {
        let resp = NpuEmbeddingResponse::new("m", "fp32");
        assert_eq!(resp.model_id, "m");
        assert_eq!(resp.numerics, "fp32");
        assert!(resp.embeddings.is_empty());
        assert_eq!(resp.prompt_tokens, 0);
    }
}
