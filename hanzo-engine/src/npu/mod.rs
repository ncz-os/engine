pub(crate) mod cix;
pub mod executor;
pub mod manifest;
pub mod model;
#[cfg(feature = "openvino-npu")]
pub(crate) mod openvino;
pub mod response;
#[cfg(test)]
pub(crate) mod test_utils;
pub mod utils;

pub use cix::CixZhouyiExecutor;
#[cfg(feature = "openvino-npu")]
pub use openvino::OpenVinoExecutor;
pub use executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};
pub use manifest::{Manifest, ManifestBucket};
pub use model::{
    build_model_from_dir, create_executor, executor_probe, FastTokenizer, NpuEmbeddingModel,
    NpuEncodedBatch, NpuTokenizer, NPU_MANIFEST_FILE,
};
pub use response::NpuEmbeddingResponse;
#[cfg(test)]
pub use test_utils::{MockExecutor, MockShared, MockTokenizer};

#[cfg(test)]
mod hardware_tests {
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn cix_hardware() {
        use crate::npu::cix::CixZhouyiExecutor;
        use crate::npu::manifest::Manifest;
        use crate::npu::model::{FastTokenizer, NpuEmbeddingModel};

        let Ok(model_dir) = std::env::var("HANZO_NPU_CIX_MODEL_DIR") else {
            eprintln!("set HANZO_NPU_CIX_MODEL_DIR to a directory containing npu-manifest.toml, .cix graphs, and tokenizer.json");
            return;
        };
        let manifest_path = std::path::Path::new(&model_dir).join("npu-manifest.toml");
        let manifest = Manifest::parse(&manifest_path).unwrap();
        let mut executor = CixZhouyiExecutor::new();
        executor.set_model_dir(&model_dir);
        let tokenizer = hanzo_tokenizer::Tokenizer::from_file(
            std::path::Path::new(&model_dir).join("tokenizer.json"),
        )
        .unwrap();
        let mut model = NpuEmbeddingModel::new(
            Box::new(executor),
            Arc::new(FastTokenizer(tokenizer)),
            manifest,
        )
        .unwrap();
        model.load_graphs().unwrap();
        model.startup_self_check().unwrap();
        println!("CIX hardware self-check passed");
    }

    /// Embed `HANZO_NPU_BENCH_TEXTS` (JSON lines with a `text` field) in
    /// batches of `HANZO_NPU_BENCH_BATCH` and write the vectors to
    /// `HANZO_NPU_BENCH_OUT`.
    #[test]
    #[ignore]
    fn cix_bench() {
        let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
        let dir = std::env::var("HANZO_NPU_MODEL_DIR")
            .unwrap_or_else(|_| var("HANZO_NPU_CIX_MODEL_DIR"));
        let hidden: usize = var("HANZO_NPU_BENCH_HIDDEN").parse().unwrap();
        let batch: usize = var("HANZO_NPU_BENCH_BATCH").parse().unwrap();
        // Rows carry `token_ids`, so the tokenizer is not on the path measured.
        let rows: Vec<Vec<u32>> = std::fs::read_to_string(var("HANZO_NPU_BENCH_TEXTS"))
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let row: serde_json::Value = serde_json::from_str(l).unwrap();
                serde_json::from_value(row["token_ids"].clone()).unwrap()
            })
            .collect();
        assert!(batch > 0 && hidden > 0 && !rows.is_empty());
        let start = std::time::Instant::now();
        let model = crate::npu::model::build_model_from_dir(std::path::Path::new(&dir)).unwrap();
        let load = start.elapsed().as_secs_f64();
        let encode = |chunk: &[Vec<u32>]| {
            let seq = chunk.iter().map(Vec::len).max().unwrap();
            let mut input_ids = Vec::new();
            let mut attention_mask = Vec::new();
            for row in chunk {
                input_ids.extend_from_slice(row);
                attention_mask.extend(std::iter::repeat_n(1u8, row.len()));
                input_ids.extend(std::iter::repeat_n(1u32, seq - row.len()));
                attention_mask.extend(std::iter::repeat_n(0u8, seq - row.len()));
            }
            crate::npu::model::NpuEncodedBatch {
                input_ids,
                attention_mask,
                batch: chunk.len(),
                seq,
                truncated: false,
            }
        };
        model
            .embed_encoded(&encode(&rows[..batch.min(rows.len())]))
            .unwrap();
        let start = std::time::Instant::now();
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        for chunk in rows.chunks(batch) {
            let flat = model.embed_encoded(&encode(chunk)).unwrap();
            assert_eq!(
                flat.len(),
                chunk.len() * hidden,
                "wrong HANZO_NPU_BENCH_HIDDEN"
            );
            vectors.extend(flat.chunks(hidden).map(<[f32]>::to_vec));
        }
        let secs = start.elapsed().as_secs_f64();
        std::fs::write(
            var("HANZO_NPU_BENCH_OUT"),
            serde_json::to_string(&vectors).unwrap(),
        )
        .unwrap();
        println!(
            "BENCH texts={} load_s={load:.1} emb_s={:.2}",
            vectors.len(),
            vectors.len() as f64 / secs
        );
    }
}
