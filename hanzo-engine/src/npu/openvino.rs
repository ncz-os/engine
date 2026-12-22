//! OpenVINO executor: runs a fixed-shape IR graph on an Intel NPU, GPU or CPU.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{anyhow, Context, Result};
use openvino::{CompiledModel, Core, DeviceType, ElementType, InferRequest, Shape, Tensor};

use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};

/// Environment variable naming the OpenVINO device; `NPU` when unset.
pub const OPENVINO_DEVICE_ENV: &str = "HANZO_NPU_OV_DEVICE";
const DEFAULT_DEVICE: &str = "NPU";

struct Loaded {
    request: InferRequest,
    // Declared after `request` so the request is released first.
    _compiled: CompiledModel,
    _core: Core,
}

/// Executor for one fixed-shape OpenVINO graph.
pub struct OpenVinoExecutor {
    device: String,
    model_dir: PathBuf,
    shapes: Vec<BucketSpec>,
    loaded: Mutex<Option<Loaded>>,
}

// SAFETY: the OpenVINO handles are only reached through the `loaded` mutex.
unsafe impl Send for OpenVinoExecutor {}
// SAFETY: as above; no handle is used without holding the lock.
unsafe impl Sync for OpenVinoExecutor {}

impl OpenVinoExecutor {
    pub fn new() -> Self {
        let device = std::env::var(OPENVINO_DEVICE_ENV)
            .ok()
            .filter(|d| !d.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_DEVICE.to_string());
        Self {
            device,
            model_dir: PathBuf::new(),
            shapes: Vec::new(),
            loaded: Mutex::new(None),
        }
    }

    fn check_device(&self) -> Result<()> {
        let core = Core::new().map_err(|e| anyhow!("OpenVINO runtime not loadable: {e}"))?;
        let devices: Vec<String> = core
            .available_devices()
            .context("listing OpenVINO devices")?
            .iter()
            .map(|d| d.as_ref().to_string())
            .collect();
        // Devices with several instances are listed as `GPU.0`, `GPU.1`.
        let wanted = self.device.as_str();
        if devices
            .iter()
            .any(|d| d == wanted || d.split('.').next() == Some(wanted))
        {
            return Ok(());
        }
        Err(anyhow!(
            "OpenVINO device `{wanted}` not present; available: {}",
            devices.join(", ")
        ))
    }

    fn compile(&self, bucket: &BucketSpec) -> Result<Loaded> {
        let xml = self.model_dir.join(&bucket.file_name);
        let bin = xml.with_extension("bin");
        let as_str = |p: &Path| -> Result<String> {
            p.to_str()
                .map(str::to_string)
                .ok_or_else(|| anyhow!("graph path is not UTF-8: {}", p.display()))
        };
        let mut core = Core::new().map_err(|e| anyhow!("OpenVINO runtime not loadable: {e}"))?;
        let model = core
            .read_model_from_file(&as_str(&xml)?, &as_str(&bin)?)
            .with_context(|| format!("reading graph {}", xml.display()))?;
        if model.is_dynamic() {
            anyhow::bail!(
                "graph {} has dynamic shapes; export it fixed",
                xml.display()
            );
        }
        let compiled = core
            .compile_model(&model, DeviceType::from(self.device.as_str()))
            .with_context(|| format!("compiling {} for {}", xml.display(), self.device))?;
        let request = compiled
            .create_infer_request()
            .context("creating the inference request")?;
        Ok(Loaded {
            request,
            _compiled: compiled,
            _core: core,
        })
    }
}

impl Default for OpenVinoExecutor {
    fn default() -> Self {
        Self::new()
    }
}

fn input_tensor(shape: &Shape, values: impl Iterator<Item = i64>) -> Result<Tensor> {
    let mut tensor = Tensor::new(ElementType::I64, shape).context("allocating an input")?;
    let data = tensor.get_data_mut::<i64>().context("mapping an input")?;
    for (slot, value) in data.iter_mut().zip(values) {
        *slot = value;
    }
    Ok(tensor)
}

impl GraphExecutor for OpenVinoExecutor {
    fn name(&self) -> &'static str {
        "openvino"
    }

    fn tier(&self) -> &'static str {
        "native"
    }

    fn probe(&self) -> ProbeStatus {
        match self.check_device() {
            Ok(()) => ProbeStatus::Available,
            Err(e) => ProbeStatus::Unavailable(format!("{e:#}")),
        }
    }

    fn is_reentrant(&self) -> bool {
        false
    }

    fn set_model_dir(&mut self, dir: &Path) {
        self.model_dir = dir.to_path_buf();
    }

    fn load(&mut self, bundle: &GraphBundle) -> Result<()> {
        // Several compiled shapes in one process fail on the NPU and iGPU.
        let [bucket] = bundle.graphs.as_slice() else {
            anyhow::bail!(
                "the openvino executor takes exactly one graph per model directory, got {}",
                bundle.graphs.len()
            );
        };
        let loaded = self.compile(bucket)?;
        *self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))? = Some(loaded);
        self.shapes = vec![bucket.clone()];
        Ok(())
    }

    fn shapes(&self) -> &[BucketSpec] {
        &self.shapes
    }

    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> Result<Vec<f32>> {
        let cells = bucket
            .batch
            .checked_mul(bucket.seq)
            .ok_or_else(|| anyhow!("bucket shape overflow"))?;
        if input_ids.len() != cells || attention_mask.len() != cells {
            anyhow::bail!(
                "input length {} and mask length {} must both equal {cells}",
                input_ids.len(),
                attention_mask.len()
            );
        }
        // Either per-token states or one pooled vector per row; the model checks which.
        let states = cells
            .checked_mul(bucket.hidden_dim)
            .ok_or_else(|| anyhow!("output size overflow"))?;
        let pooled = states / bucket.seq;
        let shape = Shape::new(&[i64::try_from(bucket.batch)?, i64::try_from(bucket.seq)?])?;
        let ids = input_tensor(&shape, input_ids.iter().map(|&v| i64::from(v)))?;
        let mask = input_tensor(&shape, attention_mask.iter().map(|&v| i64::from(v)))?;
        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))?;
        let loaded = guard
            .as_mut()
            .ok_or_else(|| anyhow!("no OpenVINO graph is loaded"))?;
        loaded.request.set_tensor("input_ids", &ids)?;
        loaded.request.set_tensor("attention_mask", &mask)?;
        loaded.request.infer().context("OpenVINO inference")?;
        let output = loaded.request.get_output_tensor_by_index(0)?;
        if output.get_element_type()? != ElementType::F32 {
            anyhow::bail!("graph output must be f32");
        }
        let got = output.get_size()?;
        if got != states && got != pooled {
            anyhow::bail!("graph returned {got} values, expected {states} or {pooled}");
        }
        Ok(output.get_data::<f32>()?.to_vec())
    }

    fn close(&mut self) -> Result<()> {
        *self
            .loaded
            .lock()
            .map_err(|_| anyhow!("OpenVINO state lock poisoned"))? = None;
        self.shapes.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bucket(file_name: &str) -> BucketSpec {
        BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "f32".to_string(),
            hidden_dim: 4,
            file_name: file_name.to_string(),
        }
    }

    #[test]
    fn rejects_more_than_one_graph() {
        let mut executor = OpenVinoExecutor::new();
        let bundle = GraphBundle {
            executor: "openvino".to_string(),
            numerics: "openvino-f32".to_string(),
            graphs: vec![bucket("a.xml"), bucket("b.xml")],
        };
        let err = executor.load(&bundle).unwrap_err().to_string();
        assert!(err.contains("exactly one graph"), "{err}");
    }

    #[test]
    fn rejects_wrong_input_length_before_loading() {
        let executor = OpenVinoExecutor::new();
        let err = executor.run(&[1], &[1], &bucket("a.xml")).unwrap_err();
        assert!(err.to_string().contains("must both equal 8"));
    }
}
