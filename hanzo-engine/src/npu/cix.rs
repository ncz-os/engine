//! CIX Sky1 (ArmChina Zhouyi) executor over the vendor `libnoe` standard API
//! (`cix_noe_standard_api.h`), loaded at runtime.
#![cfg_attr(not(feature = "cix-npu"), allow(dead_code))]

use std::path::PathBuf;
#[cfg(feature = "cix-npu")]
use std::path::{Component, Path};
#[cfg(all(feature = "cix-npu", test))]
use std::sync::Mutex;

use anyhow::Result;
#[cfg(feature = "cix-npu")]
use libloading::{Library, Symbol};

use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};

#[cfg(feature = "cix-npu")]
pub const CIX_LIB_ENV: &str = "HANZO_NPU_CIX_LIB";
#[cfg(feature = "cix-npu")]
const CIX_JOB_TIMEOUT_MS: i32 = 5_000;
/// Default soname, resolved by the system dynamic linker search path when
/// `HANZO_NPU_CIX_LIB` is unset.
#[cfg(feature = "cix-npu")]
const CIX_DEFAULT_LIB: &str = "libnoe.so";

// Values from the vendor header.
const NOE_STATUS_SUCCESS: u32 = 0;
const NOE_DEVICE_AIPU: u32 = 0;
const NOE_TENSOR_INPUT: u32 = 0;
const NOE_TENSOR_OUTPUT: u32 = 1;
const NOE_U8: u32 = 0x2;
const NOE_S8: u32 = 0x3;
const NOE_U16: u32 = 0x4;
const NOE_S16: u32 = 0x5;
const NOE_U32: u32 = 0x6;
const NOE_S32: u32 = 0x7;
const NOE_F32: u32 = 0xb;

/// `tensor_desc_t` from the vendor header.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct TensorDesc {
    id: u32,
    /// Size in bytes.
    size: u32,
    scale: f32,
    zero_point: i32,
    data_type: u32,
    quant_format: u32,
    fixed_point_pos: i32,
}

fn element_size(data_type: u32) -> Result<usize> {
    Ok(match data_type {
        NOE_U8 | NOE_S8 => 1,
        NOE_U16 | NOE_S16 => 2,
        NOE_U32 | NOE_S32 | NOE_F32 => 4,
        other => anyhow::bail!("unsupported NPU tensor data type {other:#x}"),
    })
}

/// Convert a raw output tensor to `f32`. The AIPU convention, as in the vendor
/// runtime wrapper, is `(raw + zero_point) / scale` for integer tensors.
fn dequantize(raw: &[u8], desc: &TensorDesc) -> Result<Vec<f32>> {
    let width = element_size(desc.data_type)?;
    if raw.len() % width != 0 {
        anyhow::bail!(
            "NPU output of {} bytes is not a multiple of {width}",
            raw.len()
        );
    }
    if desc.data_type != NOE_F32 && !(desc.scale.is_finite() && desc.scale != 0.0) {
        anyhow::bail!("NPU output has an unusable scale {}", desc.scale);
    }
    let zp = desc.zero_point as f32;
    let q = |v: f32| (v + zp) / desc.scale;
    raw.chunks_exact(width)
        .map(|c| {
            Ok(match desc.data_type {
                NOE_U8 => q(f32::from(c[0])),
                NOE_S8 => q(f32::from(i8::from_le_bytes([c[0]]))),
                NOE_U16 => q(f32::from(u16::from_le_bytes([c[0], c[1]]))),
                NOE_S16 => q(f32::from(i16::from_le_bytes([c[0], c[1]]))),
                NOE_U32 => q(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
                NOE_S32 => q(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
                NOE_F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                other => anyhow::bail!("unsupported NPU output data type {other:#x}"),
            })
        })
        .collect()
}

/// Validate the shapes of one executor call and return the token count.
#[cfg_attr(not(feature = "cix-npu"), allow(dead_code))]
pub(crate) fn checked_run_dims(
    input_ids_len: usize,
    attention_mask_len: usize,
    bucket: &BucketSpec,
) -> Result<usize> {
    let tokens = bucket.batch.checked_mul(bucket.seq).ok_or_else(|| {
        anyhow::anyhow!(
            "bucket shape overflow: batch={} seq={}",
            bucket.batch,
            bucket.seq
        )
    })?;
    if tokens == 0 {
        anyhow::bail!(
            "bucket shape is empty: batch={} seq={}",
            bucket.batch,
            bucket.seq
        );
    }
    if input_ids_len < tokens {
        anyhow::bail!(
            "input_ids shorter than bucket batch * seq: got {input_ids_len}, need {tokens}"
        );
    }
    if attention_mask_len < tokens {
        anyhow::bail!(
            "attention_mask shorter than bucket batch * seq: got {attention_mask_len}, need {tokens}"
        );
    }
    Ok(tokens)
}

#[cfg(all(feature = "cix-npu", test))]
pub(crate) fn env_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(all(feature = "cix-npu", test))]
pub(crate) struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

#[cfg(all(feature = "cix-npu", test))]
impl EnvVarGuard {
    /// Set `key` while holding the process-wide env test lock for the guard's lifetime.
    pub(crate) fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var_os(key);
        std::env::set_var(key, value);
        Self { key, prev }
    }
}

#[cfg(all(feature = "cix-npu", test))]
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.prev.take() {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// `job_config_t` from the vendor header; a null member selects the defaults.
#[cfg(feature = "cix-npu")]
#[repr(C)]
struct JobConfig {
    npu: *const u8,
}

/// A loaded graph and its tensor descriptors.
#[cfg(feature = "cix-npu")]
struct CixGraph {
    id: u64,
    /// Reused for every run; creating a job per call costs throughput.
    job: u64,
    /// The shape this graph was checked against at load.
    bucket: BucketSpec,
    inputs: [TensorDesc; 2],
    output: TensorDesc,
}

/// The opaque context pointer is kept as an address so the executor stays
/// `Send + Sync`; runs are serialized by the executor's `run_lock`.
#[cfg(feature = "cix-npu")]
type Ctx = usize;

/// CIX Sky1 Zhouyi NPU executor loaded at runtime via dlopen.
pub struct CixZhouyiExecutor {
    #[cfg(feature = "cix-npu")]
    lib: Option<Library>,
    loaded: Vec<BucketSpec>,
    #[cfg(feature = "cix-npu")]
    model_dir: PathBuf,
    #[cfg(feature = "cix-npu")]
    ctx: Option<Ctx>,
    /// Graphs loaded once at `load`, keyed by `bucket.file_name`.
    #[cfg(feature = "cix-npu")]
    graphs: std::collections::HashMap<String, CixGraph>,
    /// Each graph has one job, so runs must not overlap.
    #[cfg(feature = "cix-npu")]
    run_lock: std::sync::Mutex<()>,
}

impl CixZhouyiExecutor {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "cix-npu")]
            lib: None,
            loaded: Vec::new(),
            #[cfg(feature = "cix-npu")]
            model_dir: PathBuf::new(),
            #[cfg(feature = "cix-npu")]
            ctx: None,
            #[cfg(feature = "cix-npu")]
            graphs: std::collections::HashMap::new(),
            #[cfg(feature = "cix-npu")]
            run_lock: Default::default(),
        }
    }

    #[cfg(feature = "cix-npu")]
    pub fn set_model_dir(&mut self, dir: impl Into<PathBuf>) {
        self.model_dir = dir.into();
    }

    #[cfg(not(feature = "cix-npu"))]
    pub fn set_model_dir(&mut self, _dir: impl Into<PathBuf>) {}

    #[cfg(feature = "cix-npu")]
    fn open_library(&mut self) -> Result<()> {
        if self.lib.is_some() {
            return Ok(());
        }
        let path = std::env::var(CIX_LIB_ENV).unwrap_or_else(|_| CIX_DEFAULT_LIB.to_string());
        // SAFETY: libloading resolves symbols only when requested.
        self.lib = Some(unsafe { Library::new(path)? });
        Ok(())
    }

    /// Resolve the graph file for `bucket` and reject any path that escapes `model_dir`.
    #[cfg(feature = "cix-npu")]
    fn resolve_graph_path(&self, bucket: &BucketSpec) -> Result<PathBuf> {
        let name = Path::new(&bucket.file_name);
        if name.is_absolute() {
            anyhow::bail!(
                "CIX graph file_name must be relative to the model directory: {}",
                bucket.file_name
            );
        }
        if !name
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            anyhow::bail!(
                "CIX graph file_name escapes the model directory: {}",
                bucket.file_name
            );
        }
        let path = self.model_dir.join(name);
        let dir = if self.model_dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            self.model_dir.as_path()
        };
        let canonical_dir = std::fs::canonicalize(dir).map_err(|e| {
            anyhow::anyhow!("failed to resolve CIX model dir `{}`: {e}", dir.display())
        })?;
        let canonical_path = std::fs::canonicalize(&path).map_err(|e| {
            anyhow::anyhow!("failed to resolve CIX graph `{}`: {e}", path.display())
        })?;
        if !canonical_path.starts_with(&canonical_dir) {
            anyhow::bail!(
                "CIX graph path escapes the model directory: {}",
                path.display()
            );
        }
        Ok(path)
    }

    #[cfg(feature = "cix-npu")]
    fn probe_status(&self) -> ProbeStatus {
        let path = std::env::var(CIX_LIB_ENV).unwrap_or_else(|_| CIX_DEFAULT_LIB.to_string());
        // An explicit path must exist on disk; a bare soname (e.g. `libnoe.so`) is
        // resolved by the system dynamic linker search path, so ask dlopen directly.
        if path.contains(std::path::MAIN_SEPARATOR) && !Path::new(&path).exists() {
            return ProbeStatus::Unavailable(format!(
                "CIX NPU library not found at `{path}`; set {CIX_LIB_ENV} or install the vendor runtime"
            ));
        }
        // SAFETY: dlopen is side-effect free for a missing shared object.
        match unsafe { Library::new(&path) } {
            Ok(_) => ProbeStatus::Available,
            Err(e) => ProbeStatus::Unavailable(format!(
                "CIX NPU library unavailable (`{path}`): {e}; set {CIX_LIB_ENV} or install the vendor runtime"
            )),
        }
    }

    #[cfg(not(feature = "cix-npu"))]
    fn probe_status(&self) -> ProbeStatus {
        ProbeStatus::Unavailable("cix-npu feature disabled".to_string())
    }
}

/// Look up one `libnoe` entry point.
#[cfg(feature = "cix-npu")]
macro_rules! noe {
    ($lib:expr, $name:literal, fn($($arg:ty),*)) => {
        // SAFETY: the signature matches `cix_noe_standard_api.h`.
        unsafe { $lib.get::<unsafe extern "C" fn($($arg),*) -> u32>($name)? }
    };
}

#[cfg(feature = "cix-npu")]
fn check(status: u32, what: &str) -> Result<()> {
    if status != NOE_STATUS_SUCCESS {
        anyhow::bail!("{what} failed with NPU status {status:#x}");
    }
    Ok(())
}

/// Release calls cannot be retried; report them and carry on.
#[cfg(feature = "cix-npu")]
fn warn_on_failure(status: u32, what: &str) {
    if status != NOE_STATUS_SUCCESS {
        tracing::warn!("{what} failed with NPU status {status:#x}");
    }
}

/// Release one job or graph id through the named entry point.
#[cfg(feature = "cix-npu")]
fn release_id(lib: &Library, ctx: Ctx, id: u64, symbol: &[u8]) {
    let name = String::from_utf8_lossy(symbol);
    // SAFETY: both release calls take a context and an id, as in the vendor header.
    match unsafe { lib.get::<unsafe extern "C" fn(Ctx, u64) -> u32>(symbol) } {
        Ok(release) => warn_on_failure(unsafe { release(ctx, id) }, &name),
        Err(e) => tracing::warn!("{name} unavailable: {e}"),
    }
}

#[cfg(feature = "cix-npu")]
impl CixZhouyiExecutor {
    fn library(&self) -> Result<&Library> {
        self.lib
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("CIX library not loaded"))
    }

    fn init_context(&self) -> Result<Ctx> {
        let init = noe!(self.library()?, b"noe_init_context", fn(*mut Ctx, u32));
        let mut ctx: Ctx = 0;
        check(
            unsafe { init(&mut ctx, NOE_DEVICE_AIPU) },
            "noe_init_context",
        )?;
        if ctx == 0 {
            anyhow::bail!("noe_init_context returned no context");
        }
        Ok(ctx)
    }

    /// Unload every graph, then the context.
    fn release_handles(&mut self) {
        self.loaded.clear();
        let graphs = std::mem::take(&mut self.graphs);
        let ctx = self.ctx.take();
        let (Some(ctx), Some(lib)) = (ctx, self.lib.as_ref()) else {
            return;
        };
        for graph in graphs.values() {
            release_id(lib, ctx, graph.job, b"noe_clean_job");
        }
        for graph in graphs.values() {
            release_id(lib, ctx, graph.id, b"noe_unload_graph");
        }
        // SAFETY: the signature matches the vendor header; the context is released once.
        match unsafe { lib.get::<unsafe extern "C" fn(Ctx) -> u32>(b"noe_deinit_context") } {
            Ok(deinit) => warn_on_failure(unsafe { deinit(ctx) }, "noe_deinit_context"),
            Err(e) => tracing::warn!("noe_deinit_context unavailable: {e}"),
        }
    }

    fn descriptor(&self, ctx: Ctx, graph: u64, kind: u32, index: u32) -> Result<TensorDesc> {
        let get = noe!(
            self.library()?,
            b"noe_get_tensor_descriptor",
            fn(Ctx, u64, u32, u32, *mut TensorDesc)
        );
        let mut desc = TensorDesc::default();
        check(
            unsafe { get(ctx, graph, kind, index, &mut desc) },
            "noe_get_tensor_descriptor",
        )?;
        Ok(desc)
    }

    /// Load one graph and check that its tensors fit the bucket.
    fn load_graph(&self, ctx: Ctx, bucket: &BucketSpec) -> Result<CixGraph> {
        let lib = self.library()?;
        let path = self.resolve_graph_path(bucket)?;
        let cpath = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
        let load = noe!(
            lib,
            b"noe_load_graph",
            fn(Ctx, *const std::ffi::c_char, *mut u64, *const u8)
        );
        let mut id = 0u64;
        check(
            unsafe { load(ctx, cpath.as_ptr(), &mut id, std::ptr::null()) },
            "noe_load_graph",
        )
        .map_err(|e| anyhow::anyhow!("{e}: `{}`", path.display()))?;

        self.prepare_graph(ctx, id, bucket, &path).inspect_err(|_| {
            release_id(lib, ctx, id, b"noe_unload_graph");
        })
    }

    /// Read the descriptors of a freshly loaded graph and create its job.
    fn prepare_graph(
        &self,
        ctx: Ctx,
        id: u64,
        bucket: &BucketSpec,
        path: &std::path::Path,
    ) -> Result<CixGraph> {
        let lib = self.library()?;
        let count = noe!(lib, b"noe_get_tensor_count", fn(Ctx, u64, u32, *mut u32));
        for (kind, want) in [(NOE_TENSOR_INPUT, 2u32), (NOE_TENSOR_OUTPUT, 1u32)] {
            let mut got = 0u32;
            check(
                unsafe { count(ctx, id, kind, &mut got) },
                "noe_get_tensor_count",
            )?;
            if got != want {
                anyhow::bail!(
                    "graph `{}` has {got} tensors of kind {kind}, need {want}",
                    path.display()
                );
            }
        }
        let inputs = [
            self.descriptor(ctx, id, NOE_TENSOR_INPUT, 0)?,
            self.descriptor(ctx, id, NOE_TENSOR_INPUT, 1)?,
        ];
        let tokens = checked_run_dims(usize::MAX, usize::MAX, bucket)?;
        for desc in &inputs {
            if !matches!(desc.data_type, NOE_S32 | NOE_U32)
                || Some(desc.size as usize) != tokens.checked_mul(4)
            {
                anyhow::bail!(
                    "graph `{}` input does not match bucket {}x{}: type {:#x}, {} bytes",
                    path.display(),
                    bucket.batch,
                    bucket.seq,
                    desc.data_type,
                    desc.size
                );
            }
        }
        let output = self.descriptor(ctx, id, NOE_TENSOR_OUTPUT, 0)?;
        let width = element_size(output.data_type)?;
        if output.size as usize % width != 0 {
            anyhow::bail!(
                "graph `{}` output of {} bytes is not a multiple of {width}",
                path.display(),
                output.size
            );
        }
        let elements = output.size as usize / width;
        let pooled = bucket.batch.checked_mul(bucket.hidden_dim);
        let states = tokens.checked_mul(bucket.hidden_dim);
        if Some(elements) != pooled && Some(elements) != states {
            anyhow::bail!(
                "graph `{}` output has {elements} elements; expected batch * hidden or batch * seq * hidden",
                path.display()
            );
        }
        // The header defaults `config` to null, but the library dereferences it.
        let create = noe!(
            lib,
            b"noe_create_job",
            fn(Ctx, u64, *mut u64, *const JobConfig)
        );
        let config = JobConfig {
            npu: std::ptr::null(),
        };
        let mut job = 0u64;
        check(
            unsafe { create(ctx, id, &mut job, &config) },
            "noe_create_job",
        )?;
        Ok(CixGraph {
            id,
            job,
            bucket: bucket.clone(),
            inputs,
            output,
        })
    }

    fn run_cix(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> Result<Vec<f32>> {
        let tokens = checked_run_dims(input_ids.len(), attention_mask.len(), bucket)?;
        let ctx = self
            .ctx
            .ok_or_else(|| anyhow::anyhow!("CIX context not initialized; call load first"))?;
        let graph = self.graphs.get(&bucket.file_name).ok_or_else(|| {
            anyhow::anyhow!(
                "CIX graph `{}` not loaded; call load first",
                bucket.file_name
            )
        })?;
        // The vendor call takes no length and copies the descriptor's size.
        if graph.bucket != *bucket
            || graph
                .inputs
                .iter()
                .any(|d| Some(d.size as usize) != tokens.checked_mul(4))
        {
            anyhow::bail!(
                "CIX graph `{}` does not match bucket {}x{}",
                bucket.file_name,
                bucket.batch,
                bucket.seq
            );
        }
        let _run = self
            .run_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("CIX run lock poisoned"))?;
        let lib = self.library()?;
        let load = noe!(lib, b"noe_load_tensor", fn(Ctx, u64, u32, *const u8));
        let infer = noe!(lib, b"noe_job_infer_sync", fn(Ctx, u64, i32));
        let get = noe!(lib, b"noe_get_tensor", fn(Ctx, u64, u32, u32, *mut u8));

        let ids = &input_ids[..tokens];
        let mask: Vec<i32> = attention_mask[..tokens]
            .iter()
            .map(|&m| i32::from(m))
            .collect();
        let mut raw = vec![0u8; graph.output.size as usize];

        let job = graph.job;
        // SAFETY: both input buffers hold `tokens * 4` bytes and `raw` holds the
        // output size reported by the graph descriptor, all checked above.
        let result = unsafe {
            check(
                load(ctx, job, 0, ids.as_ptr().cast()),
                "noe_load_tensor(ids)",
            )
            .and_then(|()| {
                check(
                    load(ctx, job, 1, mask.as_ptr().cast()),
                    "noe_load_tensor(mask)",
                )
            })
            .and_then(|()| check(infer(ctx, job, CIX_JOB_TIMEOUT_MS), "noe_job_infer_sync"))
            .and_then(|()| {
                check(
                    get(ctx, job, NOE_TENSOR_OUTPUT, 0, raw.as_mut_ptr()),
                    "noe_get_tensor",
                )
            })
        };
        result?;
        dequantize(&raw, &graph.output)
    }
}

#[cfg(feature = "cix-npu")]
impl Drop for CixZhouyiExecutor {
    fn drop(&mut self) {
        self.release_handles();
    }
}

impl Default for CixZhouyiExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphExecutor for CixZhouyiExecutor {
    fn name(&self) -> &'static str {
        "cix-zhouyi"
    }

    fn tier(&self) -> &'static str {
        "native"
    }

    fn probe(&self) -> ProbeStatus {
        self.probe_status()
    }

    fn is_reentrant(&self) -> bool {
        false
    }

    fn load(&mut self, bundle: &GraphBundle) -> Result<()> {
        #[cfg(feature = "cix-npu")]
        {
            self.open_library()?;
            self.release_handles();
            self.ctx = Some(self.init_context()?);
            for bucket in &bundle.graphs {
                if self.graphs.contains_key(&bucket.file_name) {
                    self.release_handles();
                    anyhow::bail!("graph `{}` is listed twice", bucket.file_name);
                }
                let ctx = self.ctx.unwrap_or_default();
                match self.load_graph(ctx, bucket) {
                    Ok(graph) => {
                        self.graphs.insert(bucket.file_name.clone(), graph);
                    }
                    Err(e) => {
                        self.release_handles();
                        return Err(e);
                    }
                }
            }
        }
        #[cfg(not(feature = "cix-npu"))]
        {
            let _ = bundle;
            anyhow::bail!("cix-npu feature disabled")
        }
        #[cfg(feature = "cix-npu")]
        {
            self.loaded = bundle.graphs.clone();
            Ok(())
        }
    }

    fn set_model_dir(&mut self, dir: &std::path::Path) {
        #[cfg(feature = "cix-npu")]
        {
            self.model_dir = dir.to_path_buf();
        }
        #[cfg(not(feature = "cix-npu"))]
        {
            let _ = dir;
        }
    }

    fn shapes(&self) -> &[BucketSpec] {
        &self.loaded
    }

    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> Result<Vec<f32>> {
        #[cfg(not(feature = "cix-npu"))]
        {
            let _ = (input_ids, attention_mask, bucket);
            anyhow::bail!("cix-npu feature disabled")
        }
        #[cfg(feature = "cix-npu")]
        self.run_cix(input_ids, attention_mask, bucket)
    }

    fn close(&mut self) -> Result<()> {
        #[cfg(feature = "cix-npu")]
        {
            self.release_handles();
            self.lib = None;
        }
        self.loaded.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_desc_matches_vendor_abi() {
        assert_eq!(std::mem::size_of::<TensorDesc>(), 28);
    }

    #[test]
    fn dequantize_uses_the_aipu_convention() {
        let desc = TensorDesc {
            scale: 4.0,
            zero_point: 2,
            data_type: NOE_S16,
            ..Default::default()
        };
        let raw: Vec<u8> = [6i16, -10].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(dequantize(&raw, &desc).unwrap(), vec![2.0, -2.0]);
        assert!(dequantize(&raw[..3], &desc).is_err());
        assert!(dequantize(&raw, &TensorDesc { scale: 0.0, ..desc }).is_err());
    }

    #[test]
    fn checked_run_dims_rejects_bad_shapes() {
        let bucket = BucketSpec {
            batch: 2,
            seq: 4,
            dtype: "s32".into(),
            hidden_dim: 8,
            file_name: "graph_2_4.cix".into(),
        };
        assert_eq!(checked_run_dims(8, 8, &bucket).unwrap(), 8);
        assert!(checked_run_dims(7, 8, &bucket).is_err());
        assert!(checked_run_dims(8, 7, &bucket).is_err());
        let overflow = BucketSpec {
            batch: usize::MAX,
            seq: 2,
            ..bucket.clone()
        };
        assert!(checked_run_dims(usize::MAX, usize::MAX, &overflow).is_err());
        let empty = BucketSpec { batch: 0, ..bucket };
        assert!(checked_run_dims(4, 4, &empty).is_err());
    }

    #[cfg(feature = "cix-npu")]
    #[test]
    fn probe_false_when_library_missing() {
        let _lock = env_test_lock();
        let _guard = EnvVarGuard::set(CIX_LIB_ENV, "/definitely/not/a/lib.so");
        let ex = CixZhouyiExecutor::new();
        match ex.probe() {
            ProbeStatus::Unavailable(_) => {}
            ProbeStatus::Available => panic!("expected unavailable"),
        }
    }

    #[cfg(not(feature = "cix-npu"))]
    #[test]
    fn probe_false_when_feature_disabled() {
        let ex = CixZhouyiExecutor::new();
        match ex.probe() {
            ProbeStatus::Unavailable(_) => {}
            ProbeStatus::Available => panic!("expected unavailable"),
        }
    }

    #[cfg(feature = "cix-npu")]
    #[test]
    fn resolve_graph_path_rejects_traversal() {
        let mut ex = CixZhouyiExecutor::new();
        ex.set_model_dir("/tmp/model");
        let bucket = BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "f16".into(),
            hidden_dim: 4,
            file_name: "../escape.cix".into(),
        };
        assert!(ex.resolve_graph_path(&bucket).is_err());
    }

    #[cfg(feature = "cix-npu")]
    #[test]
    fn resolve_graph_path_rejects_absolute() {
        let mut ex = CixZhouyiExecutor::new();
        ex.set_model_dir("/tmp/model");
        let bucket = BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "f16".into(),
            hidden_dim: 4,
            file_name: "/etc/passwd".into(),
        };
        assert!(ex.resolve_graph_path(&bucket).is_err());
    }
}
