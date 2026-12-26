//! Causal prefill attention on tensor cores (`kernels_cuda/attention_mma.cuh`,
//! `attention_mma_d64.cu`/`attention_mma_d128.cu`), behind
//! [`Model::attention_prefill`] for dense, MoE and Kolibri-1 models with f16
//! weights. Q/K/V/P in f16, f32 accumulation and an f32 softmax: the numerics of
//! the bidirectional kernel ([`Model::attention_mma_bidir`]). See
//! docs/design/causal-mma-attention.md.

use super::*;
use crate::error::ReflexError;

/// Must match `MmaCausalParams` in `kernels_cuda/attention_mma.cuh` field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MmaCausalParams {
    rows: u32,
    start_pos: u32,
    num_q_heads: u32,
    group_size: u32,
    kv_stride: u32,
    window: u32,
    scale: f32,
}

// SAFETY: a plain-old-data #[repr(C)] struct, passed to the kernel by value.
unsafe impl DeviceRepr for MmaCausalParams {}

/// Query vectors per block (4 warps of one m16 tile each).
const MMA_CAUSAL_QUERIES_PER_BLOCK: usize = 64;

/// A resumed prefill (at least [`ATTN_TILED_MIN_START`] positions cached) takes the
/// tensor-core kernel from this many rows up, even when `rows * group_size` doesn't
/// fill a block (where [`attn_tiled_preferred`] would pick the online kernel): one
/// block per KV head walks the cached prefix at tensor-core speed, against the online
/// kernel's one block per (row, query head). See
/// `attention_mma_crossover_timings_resumed`.
pub(super) const ATTN_MMA_RESUMED_MIN_ROWS: usize = 2;

/// Whether [`Model::attention_prefill`] prefers the tensor-core kernel for `rows`
/// rows after `start_pos` cached positions (shape and weights permitting): wherever
/// the tiled kernel would run, and on short resumed prefills too. Fresh prompts
/// below [`ATTN_TILED_MIN_ROWS`] never load a module.
pub(super) fn attn_mma_preferred(rows: usize, start_pos: usize, group_size: usize) -> bool {
    attn_tiled_preferred(rows, start_pos, group_size)
        || (start_pos >= ATTN_TILED_MIN_START && rows >= ATTN_MMA_RESUMED_MIN_ROWS)
}

/// `attention_mma_d<D>.cu`'s functions, in module order.
const KERNEL_ATTN: usize = 0;
const KERNEL_CONVERT: usize = 1;

/// The causal tensor-core attention kernels, one module per head dim (64, 128),
/// each loaded on the first prefill that uses it. They run when the model's
/// weights are f16 and the GPU is sm_75+; `REFLEX_ATTN_MMA=0` turns them off (the
/// f32 tiled kernel runs instead), the same switch as the encoders' kernels.
pub(super) struct CausalMmaKernels {
    enabled: Cell<bool>,
    /// `[d64, d128]`.
    modules: [std::sync::OnceLock<Vec<AotKernel>>; 2],
    cc: std::sync::OnceLock<(i32, i32)>,
}

impl CausalMmaKernels {
    pub(super) fn from_env() -> Result<Self, ReflexError> {
        let enabled = match std::env::var("REFLEX_ATTN_MMA").as_deref() {
            Err(_) | Ok("") | Ok("1") | Ok("on") => true,
            Ok("0") | Ok("off") => false,
            Ok(other) => {
                return Err(crate::reflex_err!(
                    InvalidInput,
                    "REFLEX_ATTN_MMA must be `1`/`on` (the default) or `0`/`off`, got {other:?}"
                ))
            }
        };
        Ok(Self {
            enabled: Cell::new(enabled),
            modules: Default::default(),
            cc: std::sync::OnceLock::new(),
        })
    }

    /// For tests that compare the kernels on one loaded model.
    #[cfg(test)]
    pub(super) fn set_enabled(&self, on: bool) {
        self.enabled.set(on);
    }

    /// Whether the module for `head_dim` has been loaded (tests).
    #[cfg(test)]
    pub(super) fn loaded(&self, head_dim: usize) -> bool {
        match head_dim {
            64 => self.modules[0].get().is_some(),
            128 => self.modules[1].get().is_some(),
            _ => false,
        }
    }

    /// Whether these kernels can run `s` on this device: enabled, sm_75+, head dim
    /// 64 or 128, `qk_dim == v_dim` and the contiguous `[pos, kv_head, d]` cache
    /// layout. The caller also checks the weight type and [`attn_tiled_fits`]
    /// (which covers the GQA group and the two-row minimum).
    pub(super) fn usable(&self, device: &Arc<CudaDevice>, s: &OnlineAttnShape) -> bool {
        let num_kv_heads = s.num_q_heads / s.group_size.max(1);
        self.enabled.get()
            && matches!(s.qk_dim, 64 | 128)
            && s.v_dim == s.qk_dim
            && s.k_head_stride == s.qk_dim
            && s.v_head_stride == s.qk_dim
            && s.k_pos_stride == num_kv_heads * s.qk_dim
            && s.v_pos_stride == num_kv_heads * s.qk_dim
            && self.compute_capability(device) >= (7, 5)
    }

    fn compute_capability(&self, device: &Arc<CudaDevice>) -> (i32, i32) {
        *self.cc.get_or_init(|| {
            device
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .and_then(|major| {
                    device
                        .attribute(
                            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        )
                        .map(|minor| (major, minor))
                })
                .unwrap_or((0, 0))
        })
    }

    fn module(
        &self,
        device: &Arc<CudaDevice>,
        head_dim: usize,
    ) -> Result<&[AotKernel], ReflexError> {
        let (i, bytes, name, functions): (_, &'static [u8], _, [&'static str; 2]) = match head_dim {
            64 => (
                0,
                include_bytes!(env!("REFLEX_KERNEL_ATTENTION_MMA_D64")),
                "attention_mma_d64",
                [
                    "attention_mma_causal_d64_kernel",
                    "attn_mma_causal_d64_kv_to_f16_kernel",
                ],
            ),
            128 => (
                1,
                include_bytes!(env!("REFLEX_KERNEL_ATTENTION_MMA_D128")),
                "attention_mma_d128",
                [
                    "attention_mma_causal_d128_kernel",
                    "attn_mma_causal_d128_kv_to_f16_kernel",
                ],
            ),
            _ => {
                return Err(crate::reflex_err!(
                    Other,
                    "no tensor-core causal attention kernel for d {head_dim}"
                ))
            }
        };
        if let Some(m) = self.modules[i].get() {
            return Ok(m);
        }
        let kernels = aot::load_kernel_module(device, bytes, name, &functions)?;
        if kernels.len() != functions.len() {
            return Err(crate::reflex_err!(Cuda, "missing kernels in module {name}"));
        }
        Ok(self.modules[i].get_or_init(|| kernels))
    }
}

impl Model {
    /// Causal attention on tensor cores: same layout, masking and output as
    /// [`Self::attention_online`], Q/K/V/P rounded to f16. `s` must pass
    /// [`CausalMmaKernels::usable`] and [`attn_tiled_fits`]. An f16 cache is read
    /// directly. An f32 one is first rounded to an f16 copy of this layer's
    /// `0..start_pos + rows` positions, as the f16 cache's writes round, so the two
    /// cache types give bit-identical output for the same inputs.
    pub(super) fn attention_mma_causal(
        &self,
        q: &CudaSlice<f32>,
        k_cache: &KvView,
        v_cache: &KvView,
        s: &OnlineAttnShape,
    ) -> Result<CudaSlice<f32>, ReflexError> {
        let d = s.qk_dim;
        let g = s.group_size;
        let module = self.attn_mma.module(&self.device, d)?;
        let (rows, nqh) = (s.rows, s.num_q_heads);
        let nkv = nqh / g;
        let kv_len = s.start_pos + rows;
        let n = kv_len * nkv * d;

        let hpb = g.min(MMA_CAUSAL_QUERIES_PER_BLOCK);
        let rpb = MMA_CAUSAL_QUERIES_PER_BLOCK / hpb;
        let params = MmaCausalParams {
            rows: rows as u32,
            start_pos: s.start_pos as u32,
            num_q_heads: nqh as u32,
            group_size: g as u32,
            kv_stride: (nkv * d) as u32,
            window: s.window as u32,
            scale: s.scale,
        };
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(rpb) as u32, (nkv * (g / hpb)) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let out = self.alloc_out(rows * nqh * d, "attn_mma_causal")?;
        let out_ptr = *out.device_ptr();
        let launch_err = |e| crate::gpu_err!(e, "attn_mma_causal launch: {e}");
        match (k_cache, v_cache) {
            (KvView::F16(k), KvView::F16(v)) => {
                if k.len() < n || v.len() < n {
                    return Err(short_kv_err(kv_len));
                }
                unsafe {
                    module[KERNEL_ATTN]
                        .function
                        .clone()
                        .launch(cfg, (q, k, v, out_ptr, params))
                        .map_err(launch_err)?;
                }
            }
            (KvView::F32(k), KvView::F32(v)) => {
                if k.len() < n || v.len() < n {
                    return Err(short_kv_err(kv_len));
                }
                // SAFETY: f16 has no invalid bit patterns, and the conversion
                // writes all `n` elements before the attention kernel reads them.
                let alloc16 = || {
                    unsafe { self.device.alloc::<half::f16>(n) }
                        .map_err(|e| crate::gpu_err!(e, "attn_mma_causal K/V f16 alloc: {e}"))
                };
                let (k16, v16) = (alloc16()?, alloc16()?);
                let threads = 256u32;
                let conv = LaunchConfig {
                    grid_dim: (((n / 4) as u32).div_ceil(threads).clamp(1, 4096), 1, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    module[KERNEL_CONVERT]
                        .function
                        .clone()
                        .launch(conv, (k, v, &k16, &v16, n as u64))
                        .map_err(|e| crate::gpu_err!(e, "attn_mma_causal kv_to_f16 launch: {e}"))?;
                    module[KERNEL_ATTN]
                        .function
                        .clone()
                        .launch(cfg, (q, &k16, &v16, out_ptr, params))
                        .map_err(launch_err)?;
                }
            }
            _ => {
                return Err(crate::reflex_err!(
                    Other,
                    "internal: attention got K and V of different types"
                ))
            }
        }
        Ok(out)
    }
}

fn short_kv_err(kv_len: usize) -> ReflexError {
    crate::reflex_err!(Other, "internal: K/V view shorter than {kv_len} positions")
}
