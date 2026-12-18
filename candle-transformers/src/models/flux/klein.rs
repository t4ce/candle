//! FLUX.2 [klein] 4B distilled model, Qwen3-4B encoder, and 32-ch AutoEncoderKLFlux2 decoder.

use super::model::{attention, timestep_embedding, EmbedNd};
use crate::models::stable_diffusion::unet_2d_blocks::{
    UNetMidBlock2D, UNetMidBlock2DConfig, UpDecoderBlock2D, UpDecoderBlock2DConfig,
};
use crate::models::with_tracing::QMatMul;
use crate::quantized_nn::{linear_no_bias, Linear, RmsNorm};
use crate::quantized_var_builder::VarBuilder as QuantizedVarBuilder;
use crate::utils::repeat_kv;
use candle::quantized::{gguf_file, QTensor};
use candle::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Activation, Conv2d, Conv2dConfig, GroupNorm, LayerNorm, VarBuilder};
use std::collections::HashSet;
use std::io::{Read, Seek};
use std::sync::Arc;

pub const QWEN3_MAX_SEQ_LEN: usize = 512;
pub const QWEN3_PAD_TOKEN_ID: u32 = 151643;
pub const QWEN3_OUTPUT_LAYERS: [usize; 3] = [9, 18, 27];

/// Formats a raw prompt using the official FLUX.2 [klein] Qwen3 chat template
/// (`add_generation_prompt=True`, `enable_thinking=False`).
pub fn format_klein_prompt(prompt: &str) -> String {
    format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

#[derive(Debug, Clone)]
struct QwenMlp {
    gate_proj: QMatMul,
    up_proj: QMatMul,
    down_proj: QMatMul,
}

impl QwenMlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x)?.apply(&Activation::Silu)?;
        let up = self.up_proj.forward(x)?;
        self.down_proj.forward(&(gate * up)?)
    }
}

#[derive(Debug, Clone)]
struct QwenAttention {
    q_proj: QMatMul,
    k_proj: QMatMul,
    v_proj: QMatMul,
    o_proj: QMatMul,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
}

impl QwenAttention {
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = self
            .q_norm
            .forward(&q.flatten(0, 2)?)?
            .reshape((b, self.num_heads, l, self.head_dim))?;
        let k = self
            .k_norm
            .forward(&k.flatten(0, 2)?)?
            .reshape((b, self.num_kv_heads, l, self.head_dim))?;

        let q = candle_nn::rotary_emb::rope(&q.contiguous()?, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&k.contiguous()?, cos, sin)?;

        let k = repeat_kv(k, self.num_kv_groups)?.contiguous()?;
        let v = repeat_kv(v, self.num_kv_groups)?.contiguous()?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?.broadcast_add(mask)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, l, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&ctx)
    }
}

#[derive(Debug, Clone)]
struct QwenLayer {
    ln1: RmsNorm,
    attn: QwenAttention,
    ln2: RmsNorm,
    mlp: QwenMlp,
}

impl QwenLayer {
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let h = self.ln1.forward(x)?;
        let h = self.attn.forward(&h, cos, sin, mask)?;
        let x = (x + h)?;
        let h2 = self.ln2.forward(&x)?;
        let h2 = self.mlp.forward(&h2)?;
        x + h2
    }
}

/// Encoder-only quantized Qwen3-4B model that extracts stacked intermediate hidden states
/// without allocating a KV cache or dequantizing the full token embedding table.
#[derive(Debug, Clone)]
pub struct Qwen3Encoder {
    embed_tokens: Arc<QTensor>,
    layers: Vec<QwenLayer>,
    cos: Tensor,
    sin: Tensor,
    hidden_size: usize,
    max_seq_len: usize,
    device: Device,
}

impl Qwen3Encoder {
    pub fn from_gguf_reader_with_progress<R, F>(
        reader: &mut R,
        max_layers: usize,
        device: &Device,
        mut on_tensor: F,
    ) -> Result<Self>
    where
        R: Read + Seek,
        F: FnMut(usize, usize, u64),
    {
        let content = gguf_file::Content::read(reader)?;
        let md_get = |key: &str| -> Result<&gguf_file::Value> {
            content
                .metadata
                .get(key)
                .ok_or_else(|| candle::Error::Msg(format!("missing GGUF metadata {key}")))
        };

        let num_heads = md_get("qwen3.attention.head_count")?.to_u32()? as usize;
        let num_kv_heads = md_get("qwen3.attention.head_count_kv")?.to_u32()? as usize;
        let head_dim = md_get("qwen3.attention.key_length")?.to_u32()? as usize;
        let total_layers = md_get("qwen3.block_count")?.to_u32()? as usize;
        let hidden_size = md_get("qwen3.embedding_length")?.to_u32()? as usize;
        let rms_norm_eps = md_get("qwen3.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        let rope_freq_base = md_get("qwen3.rope.freq_base")?.to_f32()? as f64;

        let num_layers = max_layers.min(total_layers);
        if num_layers == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            candle::bail!(
                "invalid Qwen3 geometry: num_layers={num_layers}, heads={num_heads}, kv_heads={num_kv_heads}"
            );
        }
        let num_kv_groups = num_heads / num_kv_heads;

        let mut needed = HashSet::new();
        needed.insert("token_embd.weight".to_string());
        for i in 0..num_layers {
            let p = format!("blk.{i}");
            needed.insert(format!("{p}.attn_norm.weight"));
            needed.insert(format!("{p}.ffn_norm.weight"));
            needed.insert(format!("{p}.attn_q.weight"));
            needed.insert(format!("{p}.attn_k.weight"));
            needed.insert(format!("{p}.attn_v.weight"));
            needed.insert(format!("{p}.attn_output.weight"));
            needed.insert(format!("{p}.attn_q_norm.weight"));
            needed.insert(format!("{p}.attn_k_norm.weight"));
            needed.insert(format!("{p}.ffn_gate.weight"));
            needed.insert(format!("{p}.ffn_up.weight"));
            needed.insert(format!("{p}.ffn_down.weight"));
        }

        let mut entries: Vec<(&String, u64, u64)> = content
            .tensor_infos
            .iter()
            .filter(|(name, _)| needed.contains(*name))
            .map(|(name, info)| {
                let elems = info.shape.elem_count();
                let block = info.ggml_dtype.block_size();
                let bytes = (elems / block * info.ggml_dtype.type_size()) as u64;
                (name, info.offset, bytes)
            })
            .collect();
        entries.sort_unstable_by_key(|(_, offset, _)| *offset);

        let total = entries.len();
        let mut loaded_bytes = 0u64;
        let mut tensors = std::collections::HashMap::with_capacity(total);
        for (idx, (name, _, bytes)) in entries.into_iter().enumerate() {
            let t = content.tensor(reader, name, device)?;
            tensors.insert(name.to_string(), t);
            loaded_bytes = loaded_bytes.saturating_add(bytes);
            on_tensor(idx + 1, total, loaded_bytes);
        }

        let mut take = |name: &str| -> Result<QTensor> {
            tensors
                .remove(name)
                .ok_or_else(|| candle::Error::Msg(format!("missing Qwen3 GGUF tensor {name}")))
        };

        let embed_tokens = Arc::new(take("token_embd.weight")?);
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = format!("blk.{i}");
            let ln1 = RmsNorm::from_qtensor(take(&format!("{p}.attn_norm.weight"))?, rms_norm_eps)?;
            let ln2 = RmsNorm::from_qtensor(take(&format!("{p}.ffn_norm.weight"))?, rms_norm_eps)?;
            let q_norm =
                RmsNorm::from_qtensor(take(&format!("{p}.attn_q_norm.weight"))?, rms_norm_eps)?;
            let k_norm =
                RmsNorm::from_qtensor(take(&format!("{p}.attn_k_norm.weight"))?, rms_norm_eps)?;
            let q_proj = QMatMul::from_weights(Arc::new(take(&format!("{p}.attn_q.weight"))?))?;
            let k_proj = QMatMul::from_weights(Arc::new(take(&format!("{p}.attn_k.weight"))?))?;
            let v_proj = QMatMul::from_weights(Arc::new(take(&format!("{p}.attn_v.weight"))?))?;
            let o_proj =
                QMatMul::from_weights(Arc::new(take(&format!("{p}.attn_output.weight"))?))?;
            let gate_proj =
                QMatMul::from_weights(Arc::new(take(&format!("{p}.ffn_gate.weight"))?))?;
            let up_proj = QMatMul::from_weights(Arc::new(take(&format!("{p}.ffn_up.weight"))?))?;
            let down_proj =
                QMatMul::from_weights(Arc::new(take(&format!("{p}.ffn_down.weight"))?))?;
            layers.push(QwenLayer {
                ln1,
                attn: QwenAttention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    num_heads,
                    num_kv_heads,
                    num_kv_groups,
                    head_dim,
                },
                ln2,
                mlp: QwenMlp {
                    gate_proj,
                    up_proj,
                    down_proj,
                },
            });
        }

        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_freq_base.powf(i as f64 / head_dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?;
        let t = Tensor::arange(0u32, QWEN3_MAX_SEQ_LEN as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((QWEN3_MAX_SEQ_LEN, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        Ok(Self {
            embed_tokens,
            layers,
            cos,
            sin,
            hidden_size,
            max_seq_len: QWEN3_MAX_SEQ_LEN,
            device: device.clone(),
        })
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Runs Qwen3 layers on padded `[seq_len]` token IDs and concatenates the requested
    /// HuggingFace `hidden_states` indices (where `k` is the output after layer `k - 1`)
    /// into `[1, seq_len, k_len * hidden_size]`.
    pub fn encode_hidden_states<F>(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        out_layers: &[usize],
        mut on_layer: F,
    ) -> Result<Tensor>
    where
        F: FnMut(usize, usize),
    {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.max_seq_len || attention_mask.len() != seq_len {
            candle::bail!(
                "invalid Qwen3 input lengths: ids={}, mask={}, max={}",
                input_ids.len(),
                attention_mask.len(),
                self.max_seq_len
            );
        }
        for &target in out_layers {
            if target == 0 || target > self.layers.len() {
                candle::bail!(
                    "requested Qwen3 hidden_states[{target}] out of range (loaded {} layers)",
                    self.layers.len()
                );
            }
        }

        let ids_t = Tensor::new(input_ids, &self.device)?.unsqueeze(0)?;
        let mut x = self.embed_tokens.embedding(&ids_t)?;

        let cos = self.cos.narrow(0, 0, seq_len)?;
        let sin = self.sin.narrow(0, 0, seq_len)?;

        let mut mask_data = vec![f32::NEG_INFINITY; seq_len * seq_len];
        for q in 0..seq_len {
            let mut row_has_valid = false;
            for k in 0..=q {
                if attention_mask[k] != 0 {
                    mask_data[q * seq_len + k] = 0.0;
                    row_has_valid = true;
                }
            }
            if !row_has_valid {
                mask_data[q * seq_len] = 0.0;
            }
        }
        let mask = Tensor::from_vec(mask_data, (1, 1, seq_len, seq_len), &self.device)?;

        let mut collected: Vec<Option<Tensor>> = vec![None; out_layers.len()];
        let total = self.layers.len();
        for (idx, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, &cos, &sin, &mask)?;
            on_layer(idx + 1, total);
            let hf_idx = idx + 1;
            for (slot, &target) in out_layers.iter().enumerate() {
                if target == hf_idx {
                    collected[slot] = Some(x.clone());
                }
            }
        }

        let states: Vec<Tensor> = collected
            .into_iter()
            .enumerate()
            .map(|(slot, opt)| {
                opt.ok_or_else(|| {
                    candle::Error::Msg(format!(
                        "missing collected hidden state for target {}",
                        out_layers[slot]
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let stacked = Tensor::stack(&states, 1)?;
        stacked
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((1, seq_len, out_layers.len() * self.hidden_size))
    }
}

#[derive(Debug, Clone)]
pub struct KleinConfig {
    pub in_channels: usize,
    pub context_in_dim: usize,
    pub hidden_size: usize,
    pub mlp_ratio: f64,
    pub num_heads: usize,
    pub depth: usize,
    pub depth_single_blocks: usize,
    pub axes_dim: Vec<usize>,
    pub theta: usize,
}

impl KleinConfig {
    pub fn klein_4b() -> Self {
        Self {
            in_channels: 128,
            context_in_dim: 7680,
            hidden_size: 3072,
            mlp_ratio: 3.0,
            num_heads: 24,
            depth: 5,
            depth_single_blocks: 20,
            axes_dim: vec![32, 32, 32, 32],
            theta: 2000,
        }
    }
}

fn layer_norm_no_bias(dim: usize, dev: &Device) -> Result<LayerNorm> {
    let ws = Tensor::ones(dim, DType::F32, dev)?;
    Ok(LayerNorm::new_no_bias(ws, 1e-6))
}

fn swiglu(xs: &Tensor) -> Result<Tensor> {
    let chunks = xs.chunk(2, D::Minus1)?;
    if chunks.len() != 2 {
        candle::bail!("expected 2 chunks for SwiGLU, got {}", chunks.len());
    }
    candle_nn::ops::silu(&chunks[0])? * &chunks[1]
}

#[derive(Debug, Clone)]
struct MlpEmbedder {
    in_layer: Linear,
    out_layer: Linear,
}

impl MlpEmbedder {
    fn new(in_sz: usize, h_sz: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let in_layer = linear_no_bias(in_sz, h_sz, vb.pp("in_layer"))?;
        let out_layer = linear_no_bias(h_sz, h_sz, vb.pp("out_layer"))?;
        Ok(Self {
            in_layer,
            out_layer,
        })
    }
}

impl Module for MlpEmbedder {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply(&self.in_layer)?.silu()?.apply(&self.out_layer)
    }
}

#[derive(Debug, Clone)]
struct QkNorm {
    query_norm: candle_nn::RmsNorm,
    key_norm: candle_nn::RmsNorm,
}

impl QkNorm {
    fn new(dim: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let query_norm = vb.get(dim, "query_norm.scale")?.dequantize(vb.device())?;
        let query_norm = candle_nn::RmsNorm::new(query_norm, 1e-6);
        let key_norm = vb.get(dim, "key_norm.scale")?.dequantize(vb.device())?;
        let key_norm = candle_nn::RmsNorm::new(key_norm, 1e-6);
        Ok(Self {
            query_norm,
            key_norm,
        })
    }
}

struct ModulationOut {
    shift: Tensor,
    scale: Tensor,
    gate: Tensor,
}

impl ModulationOut {
    fn scale_shift(&self, xs: &Tensor) -> Result<Tensor> {
        xs.broadcast_mul(&(&self.scale + 1.)?)?
            .broadcast_add(&self.shift)
    }

    fn gate(&self, xs: &Tensor) -> Result<Tensor> {
        self.gate.broadcast_mul(xs)
    }
}

#[derive(Debug, Clone)]
struct Modulation1 {
    lin: Linear,
}

impl Modulation1 {
    fn new(dim: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let lin = linear_no_bias(dim, 3 * dim, vb.pp("lin"))?;
        Ok(Self { lin })
    }

    fn forward(&self, vec_: &Tensor) -> Result<ModulationOut> {
        let ys = vec_
            .silu()?
            .apply(&self.lin)?
            .unsqueeze(1)?
            .chunk(3, D::Minus1)?;
        if ys.len() != 3 {
            candle::bail!("unexpected len from chunk {}", ys.len())
        }
        Ok(ModulationOut {
            shift: ys[0].clone(),
            scale: ys[1].clone(),
            gate: ys[2].clone(),
        })
    }
}

#[derive(Debug, Clone)]
struct Modulation2 {
    lin: Linear,
}

impl Modulation2 {
    fn new(dim: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let lin = linear_no_bias(dim, 6 * dim, vb.pp("lin"))?;
        Ok(Self { lin })
    }

    fn forward(&self, vec_: &Tensor) -> Result<(ModulationOut, ModulationOut)> {
        let ys = vec_
            .silu()?
            .apply(&self.lin)?
            .unsqueeze(1)?
            .chunk(6, D::Minus1)?;
        if ys.len() != 6 {
            candle::bail!("unexpected len from chunk {}", ys.len())
        }
        let mod1 = ModulationOut {
            shift: ys[0].clone(),
            scale: ys[1].clone(),
            gate: ys[2].clone(),
        };
        let mod2 = ModulationOut {
            shift: ys[3].clone(),
            scale: ys[4].clone(),
            gate: ys[5].clone(),
        };
        Ok((mod1, mod2))
    }
}

#[derive(Debug, Clone)]
struct KleinAttention {
    qkv: Linear,
    norm: QkNorm,
    proj: Linear,
    num_heads: usize,
}

impl KleinAttention {
    fn new(dim: usize, num_heads: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let head_dim = dim / num_heads;
        let qkv = linear_no_bias(dim, dim * 3, vb.pp("qkv"))?;
        let norm = QkNorm::new(head_dim, vb.pp("norm"))?;
        let proj = linear_no_bias(dim, dim, vb.pp("proj"))?;
        Ok(Self {
            qkv,
            norm,
            proj,
            num_heads,
        })
    }

    fn qkv(&self, xs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let qkv = xs.apply(&self.qkv)?;
        let (b, l, _khd) = qkv.dims3()?;
        let qkv = qkv.reshape((b, l, 3, self.num_heads, ()))?;
        let q = qkv.i((.., .., 0))?.transpose(1, 2)?;
        let k = qkv.i((.., .., 1))?.transpose(1, 2)?;
        let v = qkv.i((.., .., 2))?.transpose(1, 2)?;
        let q = q.apply(&self.norm.query_norm)?;
        let k = k.apply(&self.norm.key_norm)?;
        Ok((q, k, v))
    }
}

#[derive(Debug, Clone)]
struct KleinMlp {
    lin1: Linear,
    lin2: Linear,
}

impl KleinMlp {
    fn new(in_sz: usize, mlp_sz: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let lin1 = linear_no_bias(in_sz, mlp_sz * 2, vb.pp("0"))?;
        let lin2 = linear_no_bias(mlp_sz, in_sz, vb.pp("2"))?;
        Ok(Self { lin1, lin2 })
    }
}

impl Module for KleinMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let hidden = swiglu(&xs.apply(&self.lin1)?)?;
        hidden.apply(&self.lin2)
    }
}

#[derive(Debug, Clone)]
struct DoubleStreamBlock {
    img_norm1: LayerNorm,
    img_attn: KleinAttention,
    img_norm2: LayerNorm,
    img_mlp: KleinMlp,
    txt_norm1: LayerNorm,
    txt_attn: KleinAttention,
    txt_norm2: LayerNorm,
    txt_mlp: KleinMlp,
}

impl DoubleStreamBlock {
    fn new(cfg: &KleinConfig, vb: QuantizedVarBuilder) -> Result<Self> {
        let h_sz = cfg.hidden_size;
        let mlp_sz = (h_sz as f64 * cfg.mlp_ratio) as usize;
        let dev = vb.device();
        let img_norm1 = layer_norm_no_bias(h_sz, dev)?;
        let img_attn = KleinAttention::new(h_sz, cfg.num_heads, vb.pp("img_attn"))?;
        let img_norm2 = layer_norm_no_bias(h_sz, dev)?;
        let img_mlp = KleinMlp::new(h_sz, mlp_sz, vb.pp("img_mlp"))?;
        let txt_norm1 = layer_norm_no_bias(h_sz, dev)?;
        let txt_attn = KleinAttention::new(h_sz, cfg.num_heads, vb.pp("txt_attn"))?;
        let txt_norm2 = layer_norm_no_bias(h_sz, dev)?;
        let txt_mlp = KleinMlp::new(h_sz, mlp_sz, vb.pp("txt_mlp"))?;
        Ok(Self {
            img_norm1,
            img_attn,
            img_norm2,
            img_mlp,
            txt_norm1,
            txt_attn,
            txt_norm2,
            txt_mlp,
        })
    }

    fn forward(
        &self,
        img: &Tensor,
        txt: &Tensor,
        img_mod: &(ModulationOut, ModulationOut),
        txt_mod: &(ModulationOut, ModulationOut),
        pe: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (img_mod1, img_mod2) = img_mod;
        let (txt_mod1, txt_mod2) = txt_mod;

        let img_modulated = img_mod1.scale_shift(&img.apply(&self.img_norm1)?)?;
        let (img_q, img_k, img_v) = self.img_attn.qkv(&img_modulated)?;

        let txt_modulated = txt_mod1.scale_shift(&txt.apply(&self.txt_norm1)?)?;
        let (txt_q, txt_k, txt_v) = self.txt_attn.qkv(&txt_modulated)?;

        let q = Tensor::cat(&[txt_q, img_q], 2)?;
        let k = Tensor::cat(&[txt_k, img_k], 2)?;
        let v = Tensor::cat(&[txt_v, img_v], 2)?;

        let attn = attention(&q, &k, &v, pe)?;
        let txt_len = txt.dim(1)?;
        let txt_attn = attn.narrow(1, 0, txt_len)?;
        let img_attn = attn.narrow(1, txt_len, attn.dim(1)? - txt_len)?;

        let img = (img + img_mod1.gate(&img_attn.apply(&self.img_attn.proj)?))?;
        let img = (&img
            + img_mod2.gate(
                &img_mod2
                    .scale_shift(&img.apply(&self.img_norm2)?)?
                    .apply(&self.img_mlp)?,
            )?)?;

        let txt = (txt + txt_mod1.gate(&txt_attn.apply(&self.txt_attn.proj)?))?;
        let txt = (&txt
            + txt_mod2.gate(
                &txt_mod2
                    .scale_shift(&txt.apply(&self.txt_norm2)?)?
                    .apply(&self.txt_mlp)?,
            )?)?;

        Ok((img, txt))
    }
}

#[derive(Debug, Clone)]
struct SingleStreamBlock {
    linear1: Linear,
    linear2: Linear,
    norm: QkNorm,
    pre_norm: LayerNorm,
    h_sz: usize,
    mlp_sz: usize,
    num_heads: usize,
}

impl SingleStreamBlock {
    fn new(cfg: &KleinConfig, vb: QuantizedVarBuilder) -> Result<Self> {
        let h_sz = cfg.hidden_size;
        let mlp_sz = (h_sz as f64 * cfg.mlp_ratio) as usize;
        let head_dim = h_sz / cfg.num_heads;
        let linear1 = linear_no_bias(h_sz, h_sz * 3 + mlp_sz * 2, vb.pp("linear1"))?;
        let linear2 = linear_no_bias(h_sz + mlp_sz, h_sz, vb.pp("linear2"))?;
        let norm = QkNorm::new(head_dim, vb.pp("norm"))?;
        let pre_norm = layer_norm_no_bias(h_sz, vb.device())?;
        Ok(Self {
            linear1,
            linear2,
            norm,
            pre_norm,
            h_sz,
            mlp_sz,
            num_heads: cfg.num_heads,
        })
    }

    fn forward(&self, xs: &Tensor, mod_: &ModulationOut, pe: &Tensor) -> Result<Tensor> {
        let x_mod = mod_.scale_shift(&xs.apply(&self.pre_norm)?)?;
        let x_mod = x_mod.apply(&self.linear1)?;
        let qkv = x_mod.narrow(D::Minus1, 0, 3 * self.h_sz)?;
        let (b, l, _khd) = qkv.dims3()?;
        let qkv = qkv.reshape((b, l, 3, self.num_heads, ()))?;
        let q = qkv.i((.., .., 0))?.transpose(1, 2)?;
        let k = qkv.i((.., .., 1))?.transpose(1, 2)?;
        let v = qkv.i((.., .., 2))?.transpose(1, 2)?;
        let mlp = x_mod.narrow(D::Minus1, 3 * self.h_sz, 2 * self.mlp_sz)?;
        let q = q.apply(&self.norm.query_norm)?;
        let k = k.apply(&self.norm.key_norm)?;
        let attn = attention(&q, &k, &v, pe)?;
        let output = Tensor::cat(&[attn, swiglu(&mlp)?], 2)?.apply(&self.linear2)?;
        xs + mod_.gate(&output)
    }
}

#[derive(Debug, Clone)]
struct LastLayer {
    norm_final: LayerNorm,
    linear: Linear,
    ada_ln_modulation: Linear,
}

impl LastLayer {
    fn new(h_sz: usize, out_c: usize, vb: QuantizedVarBuilder) -> Result<Self> {
        let norm_final = layer_norm_no_bias(h_sz, vb.device())?;
        let linear = linear_no_bias(h_sz, out_c, vb.pp("linear"))?;
        let ada_ln_modulation = linear_no_bias(h_sz, 2 * h_sz, vb.pp("adaLN_modulation.1"))?;
        Ok(Self {
            norm_final,
            linear,
            ada_ln_modulation,
        })
    }

    fn forward(&self, xs: &Tensor, vec_: &Tensor) -> Result<Tensor> {
        let chunks = vec_.silu()?.apply(&self.ada_ln_modulation)?.chunk(2, 1)?;
        let (shift, scale) = (&chunks[0], &chunks[1]);
        let xs = xs
            .apply(&self.norm_final)?
            .broadcast_mul(&(scale.unsqueeze(1)? + 1.0)?)?
            .broadcast_add(&shift.unsqueeze(1)?)?;
        xs.apply(&self.linear)
    }
}

/// Step-invariant per-generation DiT inputs (see [`Flux2Klein::prepare_context`]).
#[derive(Debug, Clone)]
pub struct KleinContext {
    pub pe: Tensor,
    pub txt: Tensor,
}

/// Quantized FLUX.2 [klein] 4B rectified-flow DiT backbone.
#[derive(Debug, Clone)]
pub struct Flux2Klein {
    img_in: Linear,
    txt_in: Linear,
    time_in: MlpEmbedder,
    double_stream_modulation_img: Modulation2,
    double_stream_modulation_txt: Modulation2,
    single_stream_modulation: Modulation1,
    pe_embedder: EmbedNd,
    double_blocks: Vec<DoubleStreamBlock>,
    single_blocks: Vec<SingleStreamBlock>,
    final_layer: LastLayer,
}

impl Flux2Klein {
    pub fn new(cfg: &KleinConfig, vb: QuantizedVarBuilder) -> Result<Self> {
        let img_in = linear_no_bias(cfg.in_channels, cfg.hidden_size, vb.pp("img_in"))?;
        let txt_in = linear_no_bias(cfg.context_in_dim, cfg.hidden_size, vb.pp("txt_in"))?;
        let time_in = MlpEmbedder::new(256, cfg.hidden_size, vb.pp("time_in"))?;
        let double_stream_modulation_img =
            Modulation2::new(cfg.hidden_size, vb.pp("double_stream_modulation_img"))?;
        let double_stream_modulation_txt =
            Modulation2::new(cfg.hidden_size, vb.pp("double_stream_modulation_txt"))?;
        let single_stream_modulation =
            Modulation1::new(cfg.hidden_size, vb.pp("single_stream_modulation"))?;

        let mut double_blocks = Vec::with_capacity(cfg.depth);
        let vb_d = vb.pp("double_blocks");
        for idx in 0..cfg.depth {
            double_blocks.push(DoubleStreamBlock::new(cfg, vb_d.pp(idx))?);
        }

        let mut single_blocks = Vec::with_capacity(cfg.depth_single_blocks);
        let vb_s = vb.pp("single_blocks");
        for idx in 0..cfg.depth_single_blocks {
            single_blocks.push(SingleStreamBlock::new(cfg, vb_s.pp(idx))?);
        }

        let final_layer = LastLayer::new(cfg.hidden_size, cfg.in_channels, vb.pp("final_layer"))?;
        let pe_dim = cfg.hidden_size / cfg.num_heads;
        let pe_embedder = EmbedNd::new(pe_dim, cfg.theta, cfg.axes_dim.to_vec());

        Ok(Self {
            img_in,
            txt_in,
            time_in,
            double_stream_modulation_img,
            double_stream_modulation_txt,
            single_stream_modulation,
            pe_embedder,
            double_blocks,
            single_blocks,
            final_layer,
        })
    }

    pub fn forward_with_progress<F>(
        &self,
        img: &Tensor,
        img_ids: &Tensor,
        txt: &Tensor,
        txt_ids: &Tensor,
        timesteps: &Tensor,
        on_progress: F,
    ) -> Result<Tensor>
    where
        F: FnMut(&str, usize, usize),
    {
        let ctx = self.prepare_context(img_ids, txt, txt_ids)?;
        self.forward_prepared(img, &ctx, timesteps, on_progress)
    }

    /// Computes the parts of a forward pass that do not depend on the latent or
    /// the timestep (RoPE table and `txt_in` projection). Build once per
    /// generation and reuse across all denoise steps.
    pub fn prepare_context(
        &self,
        img_ids: &Tensor,
        txt: &Tensor,
        txt_ids: &Tensor,
    ) -> Result<KleinContext> {
        if txt.rank() != 3 {
            candle::bail!("unexpected shape for txt {:?}", txt.shape())
        }
        let pe = Tensor::cat(&[txt_ids, img_ids], 1)?.apply(&self.pe_embedder)?;
        let txt = txt.apply(&self.txt_in)?;
        Ok(KleinContext { pe, txt })
    }

    pub fn forward_prepared<F>(
        &self,
        img: &Tensor,
        ctx: &KleinContext,
        timesteps: &Tensor,
        mut on_progress: F,
    ) -> Result<Tensor>
    where
        F: FnMut(&str, usize, usize),
    {
        if img.rank() != 3 {
            candle::bail!("unexpected shape for img {:?}", img.shape())
        }
        let dtype = img.dtype();
        let pe = &ctx.pe;
        let mut txt = ctx.txt.clone();
        let mut img = img.apply(&self.img_in)?;

        let vec_ = timestep_embedding(timesteps, 256, dtype)?.apply(&self.time_in)?;
        let double_mod_img = self.double_stream_modulation_img.forward(&vec_)?;
        let double_mod_txt = self.double_stream_modulation_txt.forward(&vec_)?;
        let single_mod = self.single_stream_modulation.forward(&vec_)?;

        let double_len = self.double_blocks.len();
        let single_len = self.single_blocks.len();
        let total_blocks = double_len + single_len;
        on_progress("embed", 0, total_blocks);

        for (idx, block) in self.double_blocks.iter().enumerate() {
            (img, txt) = block.forward(&img, &txt, &double_mod_img, &double_mod_txt, pe)?;
            on_progress("double", idx + 1, double_len);
        }

        let txt_len = txt.dim(1)?;
        let mut hidden = Tensor::cat(&[&txt, &img], 1)?;
        for (idx, block) in self.single_blocks.iter().enumerate() {
            hidden = block.forward(&hidden, &single_mod, pe)?;
            on_progress("single", idx + 1, single_len);
        }

        on_progress("final", total_blocks, total_blocks);
        let img = hidden.i((.., txt_len..))?;
        self.final_layer.forward(&img, &vec_)
    }
}

/// Generates packed noise `[1, (H/16)*(W/16), 128]` and 4D RoPE `img_ids` `[1, (H/16)*(W/16), 4]`.
pub fn prepare_latents(height: usize, width: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let lh = 2 * (height / 16);
    let lw = 2 * (width / 16);
    let ph = lh / 2;
    let pw = lw / 2;
    let img_seq_len = ph * pw;

    let noise = Tensor::randn(0f32, 1f32, (1, 128, ph, pw), dev)?;
    let latents = noise
        .reshape((1, 128, img_seq_len))?
        .permute((0, 2, 1))?
        .contiguous()?;

    let mut ids = Vec::with_capacity(img_seq_len * 4);
    for h in 0..ph {
        for w in 0..pw {
            ids.push(0f32);
            ids.push(h as f32);
            ids.push(w as f32);
            ids.push(0f32);
        }
    }
    let img_ids = Tensor::from_vec(ids, (1, img_seq_len, 4), dev)?;
    Ok((latents, img_ids))
}

/// Generates 4D text RoPE coordinates `(T=0, H=0, W=0, L=0..seq_len)` with shape `[1, seq_len, 4]`.
pub fn prepare_txt_ids(seq_len: usize, dev: &Device) -> Result<Tensor> {
    let mut ids = Vec::with_capacity(seq_len * 4);
    for l in 0..seq_len {
        ids.push(0f32);
        ids.push(0f32);
        ids.push(0f32);
        ids.push(l as f32);
    }
    Tensor::from_vec(ids, (1, seq_len, 4), dev)
}

pub fn compute_empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    let a1 = 8.738_095_24e-5;
    let b1 = 1.898_333_33;
    let a2 = 0.000_169_27;
    let b2 = 0.456_666_66;
    let s = image_seq_len as f64;
    if image_seq_len > 4300 {
        return a2 * s + b2;
    }
    let m_200 = a2 * s + b2;
    let m_10 = a1 * s + b1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * (num_steps as f64) + b
}

pub fn get_schedule(num_steps: usize, image_seq_len: usize) -> Vec<f64> {
    let steps = num_steps.max(1);
    let mu = compute_empirical_mu(image_seq_len, steps);
    let exp_mu = mu.exp();
    let mut sigmas = Vec::with_capacity(steps + 1);
    let sigma_min = 1.0 / steps as f64;
    for i in 0..steps {
        let s = if steps == 1 {
            1.0
        } else {
            1.0 - (i as f64) * (1.0 - sigma_min) / ((steps - 1) as f64)
        };
        let shifted = exp_mu / (exp_mu + (1.0 / s - 1.0));
        sigmas.push(shifted);
    }
    sigmas.push(0.0);
    sigmas
}

pub fn unpack_latents(packed: &Tensor, height: usize, width: usize) -> Result<Tensor> {
    let ph = height / 16;
    let pw = width / 16;
    let b = packed.dim(0)?;
    packed
        .reshape((b, ph, pw, 128))?
        .permute((0, 3, 1, 2))?
        .contiguous()
}

pub fn unpatchify_latents(x: &Tensor) -> Result<Tensor> {
    let (b, c, ph, pw) = x.dims4()?;
    if c % 4 != 0 {
        candle::bail!("expected latent channels divisible by 4, got {c}");
    }
    x.reshape((b, c / 4, 2, 2, ph, pw))?
        .permute((0, 1, 4, 2, 5, 3))?
        .contiguous()?
        .reshape((b, c / 4, ph * 2, pw * 2))
}

/// Decoder-only 32-channel AutoencoderKLFlux2 (`flux2-vae.safetensors`).
#[derive(Debug)]
pub struct AutoEncoderFlux2 {
    bn_mean: Tensor,
    bn_std: Tensor,
    post_quant_conv: Conv2d,
    conv_in: Conv2d,
    mid_block: UNetMidBlock2D,
    up_blocks: Vec<UpDecoderBlock2D>,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
}

impl AutoEncoderFlux2 {
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let bn_mean = vb
            .get(128, "bn.running_mean")?
            .to_dtype(DType::F32)?
            .reshape((1, 128, 1, 1))?;
        let bn_var = vb.get(128, "bn.running_var")?.to_dtype(DType::F32)?;
        let bn_std = (bn_var + 1e-4)?.sqrt()?.reshape((1, 128, 1, 1))?;

        let post_quant_conv = candle_nn::conv2d(
            32,
            32,
            1,
            Conv2dConfig::default(),
            vb.pp("post_quant_conv"),
        )?;

        let dec = vb.pp("decoder");
        let pad1 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = candle_nn::conv2d(32, 512, 3, pad1, dec.pp("conv_in"))?;
        let mid_cfg = UNetMidBlock2DConfig {
            num_layers: 1,
            resnet_eps: 1e-6,
            resnet_groups: Some(32),
            attn_num_head_channels: None,
            output_scale_factor: 1.0,
        };
        let mid_block = UNetMidBlock2D::new(dec.pp("mid_block"), 512, None, mid_cfg)?;

        let block_out_channels = [128usize, 256, 512, 512];
        let rev_channels: Vec<usize> = block_out_channels.iter().copied().rev().collect();
        let mut up_blocks = Vec::with_capacity(rev_channels.len());
        let vs_up = dec.pp("up_blocks");
        for index in 0..rev_channels.len() {
            let out_ch = rev_channels[index];
            let in_ch = if index > 0 {
                rev_channels[index - 1]
            } else {
                rev_channels[0]
            };
            let is_final = index + 1 == rev_channels.len();
            let cfg = UpDecoderBlock2DConfig {
                num_layers: 3,
                resnet_eps: 1e-6,
                resnet_groups: 32,
                output_scale_factor: 1.0,
                add_upsample: !is_final,
            };
            up_blocks.push(UpDecoderBlock2D::new(
                vs_up.pp(index.to_string()),
                in_ch,
                out_ch,
                cfg,
            )?);
        }

        let conv_norm_out = candle_nn::group_norm(32, 128, 1e-6, dec.pp("conv_norm_out"))?;
        let conv_out = candle_nn::conv2d(128, 3, 3, pad1, dec.pp("conv_out"))?;

        Ok(Self {
            bn_mean,
            bn_std,
            post_quant_conv,
            conv_in,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }

    pub fn denorm_and_unpatchify(
        &self,
        packed: &Tensor,
        height: usize,
        width: usize,
    ) -> Result<Tensor> {
        let unpacked = unpack_latents(packed, height, width)?;
        let denormed = unpacked
            .broadcast_mul(&self.bn_std)?
            .broadcast_add(&self.bn_mean)?;
        unpatchify_latents(&denormed)
    }

    pub fn decode_packed(&self, packed: &Tensor, height: usize, width: usize) -> Result<Tensor> {
        let z = self.denorm_and_unpatchify(packed, height, width)?;
        self.decode(&z)
    }

    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let z = self.post_quant_conv.forward(z)?;
        let mut xs = self.mid_block.forward(&self.conv_in.forward(&z)?, None)?;
        for up_block in &self.up_blocks {
            xs = up_block.forward(&xs)?;
        }
        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = candle_nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}
