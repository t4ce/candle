use candle::{
    quantized::{repack, GgmlDType, QMatMul, QTensor},
    DType, Device, Module, Result, Tensor,
};
use candle_nn::{Conv2dConfig, VarBuilder};
use std::time::Instant;

fn make_q8_matmul(n: usize, k: usize, dev: &Device) -> Result<QMatMul> {
    let vals: Vec<f32> = (0..n * k)
        .map(|i| ((i % 251) as f32 - 125.0) * 0.004)
        .collect();
    let t = Tensor::from_vec(vals, (n, k), dev)?;
    let qt = QTensor::quantize(&t, GgmlDType::Q8_0)?;
    QMatMul::from_qtensor(qt)
}

fn time_op<F: FnMut() -> Result<Tensor>>(warmup: usize, iters: usize, mut f: F) -> Result<f64> {
    for _ in 0..warmup {
        let _ = f()?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let out = f()?;
        std::hint::black_box(out);
    }
    Ok(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64)
}

#[test]
#[ignore]
fn profile_flux_klein_4b_stages() -> Result<()> {
    let dev = Device::Cpu;
    let threads = candle::utils::get_num_threads();
    eprintln!("=== FLUX.2 [klein] 4B CPU Profile (threads={threads}) ===");

    // 1. Key Q8_0 projections at 512x512 (M_img=1024, M_txt=512, M_joint=1536)
    let x_img_in = Tensor::randn(0f32, 1f32, (1, 1024, 128), &dev)?;
    let w_img_in = make_q8_matmul(3072, 128, &dev)?;

    let x_joint_3072 = Tensor::randn(0f32, 1f32, (1, 1536, 3072), &dev)?;
    let w_single_lin1 = make_q8_matmul(27648, 3072, &dev)?;

    let x_joint_12288 = Tensor::randn(0f32, 1f32, (1, 1536, 12288), &dev)?;
    let w_single_lin2 = make_q8_matmul(3072, 12288, &dev)?;

    let x_img_3072 = Tensor::randn(0f32, 1f32, (1, 1024, 3072), &dev)?;
    let w_double_qkv = make_q8_matmul(9216, 3072, &dev)?;
    let w_double_mlp1 = make_q8_matmul(18432, 3072, &dev)?;

    let x_mod = Tensor::randn(0f32, 1f32, (1, 3072), &dev)?;

    // Mode A: low_ram = true (repack_cache = false, what flux currently runs!)
    repack::set_x86_repack_cache_enabled(false);
    let ms_img_in_uncached = time_op(1, 3, || w_img_in.forward(&x_img_in))?;
    let ms_slin1_uncached = time_op(0, 2, || w_single_lin1.forward(&x_joint_3072))?;
    let ms_slin2_uncached = time_op(0, 2, || w_single_lin2.forward(&x_joint_12288))?;
    let ms_dqkv_uncached = time_op(0, 2, || w_double_qkv.forward(&x_img_3072))?;
    let ms_dmlp1_uncached = time_op(0, 2, || w_double_mlp1.forward(&x_img_3072))?;
    let ms_mod_uncached = time_op(0, 2, || w_double_mlp1.forward(&x_mod))?;

    // Mode B: repack_cache = true (after warmup populates cache)
    repack::set_x86_repack_cache_enabled(true);
    let ms_img_in_cached = time_op(1, 3, || w_img_in.forward(&x_img_in))?;
    let ms_slin1_cached = time_op(1, 3, || w_single_lin1.forward(&x_joint_3072))?;
    let ms_slin2_cached = time_op(1, 3, || w_single_lin2.forward(&x_joint_12288))?;
    let ms_dqkv_cached = time_op(1, 3, || w_double_qkv.forward(&x_img_3072))?;
    let ms_dmlp1_cached = time_op(1, 3, || w_double_mlp1.forward(&x_img_3072))?;
    let ms_mod_cached = time_op(1, 3, || w_double_mlp1.forward(&x_mod))?;

    eprintln!(
        "Q8_0 img_in      [1024,  128]x[ 3072,  128]: low_ram={ms_img_in_uncached:7.2} ms | cached={ms_img_in_cached:7.2} ms"
    );
    eprintln!(
        "Q8_0 single.lin1 [1536, 3072]x[27648, 3072]: low_ram={ms_slin1_uncached:7.2} ms | cached={ms_slin1_cached:7.2} ms (x20/step)"
    );
    eprintln!(
        "Q8_0 single.lin2 [1536,12288]x[ 3072,12288]: low_ram={ms_slin2_uncached:7.2} ms | cached={ms_slin2_cached:7.2} ms (x20/step)"
    );
    eprintln!(
        "Q8_0 double.qkv  [1024, 3072]x[ 9216, 3072]: low_ram={ms_dqkv_uncached:7.2} ms | cached={ms_dqkv_cached:7.2} ms"
    );
    eprintln!(
        "Q8_0 double.mlp1 [1024, 3072]x[18432, 3072]: low_ram={ms_dmlp1_uncached:7.2} ms | cached={ms_dmlp1_cached:7.2} ms"
    );
    eprintln!(
        "Q8_0 mod (M=1)   [   1, 3072]x[18432, 3072]: low_ram={ms_mod_uncached:7.2} ms | cached={ms_mod_cached:7.2} ms"
    );

    // 2. DiT Joint Attention (B=1, H=24, S=1536, D=128) - 25x per step!
    let q = Tensor::randn(0f32, 1f32, (24, 1536, 128), &dev)?;
    let k = Tensor::randn(0f32, 1f32, (24, 1536, 128), &dev)?;
    let v = Tensor::randn(0f32, 1f32, (24, 1536, 128), &dev)?;
    let scale = 1.0 / (128.0f64).sqrt();
    let ms_attn_512 = time_op(1, 3, || {
        let scores = (q.matmul(&k.t()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        probs.matmul(&v)
    })?;
    eprintln!("FP32 DiT Attention [24, 1536, 128] (512x512): {ms_attn_512:7.2} ms (x25/step)");

    // 3. Stage 4 VAE Representative Conv2d (128->128 3x3 @ 512x512, and 256->256 3x3 @ 256x256)
    let vb_zeros = VarBuilder::zeros(DType::F32, &dev);
    let pad1 = Conv2dConfig {
        padding: 1,
        ..Default::default()
    };
    let conv_256 = candle_nn::conv2d(256, 256, 3, pad1, vb_zeros.pp("c256"))?;
    let feat_256 = Tensor::randn(0f32, 1f32, (1, 256, 256, 256), &dev)?;
    let ms_vae_256 = time_op(1, 2, || conv_256.forward(&feat_256))?;

    let conv_128 = candle_nn::conv2d(128, 128, 3, pad1, vb_zeros.pp("c128"))?;
    let feat_128 = Tensor::randn(0f32, 1f32, (1, 128, 512, 512), &dev)?;
    let ms_vae_512 = time_op(1, 2, || conv_128.forward(&feat_128))?;
    eprintln!("FP32 VAE Conv2d 256->256 3x3 @ 256x256:       {ms_vae_256:7.2} ms (x6 in VAE)");
    eprintln!("FP32 VAE Conv2d 128->128 3x3 @ 512x512:       {ms_vae_512:7.2} ms (x6 in VAE)");

    // Estimate 1 full denoising step (5 double + 20 single) at 512x512:
    let step_q8_low_ram_s = (20.0 * (ms_slin1_uncached + ms_slin2_uncached)
        + 5.0 * 3.0 * (ms_dqkv_uncached + ms_dmlp1_uncached)
        + 3.0 * ms_mod_uncached
        + ms_img_in_uncached)
        / 1000.0;
    let step_q8_cached_s = (20.0 * (ms_slin1_cached + ms_slin2_cached)
        + 5.0 * 3.0 * (ms_dqkv_cached + ms_dmlp1_cached)
        + 3.0 * ms_mod_cached
        + ms_img_in_cached)
        / 1000.0;
    let step_attn_s = (25.0 * ms_attn_512) / 1000.0;
    eprintln!(
        "Est. 512x512 per-step: Q8_low_ram={step_q8_low_ram_s:.2}s | Q8_cached={step_q8_cached_s:.2}s | Attn={step_attn_s:.2}s"
    );
    Ok(())
}
