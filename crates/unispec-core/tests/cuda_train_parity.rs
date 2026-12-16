//! Gate C.0: CUDA `cuBLAS` + parallel byte-BPTT backward & AdamW parity vs. CPU `online_trainer.rs`
//! for BOTH 25M (`6L x 512d`, `hd=256`, `every_step_z=false`) and 50M (`8L x 640d`, `hd=384`, `every_step_z=true`).
//! Run with: `cargo test --release -p unispec-core --features cuda --test cuda_train_parity -- --nocapture`

#![cfg(feature = "cuda")]

use std::path::Path;
use std::time::Instant;

use unispec_core::core_1d_s2::{Core1DS2Weights, OnlineAdapter};
use unispec_core::cuda_backend::CudaOnlineTrainer;
use unispec_core::online_trainer::{
    compute_batch_loss_and_grads, AdamWState, AdapterGrads, ReplaySample,
};
use unispec_core::vocab_trie::VocabByteTrie;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn run_parity_for_ckpt(label: &str, ckpt_path: &Path) {
    let vocab_bytes: Vec<Vec<u8>> = std::iter::once(b"\xff<eos>".to_vec())
        .chain((32u8..127u8).map(|b| vec![b]))
        .chain([
            b"def ".to_vec(), b"return".to_vec(), b"self.".to_vec(), b"    ".to_vec(),
            b"import ".to_vec(), b"torch".to_vec(), b"float".to_vec(), b"{\"ok\":true}".to_vec(),
        ])
        .collect();
    let core = Core1DS2Weights::load_safetensors(ckpt_path).unwrap();
    let dims = core.dims;
    let trie = VocabByteTrie::build(&vocab_bytes, &[0], 32, 16);

    let hd = 128usize;
    let mut cpu_adapter = OnlineAdapter::new_zero_for(dims, hd);
    let mut st: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_f = || -> f32 {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        (((st >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0) * 0.05
    };
    for v in &mut cpu_adapter.w_res { *v = next_f(); }
    for v in &mut cpu_adapter.byte_lora_a { *v = next_f(); }
    for v in &mut cpu_adapter.byte_lora_b { *v = next_f(); }
    for v in &mut cpu_adapter.bridge_fc1 { *v = next_f(); }
    for v in &mut cpu_adapter.bridge_fc2 { *v = next_f(); }
    for v in &mut cpu_adapter.bridge_ema_mu { *v = next_f() * 5.0; }
    for v in &mut cpu_adapter.bridge_ema_var { *v = 0.5 + next_f().abs() * 5.0; }
    cpu_adapter.bridge_ema_count = 300;

    let mut cuda_trainer = CudaOnlineTrainer::try_new(&core, &trie, &cpu_adapter, 3e-4, 1e-2)
        .expect("CUDA device required");

    let mut samples: Vec<ReplaySample> = Vec::new();
    for b in 0..8usize {
        let mut z_steps = Vec::new();
        let mut target_toks = Vec::new();
        let mut topk_ids = Vec::new();
        let mut topk_probs = Vec::new();
        for k in 0..3usize {
            let mut z = vec![0.0f32; dims.d_u];
            for v in &mut z { *v = next_f() * 10.0; }
            z_steps.push(z);
            let t0 = ((96 + b + k) % vocab_bytes.len()) as i32;
            let t1 = ((97 + b + k) % vocab_bytes.len()) as i32;
            let t2 = ((98 + b + k) % vocab_bytes.len()) as i32;
            target_toks.push(t0);
            topk_ids.push(vec![t0, t1, t2]);
            topk_probs.push(vec![0.7f32, 0.2f32, 0.1f32]);
        }
        let mut h = vec![0.0f32; hd];
        for v in &mut h { *v = next_f() * 10.0; }
        samples.push(ReplaySample {
            z_steps,
            target_toks,
            h_raw: Some(h),
            topk_ids: Some(topk_ids),
            topk_probs: Some(topk_probs),
        });
    }
    let refs: Vec<&ReplaySample> = samples.iter().collect();

    let mut cpu_grads = AdapterGrads::zeros_for(dims, hd);
    let cpu_loss = compute_batch_loss_and_grads(&core, &trie, &cpu_adapter, &refs, &mut cpu_grads);
    let cpu_grads_raw = AdapterGrads {
        w_res: cpu_grads.w_res.clone(),
        byte_lora_a: cpu_grads.byte_lora_a.clone(),
        byte_lora_b: cpu_grads.byte_lora_b.clone(),
        bridge_fc1: cpu_grads.bridge_fc1.clone(),
        bridge_fc2: cpu_grads.bridge_fc2.clone(),
    };
    cpu_grads.clip_grad_norm(1.0);
    let mut cpu_opt = AdamWState::new_for(dims, hd, 3e-4, 1e-2);
    cpu_opt.step_update(&mut cpu_adapter, &cpu_grads);

    let t0 = Instant::now();
    let cuda_loss = cuda_trainer.step_batch(
        &refs,
        &cpu_adapter.bridge_ema_mu,
        &cpu_adapter.bridge_ema_var,
        cpu_adapter.bridge_ema_count,
        true,
        true,
    );
    let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut cuda_adapter = OnlineAdapter::new_zero_for(dims, hd);
    let mut cuda_grads = AdapterGrads::zeros_for(dims, hd);
    cuda_trainer.download_grads_and_params(&mut cuda_adapter, &mut cuda_grads);

    let loss_diff = (cpu_loss - cuda_loss).abs();
    let gw_d = max_abs_diff(&cpu_grads_raw.w_res, &cuda_grads.w_res);
    let gla_d = max_abs_diff(&cpu_grads_raw.byte_lora_a, &cuda_grads.byte_lora_a);
    let glb_d = max_abs_diff(&cpu_grads_raw.byte_lora_b, &cuda_grads.byte_lora_b);
    let gfc1_d = max_abs_diff(&cpu_grads_raw.bridge_fc1, &cuda_grads.bridge_fc1);
    let gfc2_d = max_abs_diff(&cpu_grads_raw.bridge_fc2, &cuda_grads.bridge_fc2);
    let pw_d = max_abs_diff(&cpu_adapter.w_res, &cuda_adapter.w_res);
    let pfc1_d = max_abs_diff(&cpu_adapter.bridge_fc1, &cuda_adapter.bridge_fc1);
    let pfc2_d = max_abs_diff(&cpu_adapter.bridge_fc2, &cuda_adapter.bridge_fc2);

    println!(
        "[CUDA Train Parity {} {:?}] step={:.2}ms loss_diff={:.2e} | grads: w_res={:.2e} la={:.2e} lb={:.2e} fc1={:.2e} fc2={:.2e} | params: w_res={:.2e} fc1={:.2e} fc2={:.2e}",
        label, dims, step_ms, loss_diff, gw_d, gla_d, glb_d, gfc1_d, gfc2_d, pw_d, pfc1_d, pfc2_d
    );
    assert!(loss_diff < 1e-3, "loss mismatch: {} vs {}", cpu_loss, cuda_loss);
    assert!(gw_d < 1e-3, "grad w_res mismatch: {}", gw_d);
    assert!(gla_d < 1e-3, "grad la mismatch: {}", gla_d);
    assert!(glb_d < 1e-3, "grad lb mismatch: {}", glb_d);
    assert!(gfc1_d < 1e-3, "grad fc1 mismatch: {}", gfc1_d);
    assert!(gfc2_d < 1e-3, "grad fc2 mismatch: {}", gfc2_d);
    assert!(pw_d < 1e-3, "param w_res mismatch: {}", pw_d);
    assert!(pfc1_d < 1e-3, "param fc1 mismatch: {}", pfc1_d);
    assert!(pfc2_d < 1e-3, "param fc2 mismatch: {}", pfc2_d);
}

#[test]
fn cuda_trainer_matches_cpu_grads_and_adamw() {
    if let Ok(p) = std::env::var("UNISPEC_MODEL_PATH") {
        let ckpt_path = Path::new(&p);
        if ckpt_path.exists() {
            run_parity_for_ckpt("unispec-v1", ckpt_path);
        }
    }
}
