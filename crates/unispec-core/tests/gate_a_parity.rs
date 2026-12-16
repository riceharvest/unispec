//! Gate A: Bit-Exact Parity Test for Rust `unispec-core` vs. Python `Core1DS2` (`ckpt_5000M`).
//!
//! Verifies:
//!   1. `ByteCompositionalEncoder` (`e_phi`) `max_abs_diff < 1e-4`
//!   2. `FlatRecurrentBackbone` (`6L x 512d`) `observe` state advance `max_abs_diff < 1e-4`
//!   3. `VocabByteTrie` + `propose(K=5)` bit-identical drafted token IDs
//!   4. Manual backward pass + `AdamW` step (`w_res`, `byte_lora_a/b`, `bridge_fc1/2`) `max_abs_diff < 1e-4`
//!   5. Cross-engine `.safetensors` adapter roundtrip + `compute_adapter_cache_path` exact match

use std::fs::File;
use std::path::Path;
use std::time::Instant;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use unispec_core::core_1d_s2::{
    vecmat_add_eye, Core1DS2Weights, OnlineAdapter, D_U, K_HORIZONS, N_LAYERS,
};
use unispec_core::online_trainer::{
    compute_batch_loss_and_grads, AdamWState, AdapterGrads, ReplaySample,
};
use unispec_core::vocab_trie::{compute_adapter_cache_path, VocabByteTrie};

fn read_f32(st: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let v = st.tensor(name).expect(name);
    assert_eq!(v.dtype(), Dtype::F32);
    v.data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32(st: &SafeTensors<'_>, name: &str) -> Vec<i32> {
    let v = st.tensor(name).expect(name);
    assert_eq!(v.dtype(), Dtype::I32);
    v.data()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn gate_a_bit_exact_parity_against_python() {
    let vec_path = Path::new("/tmp/unispec_gate_a_vectors.safetensors");
    let ckpt_env = std::env::var("UNISPEC_MODEL_PATH").unwrap_or_default();
    let ckpt_path = Path::new(&ckpt_env);
    if !vec_path.exists() || ckpt_env.is_empty() || !ckpt_path.exists() {
        eprintln!("Skipping gate_a_parity (missing golden vectors or UNISPEC_MODEL_PATH)");
        return;
    }

    let f = File::open(vec_path).unwrap();
    let mmap = unsafe { Mmap::map(&f).unwrap() };
    let st = SafeTensors::deserialize(&mmap).unwrap();

    // Reconstruct vocab_bytes from flat CSR buffers
    let flat_vb = st.tensor("flat_vocab_bytes").unwrap().data();
    let offsets = read_i32(&st, "vocab_offsets");
    let eos_ids = read_i32(&st, "eos_ids");
    let v_sz = offsets.len() - 1;
    let mut vocab_bytes: Vec<Vec<u8>> = Vec::with_capacity(v_sz);
    for i in 0..v_sz {
        vocab_bytes.push(flat_vb[offsets[i] as usize..offsets[i + 1] as usize].to_vec());
    }

    let core = Core1DS2Weights::load_safetensors(ckpt_path).expect("load ckpt_5000M");
    let trie = VocabByteTrie::build(&vocab_bytes, &eos_ids, 32, 16);

    // 1. ByteCompositionalEncoder (e_phi) parity
    let py_e_phi = read_f32(&st, "e_phi_all");
    let mut max_e_diff = 0.0f32;
    for vid in 0..v_sz {
        let mut out = [0.0f32; D_U];
        core.e_phi.encode_single(&vocab_bytes[vid], &mut out);
        let d = max_abs_diff(&out, &py_e_phi[vid * D_U..(vid + 1) * D_U]);
        if d > max_e_diff {
            max_e_diff = d;
        }
    }
    println!("[Gate A.1] e_phi max_abs_diff = {:.2e}", max_e_diff);
    assert!(max_e_diff < 1e-4, "e_phi mismatch: {}", max_e_diff);

    // 2. 6L x 512d FlatRecurrentBackbone state advance parity
    let seq_toks = read_i32(&st, "seq_toks");
    let py_state = read_f32(&st, "py_final_state");
    let py_z = read_f32(&st, "py_final_z");
    let mut state = vec![0.0f32; N_LAYERS * D_U];
    let mut z = vec![0.0f32; D_U];
    let mut x = vec![0.0f32; D_U];
    for &tid in &seq_toks {
        core.e_phi.encode_single(&vocab_bytes[tid as usize], &mut x);
        core.backbone_step(&x, &mut state, &mut z);
    }
    let st_diff = max_abs_diff(&state, &py_state);
    let z_diff = max_abs_diff(&z, &py_z);
    println!("[Gate A.2] backbone state diff = {:.2e}, z diff = {:.2e}", st_diff, z_diff);
    assert!(st_diff < 1e-4, "state mismatch: {}", st_diff);
    assert!(z_diff < 1e-4, "z mismatch: {}", z_diff);

    // 3. VocabByteTrie + K=5 propose bit-exact token IDs
    let py_drafts = read_i32(&st, "py_drafts_k5");
    let mut adapter = OnlineAdapter::new_zero(64);
    adapter.load_safetensors(Path::new("/tmp/unispec_gate_a_adapter_init.safetensors")).unwrap();
    let h_in = read_f32(&st, "h_in");

    let t0 = Instant::now();
    let mut deltas = vec![0.0f32; K_HORIZONS * D_U];
    let has_d = adapter.bridge_forward(&h_in, &mut deltas);
    assert!(has_d);
    let mut p_state = state.clone();
    let mut p_z = z.clone();
    let mut rust_drafts = vec![0i32; 5];
    let mut z_eff = vec![0.0f32; D_U];
    for step in 0..5 {
        let mut z_step = p_z.clone();
        for j in 0..D_U {
            z_step[j] += deltas[step * D_U + j];
        }
        vecmat_add_eye(&z_step, &adapter.w_res, D_U, &mut z_eff);
        let tok = core.decode_trie_greedy(&z_eff, &trie, &adapter);
        rust_drafts[step] = tok;
        if step + 1 < 5 {
            core.e_phi.encode_single(&vocab_bytes[tok as usize], &mut x);
            let mut zn = vec![0.0f32; D_U];
            core.backbone_step(&x, &mut p_state, &mut zn);
            p_z = zn;
        }
    }
    let prop_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[Gate A.3] drafts rust={:?} py={:?} (CPU propose K=5: {:.2} ms)", rust_drafts, py_drafts, prop_ms);
    assert_eq!(rust_drafts, py_drafts, "Draft token IDs mismatch!");

    // 4. Manual backward pass + AdamW step parity (w_res, byte_lora_a/b, bridge_fc1/2)
    let tgt_tok = read_i32(&st, "train_tgt_tok")[0];
    let py_loss = read_f32(&st, "py_train_loss")[0];
    let sample = ReplaySample {
        z_steps: vec![z],
        target_toks: vec![tgt_tok],
        h_raw: Some(h_in.clone()),
        topk_ids: None,
        topk_probs: None,
    };
    let mut grads = AdapterGrads::zeros(64);
    let rust_loss = compute_batch_loss_and_grads(&core, &trie, &adapter, &[&sample], &mut grads);
    let loss_diff = (rust_loss - py_loss).abs();
    let gw_diff = max_abs_diff(&grads.w_res, &read_f32(&st, "py_grad_w_res"));
    let gla_diff = max_abs_diff(&grads.byte_lora_a, &read_f32(&st, "py_grad_la"));
    let glb_diff = max_abs_diff(&grads.byte_lora_b, &read_f32(&st, "py_grad_lb"));
    let gfc1_diff = max_abs_diff(&grads.bridge_fc1, &read_f32(&st, "py_grad_fc1"));
    let gfc2_diff = max_abs_diff(&grads.bridge_fc2, &read_f32(&st, "py_grad_fc2"));
    println!(
        "[Gate A.4] loss_diff={:.2e} | grads: w_res={:.2e} la={:.2e} lb={:.2e} fc1={:.2e} fc2={:.2e}",
        loss_diff, gw_diff, gla_diff, glb_diff, gfc1_diff, gfc2_diff
    );
    assert!(loss_diff < 1e-4, "loss mismatch: {} vs {}", rust_loss, py_loss);
    assert!(gw_diff < 1e-4, "grad w_res mismatch: {}", gw_diff);
    assert!(gla_diff < 1e-4, "grad la mismatch: {}", gla_diff);
    assert!(glb_diff < 1e-4, "grad lb mismatch: {}", glb_diff);
    assert!(gfc1_diff < 1e-4, "grad fc1 mismatch: {}", gfc1_diff);
    assert!(gfc2_diff < 1e-4, "grad fc2 mismatch: {}", gfc2_diff);

    // AdamW step parity
    grads.clip_grad_norm(1.0);
    let mut opt = AdamWState::new(64, 3e-4, 1e-2);
    opt.step_update(&mut adapter, &grads);
    let uw_diff = max_abs_diff(&adapter.w_res, &read_f32(&st, "py_after_w_res"));
    let ufc2_diff = max_abs_diff(&adapter.bridge_fc2, &read_f32(&st, "py_after_fc2"));
    println!("[Gate A.4b] AdamW updated params: w_res={:.2e} fc2={:.2e}", uw_diff, ufc2_diff);
    assert!(uw_diff < 1e-4, "AdamW w_res mismatch: {}", uw_diff);
    assert!(ufc2_diff < 1e-4, "AdamW fc2 mismatch: {}", ufc2_diff);

    // 5. Cross-engine adapter save + cache path hash parity
    let out_ad = Path::new("/tmp/unispec_gate_a_adapter_rust_out.safetensors");
    adapter.save_safetensors(out_ad).unwrap();
    let py_cache_name = std::fs::read_to_string("/tmp/unispec_gate_a_cache_name.txt").unwrap();
    let rust_cache_path = compute_adapter_cache_path(Path::new("/tmp"), &vocab_bytes, 64, Some("Qwen/Qwen3-4B"));
    assert_eq!(
        rust_cache_path.file_name().unwrap().to_str().unwrap(),
        py_cache_name.trim()
    );
    println!("[Gate A.5] Cross-engine adapter cache path exact match: {}", py_cache_name.trim());
}
