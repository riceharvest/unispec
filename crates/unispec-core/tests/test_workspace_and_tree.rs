use std::fs;
use std::path::Path;

use unispec_core::runtime::NativeUniSpecRuntime;

#[test]
fn test_workspace_dir_prompt1_and_micro_tree() {
    let ckpt_str = match std::env::var("UNISPEC_MODEL_PATH") {
        Ok(p) => p,
        Err(_) => return,
    };
    let ckpt = Path::new(&ckpt_str);
    if !ckpt.exists() {
        return;
    }

    let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
    let extra: &[&[u8]] = &[
        b"pub ", b"fn ", b"get_", b"cloudrift_", b"hourly_", b"rate", b"(pod", b": &Pod)", b" -> f64",
        b"let ", b"const ", b"return ", b"\xff<eos>",
    ];
    for w in extra {
        vocab.push(w.to_vec());
    }
    let eos_id = (vocab.len() - 1) as i32;

    let mut rt = NativeUniSpecRuntime::mount(ckpt, &vocab, &[eos_id], 0, None, Some("ws-test"), 2, false)
        .expect("mount 50M");

    // 1. Workspace dir ingestion test: create a temp coding repo with private identifiers
    let tmp = std::env::temp_dir().join("unispec_ws_test_repo");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("src")).unwrap();
    fs::write(
        tmp.join("src/pricing.rs"),
        "pub fn get_cloudrift_hourly_rate(pod: &Pod) -> f64 { pod.rate_usd }\n",
    )
    .unwrap();

    let n_ingested = rt.ingest_workspace_dir(&tmp, 65_536);
    assert!(n_ingested > 5, "expected workspace tokens ingested, got {}", n_ingested);

    // Prompt #1 starts typing the private repo prefix (never seen in prompt before!)
    let prompt_toks = rt.trie.encode_greedy_vec(b"let x = pub fn get_", 64);
    rt.warmup_prompt(0, &prompt_toks);

    let mut drafts = [-1i32; 5];
    let k_eff = rt.propose(0, 5, &mut drafts);
    let expected = rt.trie.encode_greedy_vec(b"cloudrift_hourly_rate(pod: &Pod) -> f64", 5);
    println!("Workspace Prompt #1 drafts={:?} expected={:?}", &drafts[..k_eff], expected);
    assert_eq!(k_eff, 5, "expected full-5 workspace Tier-1 match on Prompt #1");
    assert_eq!(&drafts[..5], &expected[..5], "Prompt #1 must draft private repo identifier from workspace");

    // 2. Entropy-Triggered 1-Fork Micro-Tree test: total budget must never exceed k_max
    rt.enable_tier1 = false;
    rt.enable_shadow_cold = false;
    let td = rt.propose_tree(0, 4);
    let total_budget = td.k_primary + if td.has_fork { 1 } else { 0 };
    println!(
        "Micro-Tree draft: k_primary={} has_fork={} alt_tok0={} alt_ratio={:.3} total_budget={}",
        td.k_primary, td.has_fork, td.alt_tok0, td.alt_ratio, total_budget
    );
    assert!(total_budget <= 4 && total_budget >= 1);
    if td.has_fork {
        assert!(td.alt_ratio > 0.50);
        assert_ne!(td.alt_tok0, td.primary_ids[0]);
    }

    let _ = fs::remove_dir_all(&tmp);
}
