"""Standalone HuggingFace / PyTorch speculative decoding engine adapter for `UniSpecSession`.

Demonstrates Pillar 4 (Engine-Agnostic Portability): drives the exact same `UniSpecSession`
object inside pure PyTorch + HuggingFace `transformers` with ZERO `vLLM` imports!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from unispec.session import ProposalResult, UniSpecSession


@dataclass
class HFSpecResult:
    prompt_len: int
    generated_token_ids: list[int]
    total_steps: int
    total_accepted_drafts: int
    mean_tau: float
    tier1_picks: int
    tier2_picks: int


class UniSpecHFRunner:
    """Thin (<100-line) HuggingFace / PyTorch speculative verifier wrapping `UniSpecSession`."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        session: UniSpecSession,
        *,
        model_id: str = "hf_target",
        ckpt_path: str | Path | None = None,
        anchor_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.session = session
        self.use_cache = bool(use_cache)
        self.device = next(model.parameters()).device
        lm_w = model.get_output_embeddings().weight
        self.mount_info = self.session.mount(
            tokenizer,
            lm_w,
            vocab_size=int(lm_w.shape[0]),
            hidden_size=int(lm_w.shape[1]),
            model_id=model_id,
            ckpt_path=ckpt_path,
            anchor_dir=anchor_dir,
        )

    @torch.inference_mode()
    def generate_greedy_speculative(
        self,
        prompt: str,
        *,
        req_id: str,
        max_new_tokens: int = 64,
        k_max: int = 4,
        tenant_id: int = 1,
        lora_id: int = 0,
        allow_tier1: bool = True,
        allow_tier2: bool = True,
        use_real_h: bool = True,
    ) -> HFSpecResult:
        """Exact lossless greedy speculative decoding over any HuggingFace CausalLM using `UniSpecSession`."""
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        seq = list(p_ids)
        gen: list[int] = []

        # Initial prefill pass
        inp = torch.tensor([seq], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, output_hidden_states=True, use_cache=False)
        h_prefill = out.hidden_states[-1][0]  # [L, d_T]
        bonus = int(out.logits[0, -1].argmax(dim=-1).item())
        seq.append(bonus)
        gen.append(bonus)
        self.session.observe_verified(
            req_id, seq, hidden_states=h_prefill, tenant_id=tenant_id, lora_id=lora_id, is_full_sequence=True
        )

        steps = 0
        total_acc = 0
        t1_picks = 0
        t2_picks = 0

        while len(gen) < max_new_tokens and (eos_id is None or gen[-1] != eos_id):
            prop: ProposalResult = self.session.propose(
                req_id,
                k_max=k_max,
                tenant_id=tenant_id,
                lora_id=lora_id,
                allow_tier1=allow_tier1,
                allow_tier2=allow_tier2,
                use_real_h=use_real_h,
            )
            drafts = prop.draft_token_ids[: min(k_max, max_new_tokens - len(gen))]
            if prop.source == "tier1":
                t1_picks += 1
            elif prop.source == "tier2":
                t2_picks += 1

            # Verify [seq + drafts] in ONE target forward pass!
            verify_seq = seq + drafts
            v_in = torch.tensor([verify_seq], dtype=torch.long, device=self.device)
            v_out = self.model(input_ids=v_in, output_hidden_states=True, use_cache=False)
            base_pos = len(seq) - 1
            v_logits = v_out.logits[0, base_pos : base_pos + len(drafts) + 1]  # [K+1, V]
            target_preds = v_logits.argmax(dim=-1).tolist()

            accepted = 0
            for j, d_tok in enumerate(drafts):
                if int(target_preds[j]) == int(d_tok):
                    accepted += 1
                else:
                    break
            bonus_tok = int(target_preds[accepted])
            new_verified = drafts[:accepted] + [bonus_tok]

            seq.extend(new_verified)
            gen.extend(new_verified)
            total_acc += accepted
            steps += 1

            # Feed exact verified full prefix + verified hidden states back to UniSpecSession for self-learning!
            h_verified = v_out.hidden_states[-1][0, : len(seq) - 1]
            self.session.observe_verified(
                req_id,
                seq,
                hidden_states=h_verified,
                tenant_id=tenant_id,
                lora_id=lora_id,
                is_full_sequence=True,
            )
            if eos_id is not None and eos_id in new_verified:
                cut = new_verified.index(eos_id) + 1
                gen = gen[: len(gen) - (len(new_verified) - cut)]
                break

        self.session.finish_request(req_id, tenant_id=tenant_id, lora_id=lora_id)
        mean_tau = float(len(gen)) / float(max(1, steps + 1))
        return HFSpecResult(
            prompt_len=len(p_ids),
            generated_token_ids=gen,
            total_steps=steps,
            total_accepted_drafts=total_acc,
            mean_tau=mean_tau,
            tier1_picks=t1_picks,
            tier2_picks=t2_picks,
        )
