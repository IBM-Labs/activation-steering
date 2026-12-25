import warnings

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from activation_steering import SteeringDataset, SteeringVector
from activation_steering.steering_vector import (
    _tokenize_batch,
    batched_get_hiddens,
    read_representations,
)
from activation_steering.utils import return_default_suffixes


VOCAB = {
    "<unk>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<pad>": 3,
    "user": 4,
    "hi": 5,
    "hello": 6,
    "world": 7,
    "very": 8,
    "long": 9,
    "prompt": 10,
    "text": 11,
    "here": 12,
    "yes": 13,
    "no": 14,
    "i": 15,
    "refuse": 16,
    "sure": 17,
    "ok": 18,
    "alpha": 19,
    "beta": 20,
    "gamma": 21,
    "delta": 22,
}


def make_tokenizer(
    *,
    add_bos_post_processor: bool = True,
    with_pad_token: bool = True,
    padding_side: str = "right",
) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    if add_bos_post_processor:
        backend.add_special_tokens(["<bos>", "<eos>", "<pad>", "<unk>"])
        backend.post_processor = TemplateProcessing(
            single="<bos> $A",
            special_tokens=[("<bos>", VOCAB["<bos>"])],
        )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>" if with_pad_token else None,
        padding_side=padding_side,
    )
    tokenizer.chat_template = (
        "{{ bos_token }}{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
    )
    return tokenizer


def make_model(arch: str):
    torch.manual_seed(0)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=len(VOCAB),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            pad_token_id=VOCAB["<pad>"],
            bos_token_id=VOCAB["<bos>"],
            eos_token_id=VOCAB["<eos>"],
        )
        return LlamaForCausalLM(cfg).eval()
    if arch == "qwen2":
        cfg = Qwen2Config(
            vocab_size=len(VOCAB),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=VOCAB["<pad>"],
            bos_token_id=VOCAB["<bos>"],
            eos_token_id=VOCAB["<eos>"],
        )
        return Qwen2ForCausalLM(cfg).eval()
    if arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=len(VOCAB),
            n_embd=32,
            n_inner=64,
            n_layer=2,
            n_head=4,
            n_positions=64,
            pad_token_id=VOCAB["<pad>"],
            bos_token_id=VOCAB["<bos>"],
            eos_token_id=VOCAB["<eos>"],
        )
        return GPT2LMHeadModel(cfg).eval()
    raise ValueError(f"Unknown arch: {arch}")


def _min_cosine(a: np.ndarray, b: np.ndarray) -> float:
    return min(
        float(np.dot(a[i], b[i]) / (np.linalg.norm(a[i]) * np.linalg.norm(b[i]) + 1e-12))
        for i in range(a.shape[0])
    )


def test_double_bos_prevented_for_chat_template_and_mixed_batches():
    tok = make_tokenizer(add_bos_post_processor=True, with_pad_token=True, padding_side="right")
    model = make_model("llama")

    ds_chat = SteeringDataset(
        tok,
        [("hi", "hello very long prompt text here")],
        suffixes=[("yes", "no i refuse")],
        use_chat_template=True,
    )
    pos_str = ds_chat.formatted_dataset[0].positive
    neg_str = ds_chat.formatted_dataset[0].negative
    assert pos_str.startswith(tok.bos_token)

    # Confirm the underlying tokenizer prepends a second BOS when add_special_tokens=True.
    raw_default = tok(pos_str, return_tensors="pt")["input_ids"]
    assert int((raw_default == tok.bos_token_id).sum()) == 2

    enc_chat = _tokenize_batch(tok, [pos_str, neg_str])
    for row in enc_chat["input_ids"]:
        assert int((row == tok.bos_token_id).sum()) == 1

    # Raw text (use_chat_template=False) keeps normal add_special_tokens=True BOS behavior.
    ds_raw = SteeringDataset(
        tok,
        [("hi", "hello world")],
        disable_suffixes=True,
        use_chat_template=False,
    )
    enc_raw = _tokenize_batch(
        tok, [ds_raw.formatted_dataset[0].positive, ds_raw.formatted_dataset[0].negative]
    )
    for row in enc_raw["input_ids"]:
        assert int((row == tok.bos_token_id).sum()) == 1

    # Mixed batch: one already starts with BOS, one does not.
    enc_mixed = _tokenize_batch(tok, [pos_str, ds_raw.formatted_dataset[0].negative])
    for row in enc_mixed["input_ids"]:
        assert int((row == tok.bos_token_id).sum()) == 1

    # Extracted hidden state matches single-BOS reference, not double-BOS.
    h_got = batched_get_hiddens(model, tok, [pos_str, neg_str], [0], batch_size=2, accumulate_last_x_tokens=1)
    with torch.no_grad():
        single_bos_ids = tok(pos_str, add_special_tokens=False, return_tensors="pt")
        ref_single = model(**single_bos_ids, output_hidden_states=True).hidden_states[1][0, -1, :].numpy()
        double_bos_ids = tok(pos_str, add_special_tokens=True, return_tensors="pt")
        ref_double = model(**double_bos_ids, output_hidden_states=True).hidden_states[1][0, -1, :].numpy()
    assert np.allclose(h_got[0][0], ref_single, atol=1e-5, rtol=1e-5)
    assert not np.allclose(h_got[0][0], ref_double, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("arch", ["llama", "qwen2", "gpt2"])
@pytest.mark.parametrize("padding_side", ["right", "left"])
@pytest.mark.parametrize("mode", [1, 2, "all"])
def test_batched_get_hiddens_matches_batch_size_one(arch: str, padding_side: str, mode):
    tok = make_tokenizer(add_bos_post_processor=True, with_pad_token=True, padding_side=padding_side)
    model = make_model(arch)
    inputs = [
        "hi yes",
        "hello very long prompt text here alpha beta gamma delta",
        "ok no",
        "hello very long prompt text here i refuse ok sure yes",
    ]
    h1 = batched_get_hiddens(model, tok, inputs, [0, 1], batch_size=1, accumulate_last_x_tokens=mode)
    h32 = batched_get_hiddens(model, tok, inputs, [0, 1], batch_size=32, accumulate_last_x_tokens=mode)

    for layer_id in [0, 1]:
        assert np.allclose(h1[layer_id], h32[layer_id], atol=1e-5, rtol=1e-5)
        assert _min_cosine(h1[layer_id], h32[layer_id]) > 0.999999


def test_pad_token_id_preserved_and_restored_on_error(monkeypatch):
    model = make_model("llama")

    # 1. Existing pad_token / pad_token_id must NOT be mutated.
    tok_with_pad = make_tokenizer(with_pad_token=True)
    assert tok_with_pad.pad_token == "<pad>"
    assert tok_with_pad.pad_token_id == VOCAB["<pad>"]
    ds = SteeringDataset(tok_with_pad, [("hi", "hello world")], disable_suffixes=True, use_chat_template=False)
    SteeringVector.train(model, tok_with_pad, ds, hidden_layer_ids=[0, 1], batch_size=2)
    assert tok_with_pad.pad_token == "<pad>"
    assert tok_with_pad.pad_token_id == VOCAB["<pad>"]

    # 2. Missing pad_token falls back to eos_token temporarily and is restored afterwards.
    tok_no_pad = make_tokenizer(with_pad_token=False)
    assert tok_no_pad.pad_token is None
    assert tok_no_pad.pad_token_id is None
    ds_no_pad = SteeringDataset(tok_no_pad, [("hi", "hello world")], disable_suffixes=True, use_chat_template=False)
    SteeringVector.train(model, tok_no_pad, ds_no_pad, hidden_layer_ids=[0, 1], batch_size=2)
    assert tok_no_pad.pad_token is None
    assert tok_no_pad.pad_token_id is None

    # 3. Still restored if read_representations raises.
    import activation_steering.steering_vector as sv_mod

    def _boom(*args, **kwargs):
        assert tok_no_pad.pad_token_id == tok_no_pad.eos_token_id
        raise RuntimeError("boom")

    monkeypatch.setattr(sv_mod, "read_representations", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        SteeringVector.train(model, tok_no_pad, ds_no_pad, hidden_layer_ids=[0], batch_size=2)
    assert tok_no_pad.pad_token is None
    assert tok_no_pad.pad_token_id is None


def test_pad_token_id_fallback_to_zero_when_no_eos():
    model = make_model("llama")
    backend = Tokenizer(WordLevel(vocab=VOCAB, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    assert tok.pad_token_id is None
    assert tok.eos_token_id is None

    ds = SteeringDataset(tok, [("hi", "hello world")], disable_suffixes=True, use_chat_template=False)
    SteeringVector.train(model, tok, ds, hidden_layer_ids=[0], batch_size=2)
    assert tok.pad_token is None
    assert tok.pad_token_id is None


def test_default_suffixes_recorded_and_empty_suffix_list_safe():
    tok = make_tokenizer(with_pad_token=True)
    defaults = return_default_suffixes()
    ds_default = SteeringDataset(tok, [("hi", "hello")], suffixes=None, disable_suffixes=False, use_chat_template=False)
    assert ds_default.suffixes == [(s, s) for s in defaults]
    assert len(ds_default.formatted_suffixes) == len(ds_default.formatted_dataset) == len(defaults)

    ds_empty = SteeringDataset(tok, [("hi", "hello")], suffixes=[], disable_suffixes=False, use_chat_template=False)
    assert ds_empty.suffixes is None
    assert len(ds_empty.formatted_dataset) == 1


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_suffix_only_asymmetric_multiple_and_empty_suffixes(padding_side: str):
    tok = make_tokenizer(add_bos_post_processor=True, with_pad_token=True, padding_side=padding_side)
    model = make_model("llama")

    suffix_pairs = [("yes", "no i refuse"), ("ok", "alpha beta gamma"), ("", "delta")]
    ds = SteeringDataset(
        tok,
        [("hi", "hello")],
        suffixes=suffix_pairs,
        use_chat_template=True,
    )
    strs = [s for p in ds.formatted_dataset for s in (p.positive, p.negative)]
    expected_suffixes = ["yes", "no i refuse", "ok", "alpha beta gamma", "", "delta"]

    # Ground truth: single-example forward pass slicing each example's true suffix (or last token if empty).
    refs = []
    for text, suf in zip(strs, expected_suffixes):
        enc = tok(text, add_special_tokens=False, return_tensors="pt")
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states[1][0]
        suf_ids = tok.encode(suf, add_special_tokens=False) if suf else []
        if suf_ids:
            refs.append(hs[-len(suf_ids):, :].mean(dim=0).numpy())
        else:
            refs.append(hs[-1, :].numpy())
    ref_arr = np.vstack(refs)

    # 1. Passing per-example formatted_suffixes (same path as SteeringVector.train)
    h_per_ex = batched_get_hiddens(
        model,
        tok,
        strs,
        [0],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
        suffixes=ds.formatted_suffixes,
    )
    assert np.allclose(h_per_ex[0], ref_arr, atol=1e-5, rtol=1e-5)

    # 2. Passing dataset.suffixes directly (legacy K < N*K shape)
    h_legacy = batched_get_hiddens(
        model,
        tok,
        strs,
        [0],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
        suffixes=ds.suffixes,
    )
    assert np.allclose(h_legacy[0], ref_arr, atol=1e-5, rtol=1e-5)

    # 3. String-list suffixes (not tuples) must slice the full suffix string, not its first char.
    ds_str = SteeringDataset(
        tok,
        [("hi", "hello world")],
        suffixes=["alpha beta", "gamma delta"],
        use_chat_template=False,
    )
    str_inputs = [s for p in ds_str.formatted_dataset for s in (p.positive, p.negative)]
    str_refs = []
    for text, suf in zip(str_inputs, ["alpha beta", "alpha beta", "gamma delta", "gamma delta"]):
        enc = tok(text, return_tensors="pt")
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states[1][0]
        suf_ids = tok.encode(suf, add_special_tokens=False)
        str_refs.append(hs[-len(suf_ids):, :].mean(dim=0).numpy())
    h_str = batched_get_hiddens(
        model,
        tok,
        str_inputs,
        [0],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
        suffixes=ds_str.suffixes,
    )
    assert np.allclose(h_str[0], np.vstack(str_refs), atol=1e-5, rtol=1e-5)

    # 4. SteeringVector.train end-to-end with suffix-only and asymmetric pairs.
    sv = SteeringVector.train(
        model,
        tok,
        ds,
        hidden_layer_ids=[0, 1],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
    )
    assert sv.directions[0].shape == (32,)
    assert np.all(np.isfinite(sv.directions[0]))

    # 5. read_representations with disable_suffixes dataset warns and falls back to last non-pad token.
    ds_disabled = SteeringDataset(tok, [("hi", "hello world")], disable_suffixes=True, use_chat_template=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h_disabled = batched_get_hiddens(
            model,
            tok,
            [ds_disabled.formatted_dataset[0].positive, ds_disabled.formatted_dataset[0].negative],
            [0],
            batch_size=2,
            accumulate_last_x_tokens="suffix-only",
            suffixes=None,
        )
    assert any("suffix-only" in str(w.message) for w in caught)
    h_last = batched_get_hiddens(
        model,
        tok,
        [ds_disabled.formatted_dataset[0].positive, ds_disabled.formatted_dataset[0].negative],
        [0],
        batch_size=1,
        accumulate_last_x_tokens=1,
    )
    assert np.allclose(h_disabled[0], h_last[0], atol=1e-5, rtol=1e-5)


def test_invalid_accumulate_last_x_tokens_raises():
    tok = make_tokenizer(with_pad_token=True)
    model = make_model("llama")
    with pytest.raises(ValueError):
        batched_get_hiddens(model, tok, ["hi", "hello"], [0], batch_size=2, accumulate_last_x_tokens=0)


def test_read_representations_direct_with_multi_pair_and_multi_suffix():
    tok = make_tokenizer(add_bos_post_processor=True, with_pad_token=True, padding_side="right")
    model = make_model("llama")
    ds = SteeringDataset(
        tok,
        [("hi", "hello"), ("ok", "hello very long prompt")],
        suffixes=[("yes", "no i refuse"), ("alpha", "beta gamma")],
        use_chat_template=True,
    )
    dirs_legacy, _ = read_representations(
        model,
        tok,
        ds.formatted_dataset,
        hidden_layer_ids=[0, 1],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
        suffixes=ds.suffixes,
    )
    dirs_per_ex, _ = read_representations(
        model,
        tok,
        ds.formatted_dataset,
        hidden_layer_ids=[0, 1],
        batch_size=32,
        accumulate_last_x_tokens="suffix-only",
        suffixes=ds.formatted_suffixes,
    )
    for layer_id in [0, 1]:
        assert np.allclose(dirs_legacy[layer_id], dirs_per_ex[layer_id], atol=1e-6, rtol=1e-6)
