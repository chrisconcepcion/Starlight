from __future__ import annotations

import re

from tools.artifact.numeric import QuantFormat

RECIPE_TO_HF_SUFFIX: dict[str, tuple[str, ...]] = {
    "ffn_gate.weight": ("mlp.gate_proj.weight",),
    "ffn_up.weight": ("mlp.up_proj.weight",),
    "ffn_down.weight": ("mlp.down_proj.weight",),
    "attn_q.weight": ("self_attn.q_proj.weight",),
    "attn_k.weight": ("self_attn.k_proj.weight",),
    "attn_v.weight": ("self_attn.v_proj.weight",),
    "attn_output.weight": ("linear_attn.out_proj.weight", "self_attn.o_proj.weight"),
    "attn_qkv.weight": ("linear_attn.in_proj_qkv.weight",),
    "attn_gate.weight": ("linear_attn.in_proj_z.weight",),
    "token_embd.weight": ("model.embed_tokens.weight", "language_model.embed_tokens.weight"),
    "output.weight": ("lm_head.weight",),
}

_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def match_recipe(
    name: str, recipe: dict[str, QuantFormat]
) -> tuple[str, QuantFormat] | None:
    best: tuple[int, int, str, QuantFormat] | None = None
    for order, (key, fmt) in enumerate(recipe.items()):
        m = _LAYER_RE.match(key)
        if m:
            layer, suffix = int(m.group(1)), m.group(2)
            hf_suffixes = RECIPE_TO_HF_SUFFIX.get(suffix, (suffix,))
            for hf in hf_suffixes:
                if name.endswith(f".layers.{layer}.{hf}"):
                    if best is None or len(key) > best[0]:
                        best = (len(key), order, key, fmt)
            continue
        hf_suffixes = RECIPE_TO_HF_SUFFIX.get(key, (key,))
        cands = (key,) + hf_suffixes
        for hf in cands:
            if name == hf or name.endswith("." + hf) or name.endswith(hf):
                if best is None or len(key) > best[0]:
                    best = (len(key), order, key, fmt)
                break
    if best is None:
        return None
    return best[2], best[3]


def recipe_format_for(name: str, recipe: dict[str, QuantFormat]) -> QuantFormat | None:
    hit = match_recipe(name, recipe)
    return hit[1] if hit else None


def _test_map() -> None:

    class F:
        def __init__(self, n):
            self.name = n

    recipe = {
        "ffn_gate.weight": F("Q3"),
        "attn_q.weight": F("Q3"),
        "attn_v.weight": F("Q5"),
        "blk.64.ffn_gate.weight": F("Q4"),
    }
    hit = match_recipe(
        "model.language_model.layers.3.linear_attn.in_proj_qkv.weight", recipe
    )
    assert hit is None or hit[0] != "attn_q.weight", hit
    recipe["attn_qkv.weight"] = F("Q2")
    recipe["attn_gate.weight"] = F("Q2")
    hit = match_recipe(
        "model.language_model.layers.3.linear_attn.in_proj_qkv.weight", recipe
    )
    assert hit and hit[0] == "attn_qkv.weight", hit
    hit = match_recipe("model.language_model.layers.3.linear_attn.in_proj_z.weight", recipe)
    assert hit and hit[0] == "attn_gate.weight", hit
    hit = match_recipe("model.language_model.layers.9.mlp.gate_proj.weight", recipe)
    assert hit and hit[0] == "ffn_gate.weight", hit
    hit = match_recipe("model.language_model.layers.64.mlp.gate_proj.weight", recipe)
    assert hit and hit[0] == "blk.64.ffn_gate.weight", hit
    assert match_recipe("model.language_model.layers.0.input_layernorm.weight", recipe) is None
    print("iq3_recipe_map: name-translation self-check OK")


if __name__ == "__main__":
    _test_map()
