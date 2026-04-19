"""One-shot data prep for the Axolotl CP repro.

Downloads SmolLM2-135M tokenizer + weights (cached by HF), tokenizes a
fixed in-file corpus, and packs multiple docs per sequence with
position_ids that reset to 0 at each doc boundary (iclmax / NeMo-style).

Output: ./data/packed.pt
    input_ids     (N, seq_len)  int64
    position_ids  (N, seq_len)  int64 — resets to 0 at each new doc
    labels        (N, seq_len)  int64 — == input_ids (no doc-boundary masking;
                                        we rely on position_ids for attention)

Run once:
    uv run python prep_data.py
After that every repro.py invocation loads packed.pt offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SEQ_LEN = 1024
OUT_PATH = Path(__file__).resolve().parent / "data" / "packed.pt"

# 8 short documents. Packed 2-3 per sequence at seq_len=1024.
# Mixed topics so cross-doc contamination (the bug) is semantically obvious
# when it inflates loss — queries from a cooking doc shouldn't attend to
# keys from a math proof.
DOCS: list[str] = [
    (
        "Photosynthesis is the process by which green plants convert sunlight into "
        "chemical energy stored in glucose. Chlorophyll molecules in the thylakoid "
        "membranes absorb photons, driving the light-dependent reactions that split "
        "water and produce ATP and NADPH. The Calvin cycle then uses these products "
        "to fix atmospheric carbon dioxide into three-carbon sugars. Most plant "
        "biomass ultimately derives from atmospheric CO2 rather than soil nutrients, "
        "a fact first demonstrated by Jan Baptist van Helmont in the seventeenth "
        "century. Understanding photosynthesis is central to agriculture, climate "
        "science, and the quest for artificial energy capture systems. C4 plants "
        "such as maize and sugarcane use an additional carbon fixation step in "
        "mesophyll cells to concentrate CO2 before the Calvin cycle, which reduces "
        "photorespiratory losses in hot dry climates. CAM plants go further and "
        "temporally separate CO2 fixation from the light reactions, opening their "
        "stomata only at night to conserve water. Marine phytoplankton are "
        "collectively responsible for roughly half of the planet's primary "
        "productivity, forming the base of nearly every ocean food web."
    ),
    (
        "Risotto alla Milanese is a classic Lombardian rice dish distinguished by "
        "its golden saffron hue. Begin by toasting Carnaroli or Arborio rice in "
        "butter and finely minced shallots until translucent. Deglaze with dry "
        "white wine and stir until absorbed. Add warm beef or chicken stock one "
        "ladle at a time, stirring constantly to release starch and develop "
        "creaminess. About halfway through cooking, bloom saffron threads in a "
        "small portion of stock and add. Finish off the heat with cold butter and "
        "grated Parmigiano-Reggiano, beating vigorously to achieve the signature "
        "wave-like texture the Italians call all'onda. Traditional accompaniments "
        "include ossobuco braised veal shanks, whose marrow contributes both "
        "richness and the gremolata bright with lemon zest, parsley, and garlic. "
        "Modern variants substitute Vialone Nano for a looser consistency, or "
        "finish with bone marrow fat in the Milanese style before plating."
    ),
    (
        "The Riemann zeta function, defined for complex arguments with real part "
        "greater than one by the absolutely convergent series sum of 1 over n to "
        "the s, extends by analytic continuation to the entire complex plane "
        "except for a simple pole at s equals one. Its non-trivial zeros all lie "
        "in the critical strip between zero and one, and the Riemann Hypothesis "
        "conjectures they all lie on the line where the real part equals one "
        "half. This conjecture, if true, sharply constrains the distribution of "
        "prime numbers via the explicit formula relating zeta zeros to the prime "
        "counting function. It remains one of the seven Millennium Prize problems. "
        "Numerical verification has confirmed the first ten trillion non-trivial "
        "zeros all lie on the critical line, but this constitutes zero evidence "
        "toward a proof of the full conjecture. Deep connections to random matrix "
        "theory, specifically the Gaussian Unitary Ensemble, were discovered in "
        "a serendipitous tea-room conversation between Hugh Montgomery and Freeman "
        "Dyson at the Institute for Advanced Study in 1972."
    ),
    (
        "The Apollo 11 mission launched on July 16 1969 from the Kennedy Space "
        "Center atop a Saturn V rocket. Four days later the lunar module Eagle "
        "separated from the command module Columbia and descended to the Sea of "
        "Tranquility. Neil Armstrong took manual control in the final minutes to "
        "avoid a boulder field, landing with less than thirty seconds of fuel to "
        "spare. Approximately six hours later he stepped onto the lunar surface "
        "and broadcast the famous line about one small step. Buzz Aldrin joined "
        "him twenty minutes later. They collected roughly twenty one kilograms of "
        "lunar material before returning to rendezvous with Michael Collins. The "
        "samples they returned remain scientifically productive half a century "
        "later, with recent studies of volcanic glass beads establishing the "
        "Moon's interior as surprisingly water-rich. The Eagle's computer, a "
        "2 MHz Apollo Guidance Computer with 64 KB of rope memory, famously "
        "overloaded during descent and threw a 1202 alarm that flight controller "
        "Steve Bales correctly identified as non-fatal within seconds."
    ),
    (
        "In functional programming, a monad is a structure that combines a type "
        "constructor with two operations, commonly called return and bind, that "
        "together satisfy three laws: left identity, right identity, and "
        "associativity. Monads provide a uniform interface for sequencing "
        "computations that carry additional context, such as possible failure "
        "with Maybe, non-determinism with lists, or mutable state with the State "
        "monad. Haskell uses do-notation to make monadic code read imperatively "
        "while preserving referential transparency. The IO monad in particular "
        "is how Haskell manages side effects within a pure functional core. "
        "Philip Wadler's papers from the early 1990s popularized monads as a "
        "structuring technique after they arrived in computer science from "
        "category theory via Eugenio Moggi. More recent languages including "
        "Scala, F#, and Rust have adopted monadic idioms without necessarily "
        "adopting the name, seen most clearly in Rust's Option and Result types "
        "and the ubiquitous question-mark error-propagation operator."
    ),
    (
        "The Amazon rainforest spans roughly five and a half million square "
        "kilometers across nine South American countries, with Brazil containing "
        "about sixty percent of its area. It harbors an estimated ten percent of "
        "all species known to science, including jaguars, harpy eagles, and "
        "poison dart frogs. Indigenous peoples have inhabited the region for at "
        "least eleven thousand years. Recent deforestation for cattle ranching "
        "and soy cultivation has fragmented habitat and turned parts of the "
        "southeast from a carbon sink into a net carbon source. Conservation "
        "efforts increasingly focus on indigenous land rights as the most "
        "effective protection mechanism. The forest generates much of its own "
        "rainfall through evapotranspiration, with each water molecule cycling "
        "through the canopy roughly five to seven times before draining to the "
        "Atlantic. Scientists warn that beyond a twenty to twenty-five percent "
        "deforestation threshold, this hydrological pump could collapse and the "
        "biome could dry into a savanna within decades."
    ),
]


def pack(doc_ids: list[list[int]], seq_len: int, eos_id: int) -> torch.Tensor:
    """Greedy bin-pack docs (with EOS appended) into fixed-length sequences.

    Returns (input_ids, position_ids) both shape (num_packs, seq_len).
    position_ids reset to 0 at the start of each doc inside a pack.
    The trailing slot is padded with EOS and a continuing position id
    (pad tokens fold into the last doc for simplicity; they're a small
    tail and don't affect step-0 loss comparisons across configs).
    """
    packs_ids: list[list[int]] = []
    packs_pos: list[list[int]] = []
    cur_ids: list[int] = []
    cur_pos: list[int] = []
    for doc in doc_ids:
        tokens = doc + [eos_id]
        if len(cur_ids) + len(tokens) > seq_len and cur_ids:
            # close current pack, pad out to seq_len with EOS (attention
            # mask falls out of position_ids for the non-CP / cp=1 path
            # and cu_seqlens for the CP path, so padding with EOS is fine).
            pad_n = seq_len - len(cur_ids)
            last_pos = cur_pos[-1] if cur_pos else 0
            cur_ids.extend([eos_id] * pad_n)
            cur_pos.extend(range(last_pos + 1, last_pos + 1 + pad_n))
            packs_ids.append(cur_ids)
            packs_pos.append(cur_pos)
            cur_ids, cur_pos = [], []
        # doc longer than seq_len: truncate hard
        if len(tokens) > seq_len:
            tokens = tokens[:seq_len]
        cur_ids.extend(tokens)
        cur_pos.extend(range(len(tokens)))
    if cur_ids:
        pad_n = seq_len - len(cur_ids)
        last_pos = cur_pos[-1] if cur_pos else 0
        cur_ids.extend([eos_id] * pad_n)
        cur_pos.extend(range(last_pos + 1, last_pos + 1 + pad_n))
        packs_ids.append(cur_ids)
        packs_pos.append(cur_pos)

    ids = torch.tensor(packs_ids, dtype=torch.long)
    pos = torch.tensor(packs_pos, dtype=torch.long)
    return ids, pos


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--model", type=str, default=MODEL_ID)
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(exist_ok=True, parents=True)

    print(f"[prep] fetching tokenizer for {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)

    print(f"[prep] fetching model weights for {args.model} (cached after first run)", flush=True)
    # Warm the HF cache so repro.py runs offline thereafter.
    AutoModelForCausalLM.from_pretrained(args.model)

    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    print(f"[prep] tokenizing {len(DOCS)} documents, eos_id={eos_id}", flush=True)
    doc_ids = [tok.encode(d, add_special_tokens=False) for d in DOCS]
    for i, d in enumerate(doc_ids):
        print(f"  doc {i}: {len(d)} tokens")

    ids, pos = pack(doc_ids, args.seq_len, eos_id)
    print(f"[prep] packed into {ids.shape[0]} sequences of length {ids.shape[1]}")

    # Count doc boundaries per pack for a sanity readout.
    for i in range(ids.shape[0]):
        resets = int((pos[i] == 0).sum().item())
        print(f"  pack {i}: {resets} doc(s)")

    obj = {
        "input_ids": ids,
        "position_ids": pos,
        "labels": ids.clone(),
        "seq_len": args.seq_len,
        "model": args.model,
    }
    torch.save(obj, OUT_PATH)
    print(f"[prep] wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
