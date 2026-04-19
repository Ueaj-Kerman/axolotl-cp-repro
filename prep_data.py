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
SINGLE_OUT_PATH = Path(__file__).resolve().parent / "data" / "packed_single.pt"

# One long doc to exercise CP without any internal doc boundaries.
# Topic-coherent prose; tokenizes to well over SEQ_LEN and is truncated
# to exactly SEQ_LEN so position_ids run 0..SEQ_LEN-1 with zero resets.
SINGLE_DOC: str = (
    "The ocean is the planet's largest habitat and its least explored. "
    "It covers more than seventy percent of Earth's surface and holds "
    "roughly ninety-seven percent of its liquid water, yet humans have "
    "mapped the Moon, Mars, and Venus in greater detail than their own "
    "seafloor. Beneath the sunlit epipelagic zone, where phytoplankton "
    "bloom on dissolved nitrate and orca pods pursue schools of herring, "
    "lies the mesopelagic twilight from two hundred to a thousand meters, "
    "home to lanternfish and vertically migrating siphonophores that "
    "collectively form the largest daily animal migration on Earth. "
    "Below that the bathypelagic zone extends to four thousand meters, "
    "an aphotic realm of sparse biomass where anglerfish dangle "
    "bioluminescent lures and sperm whales dive to hunt giant squid. "
    "The abyssopelagic zone reaches the average seafloor at around six "
    "thousand meters, characterized by near-freezing temperatures, "
    "immense pressure, and slow-growing cold-water corals. Deeper still, "
    "the hadal trenches plunge to nearly eleven thousand meters in the "
    "Mariana, where amphipods scavenge whale-fall carcasses under twelve "
    "hundred atmospheres of pressure. Mid-ocean ridges wind through all "
    "major basins, volcanic seams where spreading tectonic plates generate "
    "fresh crust at a rate of roughly three centimeters per year. Along "
    "these ridges, hydrothermal vents such as the black smokers of the "
    "East Pacific Rise expel superheated mineral-laden water that "
    "precipitates into towering chimneys, supporting chemosynthetic "
    "ecosystems independent of sunlight and anchored by tubeworms, giant "
    "clams, and archaea that oxidize hydrogen sulfide. These vent fields "
    "were discovered only in 1977 from the submersible Alvin, overturning "
    "the long-held assumption that all life on Earth ultimately depends on "
    "photosynthesis. Beyond biology, the ocean regulates climate by "
    "absorbing roughly a quarter of anthropogenic carbon dioxide and over "
    "ninety percent of the excess heat trapped by greenhouse gases; this "
    "absorption acidifies surface waters, lowering aragonite saturation "
    "and threatening coral reefs and pteropods. Thermohaline circulation, "
    "sometimes called the global conveyor belt, transports heat from the "
    "tropics toward the poles over a cycle lasting roughly a thousand "
    "years, driven by density differences as cold salty water sinks in "
    "the North Atlantic and returns via the Antarctic Circumpolar Current. "
    "Surface currents such as the Gulf Stream and Kuroshio ferry "
    "additional warmth, moderating the climates of continental coasts. "
    "El Nino-Southern Oscillation cycles, lasting two to seven years, "
    "redistribute Pacific warm pools and drive droughts, floods, and "
    "fishery collapses on a planetary scale. Marine acoustics propagate "
    "unusually far through the SOFAR channel centered near eight hundred "
    "meters depth, a phenomenon exploited both by blue whales whose calls "
    "can traverse entire ocean basins and by Cold War hydrophone arrays "
    "that tracked submarine movements. Modern oceanographic tools include "
    "autonomous Argo floats, satellite altimeters like TOPEX/Poseidon and "
    "Jason-3 that measure sea-surface height to within a few centimeters, "
    "and towed seismic streamers that image sub-seafloor geology by "
    "bouncing acoustic pulses off stratigraphic layers. Despite all these "
    "advances fewer than a quarter of the global seafloor has been "
    "mapped at a spatial resolution better than one hundred meters. "
    "Plastic pollution now reaches every ocean depth, with microplastic "
    "fibers documented in Mariana Trench amphipod guts and in Arctic "
    "sea ice cores; fishing gear, specifically lost or discarded nets "
    "known as ghost nets, makes up a disproportionate share of marine "
    "plastic by mass and continues to entangle marine mammals and sea "
    "turtles for decades after loss. Overfishing has collapsed many "
    "stocks that sustained coastal fisheries for millennia, while "
    "industrial bottom trawling scrapes seamount habitats that may take "
    "centuries to recover. Conservation measures such as marine protected "
    "areas, seasonal closures, and bycatch-reduction gear are spreading "
    "but still cover a small fraction of the ocean, and enforcement on "
    "the high seas remains fragmentary. Looking forward, the high-seas "
    "biodiversity treaty adopted in 2023 provides the first legal "
    "framework for designating MPAs beyond national jurisdictions, "
    "though ratification and implementation will unfold over the next "
    "decade. Deep-sea mining for polymetallic nodules on abyssal plains "
    "remains controversial; each nodule takes millions of years to "
    "accrete and harbors associated microfauna that would likely be "
    "destroyed by extraction. Understanding how ocean systems buffer and "
    "amplify climate change, how biodiversity there maintains global "
    "chemical cycles, and how to monitor regions that remain beyond "
    "routine observation is arguably the defining scientific challenge "
    "of the coming century. Beyond climate and biology, the ocean's "
    "cultural and economic role is enormous: more than three billion "
    "people depend on seafood as a primary source of animal protein, "
    "roughly ninety percent of international trade by volume crosses "
    "ocean waters in container ships whose bunker fuel emissions now "
    "exceed those of some industrialized nations, and coastal tourism "
    "underwrites entire national economies from the Maldives to the "
    "Caribbean basin. Submarine cables woven across every major basin "
    "carry more than ninety-five percent of global internet traffic, "
    "so a handful of chokepoints like the Luzon Strait and the Red Sea "
    "bottleneck effectively dictate the resilience of modern "
    "telecommunications. Military interest in the ocean remains intense: "
    "ballistic-missile submarines constitute the most survivable leg "
    "of several nations' nuclear deterrent precisely because the acoustic "
    "opacity of deep water makes them exceptionally hard to track, and "
    "persistent underwater surveillance networks such as the Integrated "
    "Undersea Surveillance System exist to detect their transits. "
    "Scientifically, the frontier of ocean research has shifted toward "
    "cross-disciplinary integration — biogeochemical Argo floats now "
    "carry pH, oxygen, nitrate, and chlorophyll sensors alongside the "
    "traditional temperature and salinity probes, and ocean-bottom "
    "seismometers deployed in abyssal plains are beginning to resolve "
    "the internal structure of subduction zones with unprecedented "
    "fidelity. Machine-learning models trained on satellite imagery "
    "reconstruct eddy fields and chlorophyll dynamics at scales once "
    "impossible to measure. Future decadal challenges include "
    "sustaining these observing systems through funding cycles, "
    "integrating citizen-science data from recreational divers and "
    "fisherfolk with automated sensors, and ensuring that emerging "
    "ocean economies remain compatible with planetary-scale ecological "
    "limits. The stewardship question is not merely technical but "
    "political and ethical: the ocean is a global commons whose benefits "
    "accrue unevenly even as its damages fall disproportionately on "
    "small island states and indigenous coastal peoples."
)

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
    parser.add_argument(
        "--single",
        action="store_true",
        help="emit data/packed_single.pt: one long doc per pack, no doc boundaries",
    )
    args = parser.parse_args()

    OUT_PATH.parent.mkdir(exist_ok=True, parents=True)

    print(f"[prep] fetching tokenizer for {args.model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)

    print(f"[prep] fetching model weights for {args.model} (cached after first run)", flush=True)
    # Warm the HF cache so repro.py runs offline thereafter.
    AutoModelForCausalLM.from_pretrained(args.model)

    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if args.single:
        raw = tok.encode(SINGLE_DOC, add_special_tokens=False)
        print(f"[prep] single-doc mode: tokenized to {len(raw)} tokens", flush=True)
        if len(raw) < args.seq_len:
            raise SystemExit(
                f"single doc only tokenizes to {len(raw)} < seq_len {args.seq_len}; extend SINGLE_DOC"
            )
        ids_row = raw[: args.seq_len]
        ids = torch.tensor([ids_row], dtype=torch.long)
        pos = torch.arange(args.seq_len, dtype=torch.long).unsqueeze(0)
        out_path = SINGLE_OUT_PATH
        resets = int((pos[0] == 0).sum().item())
        print(
            f"[prep] emitted 1 pack of length {args.seq_len}, "
            f"position_ids 0..{args.seq_len-1} ({resets} reset = contiguous single doc)"
        )
    else:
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
        out_path = OUT_PATH

    obj = {
        "input_ids": ids,
        "position_ids": pos,
        "labels": ids.clone(),
        "seq_len": args.seq_len,
        "model": args.model,
    }
    torch.save(obj, out_path)
    print(f"[prep] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
