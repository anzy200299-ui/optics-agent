#!/usr/bin/env python3
"""Batch 3: failure-mass reweighting, unlocked widths, structural diversity.

What changed relative to Batch 1 (failure_locus_verbalization, 1000 items):

1. Locus quotas follow measured failure mass, not intuition. Ports produced
   24/120 DeepSeek and 54/120 Flash failures but received 80/1000 questions.
   Ports now get 240; functional constraints get 200; ellipsis drops from
   280 to 200 and wrong-model from 280 to 120.
2. Widths 4 and 8 are no longer banned. The test meshes are 6/20-block
   pure-mzi_ps / pure-OSU fabrics; every width-4/8 item here mixes device
   kinds or adds heaters, and an exact graph-fingerprint check against all
   24 expert references rejects any collision. Decontamination is
   topological, not a width ban.
3. Structural diversity: composable stage chains (splitter trees feeding
   heater rows, ring banks behind switches, mixed-device meshes) replace
   the five repeated skeletons. The manifest reports distinct fingerprints.
4. Half of the items name the device by function only (noname); the SAX id
   appears only in the reference. The other half keeps explicit ids so the
   ablation can isolate the naming effect.
5. New multi-parameter templates: joint phase+length constraints on two
   arms, and count-target rows where k of m lanes switch.

Unchanged guarantees: no JSON in the question, 8-word shingle ban against
the 24 test descriptions and the in-context example, banned test parameter
signatures, finite 8-wavelength SAX probe on every reference, and an exact
fingerprint check against every expert netlist.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import REPO

ROOT = REPO
PIC = ROOT / "third_party" / "PICBench" / "PICBench"
CASES = ROOT / "third_party" / "PICBench" / "testcases"
OUT_DIR = ROOT / "data" / "weakness_questions_v3"
SEED = 20261128
N_TARGET = 1000
SHINGLE = 8

QUOTA = {
    # template: (locus, count)
    "wide_bundle": ("ellipsis", 100),
    "mixed_bundle": ("ellipsis", 100),
    "heater_chain": ("comment", 120),
    "core_family": ("wrong_model", 120),
    "ring_ports": ("wrong_ports", 60),
    "split_arms": ("wrong_ports", 60),
    "ring_bank": ("wrong_ports", 60),
    "mesh_ports": ("wrong_ports", 60),
    "joint_arms": ("functional", 100),
    "count_rows": ("functional", 100),
    "graft_chain": ("graft", 120),
}

PORTS = {
    "mmi1x2": (["I1"], ["O1", "O2"]),
    "coupler": (["I1", "I2"], ["O1", "O2"]),
    "mzi": (["I1"], ["O1"]),
    "mzi_2x2": (["I1", "I2"], ["O1", "O2"]),
    "mzi_ps": (["I1", "I2"], ["O1", "O2"]),
    "mzm": (["I1"], ["O1"]),
    "mzm_dual": (["I1"], ["O1"]),
    "OSU": (["I1", "I2"], ["O1", "O2"]),
    "straight": (["I1"], ["O1"]),
    "straight_heat_metal": (["I1"], ["O1"]),
    "mrr": (["I1"], ["O1", "O2", "O3"]),
}

# Function-only glossary. Noname items use these phrases and never the id.
GLOSSARY = {
    "mzi": "one-input interferometer",
    "mzm": "single-drive modulator",
    "mzm_dual": "dual-drive modulator",
    "mmi1x2": "one-to-two splitter",
    "straight": "unheated waveguide",
    "straight_heat_metal": "heated waveguide",
    "coupler": "two-by-two evanescent splitter",
    "mzi_2x2": "two-input interferometer",
    "mzi_ps": "two-input interferometer with an internal heater",
    "OSU": "two-by-two crossbar switch",
    "mrr": "microring with three outputs",
}

WDM_CWLS = (1.543, 1.550, 1.554, 1.556)
# devices.mrr resolves cwl through a fixed radius lookup; only these keys work.
RING_CWLS = (1.543, 1.546, 1.547, 1.55, 1.552, 1.554, 1.556)

EXAMPLE_Q = (
    "Create a Mach-Zehnder interferometer (MZI) with a single input and output, "
    "featuring a path length difference of L. Use the built-in multimode interferometer (MMI) component. \n"
    "Parameters:\nL = 10 microns \n\n"
    "Design the circuit and generate the corresponding JSON netlist based on the description. "
    "Try to understand the requirements and give reasoning steps in natural language to achieve it."
)


# ------------------------------------------------------------------ bans

def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(text: str, n: int = SHINGLE) -> set[tuple[str, ...]]:
    words = tokens(text)
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_forbidden() -> set[tuple[str, ...]]:
    banned: set[tuple[str, ...]] = set()
    banned |= shingles(EXAMPLE_Q)
    for path in CASES.glob("*/*_problem_description.txt"):
        banned |= shingles(path.read_text(encoding="utf-8"))
    return banned


def forbidden_text(question: str) -> str | None:
    lowered = question.lower()
    for needle in ("64-qam", "8-qam", "64 qam", "8 qam"):
        if needle in lowered:
            return needle
    if "1.543" in question and "1.554" in question and "1.556" in question:
        return "wdm wavelength set"
    return None


# ------------------------------------------------------- structural check

def component_of(value) -> str:
    if isinstance(value, str):
        return value
    return value["component"]


def fingerprint(doc: dict) -> tuple:
    net = doc["netlist"]
    models = doc["models"]
    instances = net["instances"]
    sax_of = {}
    counts: Counter = Counter()
    for name, value in instances.items():
        sax = models[component_of(value)]
        counts[sax] += 1
        sax_of[name] = (sax, counts[sax])
    edges = []
    for left, right in net["connections"].items():
        a_name, a_port = left.split(",", 1)
        b_name, b_port = right.split(",", 1)
        edges.append((sax_of[a_name], a_port, sax_of[b_name], b_port))
    ports = []
    for external, binding in net["ports"].items():
        name, port = binding.split(",", 1)
        ports.append((external[0], sax_of[name], port))
    return (tuple(sorted(counts.items())), tuple(sorted(edges)), tuple(sorted(ports)))


def test_fingerprints() -> dict[str, tuple]:
    out = {}
    for path in sorted(CASES.glob("*/*_ref.json")):
        out[path.parent.name] = fingerprint(json.loads(path.read_text(encoding="utf-8")))
    return out


def check_bindings(doc: dict) -> None:
    net = doc["netlist"]
    instances = net["instances"]
    models = doc["models"]
    available: dict[str, set[str]] = {}
    for name, value in instances.items():
        sax_model = models[component_of(value)]
        inputs, outputs = PORTS[sax_model]
        available[name] = set(inputs + outputs)
        if sax_model in {"mzi", "mzm", "mzm_dual", "mzi_2x2", "mzi_ps", "OSU", "mmi1x2", "coupler"}:
            if isinstance(value, dict) and value.get("settings"):
                raise ValueError(f"composite {name} should keep default settings")
    used: dict[str, set[str]] = {name: set() for name in instances}
    for left, right in net["connections"].items():
        for end in (left, right):
            inst, port = end.split(",")
            if port not in available[inst]:
                raise ValueError(f"unknown port {end}")
            if port in used[inst]:
                raise ValueError(f"port used twice: {end}")
            used[inst].add(port)
    for external, binding in net["ports"].items():
        if not external.startswith(("I", "O", "M")):
            raise ValueError(f"external port {external}")
        inst, port = binding.split(",")
        if port not in available[inst]:
            raise ValueError(f"bad binding {binding}")
        if port in used[inst]:
            raise ValueError(f"exported port already connected: {binding}")
        used[inst].add(port)


_CIRCUIT_CACHE: dict[str, object] = {}


def sax_ok(doc: dict) -> None:
    import jax.numpy as jnp

    # The probe result depends only on the netlist graph and model map, not on
    # the question wording. Cache by structure so explicit/noname twins of the
    # same spec do not recompile the circuit.
    key = json.dumps(doc, sort_keys=True)
    circuit = _CIRCUIT_CACHE.get(key)
    if circuit is None:
        models = {k: SAX_MODELS[value] for k, value in doc["models"].items()}
        circuit, _ = sax.circuit(netlist=doc["netlist"], models=models)
        if len(_CIRCUIT_CACHE) > 4096:
            _CIRCUIT_CACHE.clear()
        _CIRCUIT_CACHE[key] = circuit
    wl = jnp.linspace(1.51, 1.59, 8)
    result = circuit(wl=wl)
    ports = doc["netlist"]["ports"]
    for src in [k for k in ports if k.startswith("I")]:
        for dst in [k for k in ports if k.startswith("O")]:
            value = result[src, dst]
            if not jnp.all(jnp.isfinite(value)):
                raise ValueError(f"non-finite S[{src},{dst}]")


# ------------------------------------------------------------- naming

def name_model(model: str, key: str, noname: bool) -> tuple[str, str]:
    """Return (device phrase, mapping sentence) for one component key."""
    if noname:
        phrase = GLOSSARY[model]
        mapping = f"The models entry for {key} is the library model whose behavior is {phrase}."
    else:
        phrase = f"SAX model {model}"
        mapping = f"Map {key} to {model}."
    return phrase, mapping


def item(locus: str, template: str, group: str, question: str, doc: dict, spec: dict, noname: bool) -> dict:
    check_bindings(doc)
    return {
        "locus": locus,
        "template": template,
        "group": group,
        "naming": "noname" if noname else "explicit",
        "question": question.strip() + "\n",
        "spec": spec,
        "reference": doc,
    }


# ------------------------------------------------------------- templates

def wide_bundle(rng: random.Random, noname: bool, group: str) -> dict:
    """Parallel heater-terminated chains; widths 2..8 incl. formerly held-out 4, 8.

    A per-mode input delay breaks the symmetry between modes, so two bundles
    with the same width/depth/block still differ structurally.
    """
    width = rng.choice([2, 3, 4, 5, 6, 7, 8])
    depth = rng.choice([3, 4, 5, 6])
    block = rng.choice(["mzi", "mzm", "mzm_dual"])
    phase0 = rng.randrange(3, 30, 2)
    length = rng.randrange(11, 50)
    lead_step = rng.randrange(0, 7)
    leads = [lead_step * mode for mode in range(1, width + 1)]
    if not any(leads):
        leads[-1] = rng.randrange(1, 9)
    instances = {}
    connections = {}
    ports = {}
    for mode in range(1, width + 1):
        names = [f"{block}_{mode}_{stage}" for stage in range(1, depth + 1)]
        for name in names:
            instances[name] = block
        tail = f"ps_{mode}"
        instances[tail] = {
            "component": "ps",
            "settings": {"phase_shift": phase0 + 3 * mode, "length": length},
        }
        for left, right in zip(names, names[1:]):
            connections[f"{left},O1"] = f"{right},I1"
        connections[f"{names[-1]},O1"] = f"{tail},I1"
        lead = leads[mode - 1]
        if lead:
            lname = f"ld_{mode}"
            instances[lname] = {"component": "wg", "settings": {"length": lead}}
            connections[f"{lname},O1"] = f"{names[0]},I1"
            ports[f"I{mode}"] = f"{lname},I1"
        else:
            ports[f"I{mode}"] = f"{names[0]},I1"
        ports[f"O{mode}"] = f"{tail},O1"
    models = {block: block, "ps": "straight_heat_metal"}
    if any(leads):
        models["wg"] = "straight"
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": models,
    }
    phases = [phase0 + 3 * mode for mode in range(1, width + 1)]
    phase_line = ", ".join(f"ps_{mode} phase_shift {phases[mode - 1]}" for mode in range(1, width + 1))
    bphrase, bmap = name_model(block, block, noname)
    hphrase, hmap = name_model("straight_heat_metal", "ps", noname)
    if any(leads):
        wp, wm = name_model("straight", "wg", noname)
        lead_line = "Input delays, in microns: " + ", ".join(
            f"mode {mode} ld_{mode} length {leads[mode - 1]}" if leads[mode - 1] else f"mode {mode} no delay"
            for mode in range(1, width + 1)
        ) + f". Each ld_m is a {wp}; connect ld_m,O1 to {block}_m_1,I1 and bind Im to ld_m,I1. Modes without a delay bind Im directly to {block}_m_1,I1. {wm}"
    else:
        lead_line = f"No input delays: bind Im directly to {block}_m_1,I1."
    question = f"""Problem Description-v3-bundle-{block}-w{width}-d{depth}-{phase0}-{lead_step}:

Build {width} parallel optical chains with no cross links between modes.
Mode m (m = 1..{width}) is the series {block}_m_1 .. {block}_m_{depth}, then ps_m.
Each {block}_m_stage is a {bphrase} at default settings. {bmap}
Each ps_m is a {hphrase} with length {length} microns. {hmap}
The heater phases, in degrees, are: {phase_line}.
{lead_line}
On mode m, connect O1 of each block to I1 of the next block, and connect O1 of {block}_m_{depth} to I1 of ps_m.
Bind circuit port Om to ps_m,O1.
"""
    return item("ellipsis", "wide_bundle", group, question, doc,
                {"width": width, "depth": depth, "block": block, "phase0": phase0,
                 "length": length, "phases": phases, "leads": leads}, noname)


def mixed_bundle(rng: random.Random, noname: bool, group: str) -> dict:
    """Width 4 or 8, alternating device kinds per stage: not a test fabric."""
    width = rng.choice([4, 8])
    depth = rng.choice([3, 4, 5])
    kinds = ["mzi", "mzm_dual"]
    phase0 = rng.randrange(4, 28, 3)
    length = rng.randrange(13, 46)
    instances = {}
    connections = {}
    ports = {}
    plan = {}
    for mode in range(1, width + 1):
        names = []
        for stage in range(1, depth + 1):
            kind = kinds[(mode + stage) % 2]
            name = f"u_{mode}_{stage}"
            instances[name] = kind
            names.append(name)
            plan[name] = kind
        tail = f"ps_{mode}"
        instances[tail] = {
            "component": "ps",
            "settings": {"phase_shift": phase0 + 7 * mode, "length": length},
        }
        for left, right in zip(names, names[1:]):
            connections[f"{left},O1"] = f"{right},I1"
        connections[f"{names[-1]},O1"] = f"{tail},I1"
        ports[f"I{mode}"] = f"{names[0]},I1"
        ports[f"O{mode}"] = f"{tail},O1"
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"mzi": "mzi", "mzm_dual": "mzm_dual", "ps": "straight_heat_metal"},
    }
    kind_line = "; ".join(f"{name} is {k}" for name, k in plan.items())
    p1, m1 = name_model("mzi", "mzi", noname)
    p2, m2 = name_model("mzm_dual", "mzm_dual", noname)
    ph, mh = name_model("straight_heat_metal", "ps", noname)
    if noname:
        kind_line = "; ".join(f"{name} is a {GLOSSARY[k]}" for name, k in plan.items())
    question = f"""Problem Description-v3-mixed-w{width}-d{depth}-{phase0}:

Build {width} parallel chains of depth {depth}, then one heater per chain. No cross links between chains.
On chain m the stage instances are u_m_1 .. u_m_{depth}. Stage kinds alternate by the parity of m plus the stage index:
when m plus the stage index is even the stage is a {p1}, otherwise it is a {p2}. Every stage keeps default settings.
The full assignment is: {kind_line}.
{m1} {m2}
ps_m is a {ph} with length {length} microns and phase_shift {phase0 + 7}*m degrees. {mh}
Connect O1 of each stage to I1 of the next stage on the same chain, then O1 of u_m_{depth} to I1 of ps_m.
Bind circuit port Im to u_m_1,I1 and circuit port Om to ps_m,O1.
"""
    return item("ellipsis", "mixed_bundle", group, question, doc,
                {"width": width, "depth": depth, "phase0": phase0, "length": length}, noname)


def heater_chain(rng: random.Random, noname: bool, group: str) -> dict:
    k = rng.choice([4, 5, 6, 7, 8])
    phase_pool = [12, 20, 25, 33, 48, 57, 66, 78, 85, 95, 110, 125, 140, 155, 165, 200, 230, 260, 300]
    length_pool = [11, 13, 14, 16, 18, 19, 23, 26, 28, 32, 34, 38, 41, 44, 47, 55, 62, 71]
    phases = rng.sample(phase_pool, k)
    lengths = rng.sample(length_pool, k)
    instances = {}
    connections = {}
    for index, (phase, length) in enumerate(zip(phases, lengths), start=1):
        instances[f"ps_{index}"] = {
            "component": "ps",
            "settings": {"phase_shift": phase, "length": length},
        }
    for index in range(1, k):
        connections[f"ps_{index},O1"] = f"ps_{index + 1},I1"
    ports = {"I1": "ps_1,I1", "O1": f"ps_{k},O1"}
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"ps": "straight_heat_metal"},
    }
    details = "; ".join(
        f"ps_{i} length {length} microns, phase_shift {phase} degrees"
        for i, (phase, length) in enumerate(zip(phases, lengths), start=1)
    )
    phrase, mapping = name_model("straight_heat_metal", "ps", noname)
    question = f"""Problem Description-v3-heaters-{k}-{phases[0]}:

Build one series chain of {k} heaters with a single circuit input and output.
The instances are ps_1 through ps_{k}. Each one is a {phrase}. {mapping}
Settings, which differ on every instance: {details}.
Connect O1 of ps_i to I1 of ps_{{i+1}} for each i from 1 to {k - 1}.
Bind circuit port I1 to ps_1,I1 and circuit port O1 to ps_{k},O1.
"""
    return item("comment", "heater_chain", group, question, doc,
                {"phases": phases, "lengths": lengths}, noname)


def core_family(rng: random.Random, noname: bool, group: str) -> dict:
    """One/two-port cores between delay lines; targets collapsed model ids."""
    style = rng.choice(["sandwich", "twoport"])
    lead = rng.randrange(11, 60)
    if style == "sandwich":
        middle = rng.choice(["mzi", "mzm", "mzm_dual"])
        phase = rng.randrange(11, 160, 3)
        instances = {
            "lead": {"component": "wg", "settings": {"length": lead}},
            "core": middle,
            "tail": {"component": "ps", "settings": {"phase_shift": phase, "length": 16}},
        }
        connections = {"lead,O1": "core,I1", "core,O1": "tail,I1"}
        ports = {"I1": "lead,I1", "O1": "tail,O1"}
        doc = {
            "netlist": {"instances": instances, "connections": connections, "ports": ports},
            "models": {"wg": "straight", middle: middle, "ps": "straight_heat_metal"},
        }
        cp, cm = name_model(middle, middle, noname)
        wp, wm = name_model("straight", "wg", noname)
        hp, hm = name_model("straight_heat_metal", "ps", noname)
        question = f"""Problem Description-v3-core-{middle}-{lead}-{phase}:

Build a one-input, one-output path of three instances: lead, core, tail, in that order.
lead is a {wp} with length {lead} microns. {wm}
core is a {cp} at default settings. {cm}
tail is a {hp} with length 16 microns and phase_shift {phase} degrees. {hm}
Connect lead,O1 to core,I1 and core,O1 to tail,I1.
Bind circuit port I1 to lead,I1 and circuit port O1 to tail,O1.
"""
        return item("wrong_model", "core_family", group, question, doc,
                    {"style": style, "middle": middle, "lead": lead, "phase": phase}, noname)
    model = rng.choice(["coupler", "mzi_2x2", "mzi_ps", "OSU"])
    len2 = rng.randrange(12, 68)
    instances = {
        "in1": {"component": "wg", "settings": {"length": lead}},
        "in2": {"component": "wg", "settings": {"length": len2}},
        "core": model,
    }
    connections = {"in1,O1": "core,I1", "in2,O1": "core,I2"}
    ports = {"I1": "in1,I1", "I2": "in2,I1", "O1": "core,O1", "O2": "core,O2"}
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"wg": "straight", model: model},
    }
    cp, cm = name_model(model, model, noname)
    wp, wm = name_model("straight", "wg", noname)
    question = f"""Problem Description-v3-twoport-{model}-{lead}-{len2}:

Build a two-input, two-output element fed by two delay lines.
in1 and in2 are {wp}s with lengths {lead} and {len2} microns. {wm}
core is a {cp} at default settings. {cm}
Connect in1,O1 to core,I1 and in2,O1 to core,I2.
Bind I1 to in1,I1, I2 to in2,I1, O1 to core,O1, and O2 to core,O2.
"""
    return item("wrong_model", "core_family", group, question, doc,
                {"style": style, "model": model, "len1": lead, "len2": len2}, noname)


def ring_ports(rng: random.Random, noname: bool, group: str) -> dict:
    cwl = rng.choice(RING_CWLS)
    lead = rng.randrange(0, 60)
    instances = {"ring": {"component": "ring", "settings": {"cwl": cwl}}}
    connections = {}
    ports = {"O1": "ring,O1", "O2": "ring,O2", "O3": "ring,O3"}
    models = {"ring": "mrr"}
    if lead:
        instances["feed"] = {"component": "wg", "settings": {"length": lead}}
        connections["feed,O1"] = "ring,I1"
        ports["I1"] = "feed,I1"
        models["wg"] = "straight"
        feed_line = f"The ring is fed through a waveguide named feed of length {lead} microns; bind I1 to feed,I1 and connect feed,O1 to ring,I1."
        wp, wm = name_model("straight", "wg", noname)
        feed_line = f"The ring is fed through a {wp} named feed of length {lead} microns ({wm[:-1]}); bind I1 to feed,I1 and connect feed,O1 to ring,I1."
    else:
        ports["I1"] = "ring,I1"
        feed_line = "Bind circuit port I1 directly to ring,I1."
    doc = {"netlist": {"instances": instances, "connections": connections, "ports": ports}, "models": models}
    rp, rm = name_model("mrr", "ring", noname)
    question = f"""Problem Description-v3-ring-{cwl}-{lead}:

Place one add-drop {rp} named ring with resonance cwl {cwl} micron. {rm}
Export every physical output of the ring: O1 = ring,O1, O2 = ring,O2, O3 = ring,O3.
Do not drop O3, and do not rename the bindings to words such as through or drop.
{feed_line}
"""
    return item("wrong_ports", "ring_ports", group, question, doc,
                {"cwl": cwl, "lead": lead}, noname)


def split_arms(rng: random.Random, noname: bool, group: str) -> dict:
    len1 = rng.randrange(11, 60)
    len2 = rng.randrange(11, 60)
    heater_on = rng.choice([0, 1, 2])
    phase = rng.randrange(15, 150, 3)
    instances = {
        "split": "mmi",
        "arm1": {"component": "wg", "settings": {"length": len1}},
        "arm2": {"component": "wg", "settings": {"length": len2}},
    }
    connections = {"split,O1": "arm1,I1", "split,O2": "arm2,I1"}
    ports = {"I1": "split,I1"}
    models = {"mmi": "mmi1x2", "wg": "straight"}
    tail_lines = []
    wp, wm = name_model("straight", "wg", noname)
    hp, hm = name_model("straight_heat_metal", "ps", noname)
    for arm, length in (("arm1", len1), ("arm2", len2)):
        idx = 1 if arm == "arm1" else 2
        if heater_on == idx:
            hname = f"h{idx}"
            instances[hname] = {"component": "ps", "settings": {"phase_shift": phase, "length": 19}}
            connections[f"{arm},O1"] = f"{hname},I1"
            ports[f"O{idx}"] = f"{hname},O1"
            models["ps"] = "straight_heat_metal"
            tail_lines.append(
                f"{arm} is a {wp} of length {length} microns followed by {hname}, a {hp} of length 19 microns and phase_shift {phase} degrees; connect {arm},O1 to {hname},I1 and bind O{idx} to {hname},O1."
            )
        else:
            ports[f"O{idx}"] = f"{arm},O1"
            tail_lines.append(f"{arm} is a {wp} of length {length} microns; bind O{idx} to {arm},O1.")
    doc = {"netlist": {"instances": instances, "connections": connections, "ports": ports}, "models": models}
    sp, sm = name_model("mmi1x2", "mmi", noname)
    question = f"""Problem Description-v3-split-{len1}-{len2}-h{heater_on}:

Build a one-input, two-output splitter followed by two delays. Do not recombine the arms.
split is a {sp} at default settings. {sm}
{wm} {hm if heater_on else ''}
{tail_lines[0]}
{tail_lines[1]}
Connect split,O1 to arm1,I1 and split,O2 to arm2,I1. Bind I1 to split,I1.
"""
    return item("wrong_ports", "split_arms", group, question, doc,
                {"len1": len1, "len2": len2, "heater_on": heater_on, "phase": phase}, noname)


def ring_bank(rng: random.Random, noname: bool, group: str) -> dict:
    """A row of rings behind one splitter tree; every ring port exported."""
    n = rng.choice([2, 3, 4])
    # A perturbed tree topology and per-ring feed delays keep every bank
    # structurally distinct even when the resonance list repeats.
    extra_lead = rng.randrange(0, 45)
    ring_delays = [rng.randrange(0, 30) for _ in range(n)]
    if not any(ring_delays) and not extra_lead:
        ring_delays[0] = rng.randrange(1, 30)
    cwls = rng.sample(list(RING_CWLS), n)
    depth = 1 if n == 2 else 2
    instances = {"root": "mmi"}
    connections = {}
    ports = {}
    models = {"mmi": "mmi1x2", "ring": "mrr"}
    if extra_lead:
        instances["feed"] = {"component": "wg", "settings": {"length": extra_lead}}
        connections["feed,O1"] = "root,I1"
        ports["I1"] = "feed,I1"
        models["wg"] = "straight"
    else:
        ports["I1"] = "root,I1"
    parents = ["root"]
    for stage in range(1, depth + 1):
        nxt = []
        for parent in parents:
            for bit, oport in (("a", "O1"), ("b", "O2")):
                name = f"s{stage}_{bit}" if parent == "root" else f"{parent}{bit}"
                instances[name] = "mmi"
                connections[f"{parent},{oport}"] = f"{name},I1"
                nxt.append(name)
        parents = nxt
    leaves = parents[:n] if len(parents) >= n else parents
    if len(leaves) < n:
        raise ValueError("not enough leaves")
    out_i = 1
    ring_names = []
    delay_lines = []
    for j, leaf in enumerate(leaves, start=1):
        rname = f"ring_{j}"
        ring_names.append(rname)
        instances[rname] = {"component": "ring", "settings": {"cwl": cwls[j - 1]}}
        delay = ring_delays[j - 1]
        if delay:
            dname = f"d_{j}"
            instances[dname] = {"component": "wg", "settings": {"length": delay}}
            connections[f"{leaf},O1"] = f"{dname},I1"
            connections[f"{dname},O1"] = f"{rname},I1"
            models["wg"] = "straight"
            delay_lines.append(f"leaf {j} reaches ring_{j} through d_{j}, a waveguide of length {delay} microns (connect {leaf},O1 to d_{j},I1 and d_{j},O1 to ring_{j},I1)")
        else:
            connections[f"{leaf},O1"] = f"{rname},I1"
            delay_lines.append(f"leaf {j} connects directly to ring_{j},I1")
        ports[f"M{j}"] = f"{leaf},O2"
        for op in ("O1", "O2", "O3"):
            ports[f"O{out_i}"] = f"{rname},{op}"
            out_i += 1
    doc = {"netlist": {"instances": instances, "connections": connections, "ports": ports}, "models": models}
    sp, sm = name_model("mmi1x2", "mmi", noname)
    rp, rm = name_model("mrr", "ring", noname)
    tree_line = (
        "root feeds s1_a from O1 and s1_b from O2."
        if depth == 1
        else "root feeds s1_a from O1 and s1_b from O2; each stage-1 node P feeds Pa from O1 and Pb from O2."
    )
    leaf_order = ", ".join(leaves)
    ring_line = "; ".join(f"{rname} cwl {cwls[j]}" for j, rname in enumerate(ring_names))
    bind_line = "; ".join(
        f"O{3 * j + 1} = {rname},O1, O{3 * j + 2} = {rname},O2, O{3 * j + 3} = {rname},O3"
        for j, rname in enumerate(ring_names)
    )
    monitor_line = "; ".join(f"M{j} = {leaf},O2" for j, leaf in enumerate(leaves, start=1))
    if extra_lead:
        wp, wm = name_model("straight", "wg", noname)
        feed_line = f"A {wp} named feed of length {extra_lead} microns precedes the tree: bind I1 to feed,I1 and connect feed,O1 to root,I1. {wm}"
    else:
        feed_line = "Bind circuit port I1 directly to root,I1."
    question = f"""Problem Description-v3-ringbank-{n}-{cwls[0]}-{extra_lead}:

Build a splitter tree feeding {n} add-drop microrings. Every splitter is a {sp} at default settings. {sm}
{feed_line}
{tree_line}
The first {n} leaves in left-to-right order are: {leaf_order}. Each leaf's O2 becomes monitor port Mj ({monitor_line}).
Ring feeds: {'; '.join(delay_lines)}.
Each ring_j is a {rp}. {rm} Resonances: {ring_line}.
Export all three outputs of every ring, in ring order: {bind_line}.
Do not drop any ring output.
"""
    return item("wrong_ports", "ring_bank", group, question, doc,
                {"n": n, "cwls": cwls, "depth": depth, "lead": extra_lead,
                 "ring_delays": ring_delays}, noname)


def mesh_ports(rng: random.Random, noname: bool, group: str) -> dict:
    """Width 4 or 8 lane fabric mixing switches and heaters, all ports named.

    Not a test mesh: lanes alternate OSU / heater-terminated waveguides and
    adjacent switch lanes are cross-linked, so the graph mixes device kinds.
    """
    width = rng.choice([4, 8])
    length = rng.randrange(12, 55)
    phase0 = rng.randrange(4, 40, 3)
    instances = {}
    connections = {}
    ports = {}
    layout = []
    for lane in range(1, width + 1):
        if lane % 2 == 1:
            name = f"sw_{lane}"
            instances[name] = "OSU"
            ports[f"I{lane}"] = f"{name},I1"
            ports[f"I{lane}b"] = f"{name},I2"
            ports[f"O{lane}"] = f"{name},O1"
            layout.append((lane, "switch"))
        else:
            wname = f"wg_{lane}"
            hname = f"ps_{lane}"
            instances[wname] = {"component": "wg", "settings": {"length": length}}
            instances[hname] = {
                "component": "ps",
                "settings": {"phase_shift": phase0 + 5 * lane, "length": length},
            }
            connections[f"{wname},O1"] = f"{hname},I1"
            ports[f"I{lane}"] = f"{wname},I1"
            ports[f"O{lane}"] = f"{hname},O1"
            layout.append((lane, "heater"))
    # cross-link: each switch O2 feeds the monitor of the next switch lane
    switches = [lane for lane, kind in layout if kind == "switch"]
    for a, b in zip(switches, switches[1:]):
        connections[f"sw_{a},O2"] = f"sw_{b},I2"
        ports.pop(f"I{b}b", None)
    for lane in switches:
        if f"sw_{lane},O2" not in connections:
            ports[f"O{lane}b"] = f"sw_{lane},O2"
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"OSU": "OSU", "wg": "straight", "ps": "straight_heat_metal"},
    }
    op, om = name_model("OSU", "OSU", noname)
    wp, wm = name_model("straight", "wg", noname)
    hp, hm = name_model("straight_heat_metal", "ps", noname)
    lane_lines = []
    for lane, kind in layout:
        if kind == "switch":
            lane_lines.append(f"Lane {lane}: instance sw_{lane}, a {op} at default settings.")
        else:
            lane_lines.append(
                f"Lane {lane}: wg_{lane}, a {wp} of length {length} microns, then ps_{lane}, a {hp} of length {length} microns and phase_shift {phase0 + 5 * lane} degrees; connect wg_{lane},O1 to ps_{lane},I1."
            )
    link_line = "; ".join(f"sw_{a},O2 to sw_{b},I2" for a, b in zip(switches, switches[1:]))
    bind_lines = []
    for external in sorted(ports):
        bind_lines.append(f"{external} = {ports[external]}")
    question = f"""Problem Description-v3-fabric-w{width}-{length}-{phase0}:

Build a {width}-lane fabric. Odd lanes are switches, even lanes are heated waveguides.
{om} {wm} {hm}
{chr(10).join(lane_lines)}
Cross-links between consecutive switch lanes: {link_line}.
The complete external port map is: {'; '.join(bind_lines)}.
Every listed binding must appear exactly; no port may be left unbound or renamed.
"""
    return item("wrong_ports", "mesh_ports", group, question, doc,
                {"width": width, "length": length, "phase0": phase0}, noname)


def joint_arms(rng: random.Random, noname: bool, group: str) -> dict:
    """Two-arm interferometer with joint length+phase constraints on both arms."""
    la = rng.randrange(11, 50)
    lb = rng.randrange(11, 55)
    pa = rng.randrange(12, 130, 3)
    pb = rng.randrange(15, 160, 3)
    if {la, lb} == {10, 20}:
        raise ValueError("test-like lengths")
    instances = {
        "split": "mmi",
        "armA": {"component": "wgA", "settings": {"length": la}},
        "hA": {"component": "psA", "settings": {"phase_shift": pa, "length": 17}},
        "armB": {"component": "wgB", "settings": {"length": lb}},
        "hB": {"component": "psB", "settings": {"phase_shift": pb, "length": 23}},
        "join": "cpl",
    }
    connections = {
        "split,O1": "armA,I1", "armA,O1": "hA,I1", "hA,O1": "join,I1",
        "split,O2": "armB,I1", "armB,O1": "hB,I1", "hB,O1": "join,I2",
    }
    ports = {"I1": "split,I1", "O1": "join,O1", "O2": "join,O2"}
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"mmi": "mmi1x2", "cpl": "coupler", "wgA": "straight", "wgB": "straight",
                   "psA": "straight_heat_metal", "psB": "straight_heat_metal"},
    }
    sp, sm = name_model("mmi1x2", "mmi", noname)
    cp, cm = name_model("coupler", "cpl", noname)
    wp, wm = name_model("straight", "wgA", noname)
    hp, hm = name_model("straight_heat_metal", "psA", noname)
    wm2 = wm.replace("wgA", "wgB")
    hm2 = hm.replace("psA", "psB")
    question = f"""Problem Description-v3-joint-{la}-{lb}-{pa}-{pb}:

Build an interferometer with one circuit input and two circuit outputs. Both arms carry a delay and a heater.
split is a {sp}; join is a {cp}. Both keep default settings. {sm} {cm}
Upper arm: armA is a {wp} of length {la} microns, then hA, a {hp} of length 17 microns and phase_shift {pa} degrees.
Lower arm: armB is a {wp} of length {lb} microns, then hB, a {hp} of length 23 microns and phase_shift {pb} degrees.
{wm} {wm2} {hm} {hm2}
Connections: split,O1 to armA,I1; armA,O1 to hA,I1; hA,O1 to join,I1; split,O2 to armB,I1; armB,O1 to hB,I1; hB,O1 to join,I2.
Bind I1 to split,I1, O1 to join,O1, and O2 to join,O2.
All four numbers ({la}, {lb}, {pa}, {pb}) must be present exactly; changing any one of them changes the spectrum.
"""
    return item("functional", "joint_arms", group, question, doc,
                {"la": la, "lb": lb, "pa": pa, "pb": pb}, noname)


def count_rows(rng: random.Random, noname: bool, group: str) -> dict:
    """k of m lanes are switches, the rest heated waveguides; count is the target."""
    m = rng.choice([3, 4, 5, 6, 8])
    k = rng.randint(1, m - 1)
    switch_idx = sorted(rng.sample(range(1, m + 1), k))
    length = rng.randrange(11, 52)
    phase = rng.randrange(13, 96, 3)
    instances = {}
    ports = {}
    for i in range(1, m + 1):
        if i in switch_idx:
            instances[f"sw_{i}"] = "OSU"
            ports[f"I{i}"] = f"sw_{i},I1"
            ports[f"I{i}b"] = f"sw_{i},I2"
            ports[f"O{i}"] = f"sw_{i},O1"
            ports[f"O{i}b"] = f"sw_{i},O2"
        else:
            instances[f"wg_{i}"] = {"component": "wg", "settings": {"length": length}}
            instances[f"ps_{i}"] = {"component": "ps", "settings": {"phase_shift": phase + 2 * i, "length": length}}
            ports[f"I{i}"] = f"wg_{i},I1"
            ports[f"O{i}"] = f"ps_{i},O1"
    connections = {f"wg_{i},O1": f"ps_{i},I1" for i in range(1, m + 1) if i not in switch_idx}
    doc = {
        "netlist": {"instances": instances, "connections": connections, "ports": ports},
        "models": {"OSU": "OSU", "wg": "straight", "ps": "straight_heat_metal"},
    }
    op, om = name_model("OSU", "OSU", noname)
    wp, wm = name_model("straight", "wg", noname)
    hp, hm = name_model("straight_heat_metal", "ps", noname)
    listed = ", ".join(f"lane {i}" for i in switch_idx)
    heat_line = "; ".join(
        f"ps_{i} phase_shift {phase + 2 * i}" for i in range(1, m + 1) if i not in switch_idx
    )
    question = f"""Problem Description-v3-count-{m}-{k}-{length}:

Build {m} independent lanes side by side, with no connections between lanes.
Exactly {k} of the {m} lanes are switches and the remaining {m - k} are heated waveguides.
The switch lanes are: {listed}. No other lane may contain a switch.
Each switch lane i has instance sw_i, a {op} at default settings, with Ii = sw_i,I1, Iib = sw_i,I2, Oi = sw_i,O1, Oib = sw_i,O2.
Each other lane i has wg_i, a {wp} of length {length} microns, followed by ps_i, a {hp} of length {length} microns; connect wg_i,O1 to ps_i,I1, bind Ii = wg_i,I1 and Oi = ps_i,O1.
Heater phases in degrees: {heat_line}.
{om} {wm} {hm}
The count {k} is the target: a netlist with {k - 1} or {k + 1} switches keeps every wavelength finite but does not match.
"""
    return item("functional", "count_rows", group, question, doc,
                {"m": m, "k": k, "switch_lanes": switch_idx, "length": length, "phase": phase}, noname)


def graft_chain(rng: random.Random, noname: bool, group: str) -> dict:
    """Three fragments in an order the 24 test items never use."""
    style = rng.choice(["switch_ring_mod", "mod_split_ring", "ring_switch_heat"])
    length = rng.randrange(12, 58)
    phase = rng.randrange(18, 180, 3)
    cwl = rng.choice([1.546, 1.547, 1.55, 1.552])
    tail_len = rng.randrange(0, 25)
    op, om = name_model("OSU", "OSU", noname)
    mp, mm = name_model("mzm", "mzm", noname)
    rp, rm = name_model("mrr", "ring", noname)
    sp, sm = name_model("mmi1x2", "mmi", noname)
    hp, hm = name_model("straight_heat_metal", "ps", noname)
    wp, wm = name_model("straight", "wg", noname)
    if style == "switch_ring_mod":
        instances = {
            "sw": "OSU",
            "ring": {"component": "ring", "settings": {"cwl": cwl}},
            "mod": "mzm",
            "side": {"component": "wg", "settings": {"length": length}},
        }
        connections = {"sw,O1": "ring,I1", "sw,O2": "side,I1"}
        ports = {"I1": "sw,I1", "I2": "sw,I2", "O2": "ring,O2",
                 "O3": "ring,O3", "O4": "side,O1"}
        models = {"OSU": "OSU", "ring": "mrr", "mzm": "mzm", "wg": "straight"}
        if tail_len:
            instances["tail"] = {"component": "wg", "settings": {"length": tail_len}}
            connections["ring,O1"] = "tail,I1"
            connections["tail,O1"] = "mod,I1"
            ports["O1"] = "mod,O1"
            tail_text = f" A {wp} named tail of length {tail_len} microns sits between ring and mod: connect ring,O1 to tail,I1 and tail,O1 to mod,I1."
        else:
            connections["ring,O1"] = "mod,I1"
            ports["O1"] = "mod,O1"
            tail_text = " Connect ring,O1 directly to mod,I1."
        body = f"""sw is a {op} at default settings. ring is a {rp} with cwl {cwl}. mod is a {mp} at default settings. side is a {wp} of length {length} microns.
{om} {rm} {mm} {wm}
Connect sw,O1 to ring,I1 and sw,O2 to side,I1.{tail_text}
Bind I1 = sw,I1, I2 = sw,I2, O1 = mod,O1, O2 = ring,O2, O3 = ring,O3, O4 = side,O1. The ring through path continues into the modulator; its add and drop outputs stay exported."""
    elif style == "mod_split_ring":
        instances = {
            "mod": "mzm",
            "split": "mmi",
            "ring": {"component": "ring", "settings": {"cwl": cwl}},
            "heat": {"component": "ps", "settings": {"phase_shift": phase, "length": length}},
        }
        connections = {"mod,O1": "split,I1", "split,O2": "heat,I1"}
        ports = {"I1": "mod,I1", "O1": "ring,O1", "O2": "ring,O2", "O3": "ring,O3", "O4": "heat,O1"}
        models = {"mzm": "mzm", "mmi": "mmi1x2", "ring": "mrr", "ps": "straight_heat_metal"}
        if tail_len:
            instances["tail"] = {"component": "wg", "settings": {"length": tail_len}}
            connections["split,O1"] = "tail,I1"
            connections["tail,O1"] = "ring,I1"
            models["wg"] = "straight"
            tail_text = f" A {wp} named tail of length {tail_len} microns sits between split and ring: connect split,O1 to tail,I1 and tail,O1 to ring,I1."
        else:
            connections["split,O1"] = "ring,I1"
            tail_text = " Connect split,O1 directly to ring,I1."
        body = f"""mod is a {mp} at default settings, first in the path. split is a {sp}. ring is a {rp} with cwl {cwl}. heat is a {hp} of length {length} microns and phase_shift {phase} degrees.
{mm} {sm} {rm} {hm} {wm if tail_len else ''}
Connect mod,O1 to split,I1 and split,O2 to heat,I1.{tail_text}
Bind I1 = mod,I1, O1 = ring,O1, O2 = ring,O2, O3 = ring,O3, O4 = heat,O1."""
    else:
        instances = {
            "ring": {"component": "ring", "settings": {"cwl": cwl}},
            "sw": "OSU",
            "heat": {"component": "ps", "settings": {"phase_shift": phase, "length": length}},
            "side": {"component": "wg", "settings": {"length": length + 7}},
        }
        connections = {"sw,O1": "heat,I1", "sw,O2": "side,I1"}
        ports = {"O1": "heat,O1", "O2": "side,O1", "O3": "ring,O2",
                 "O4": "ring,O3", "I2": "sw,I2"}
        models = {"ring": "mrr", "OSU": "OSU", "ps": "straight_heat_metal", "wg": "straight"}
        if tail_len:
            instances["tail"] = {"component": "wg", "settings": {"length": tail_len}}
            connections["ring,O1"] = "tail,I1"
            connections["tail,O1"] = "sw,I1"
            ports["I1"] = "ring,I1"
            tail_text = f" A {wp} named tail of length {tail_len} microns sits between ring and sw: connect ring,O1 to tail,I1 and tail,O1 to sw,I1."
        else:
            connections["ring,O1"] = "sw,I1"
            ports["I1"] = "ring,I1"
            tail_text = " Connect ring,O1 directly to sw,I1."
        body = f"""ring is a {rp} with cwl {cwl}, first in the path. sw is a {op} at default settings. heat is a {hp} of length {length} microns and phase_shift {phase} degrees. side is a {wp} of length {length + 7} microns.
{rm} {om} {hm} {wm}
Connect sw,O1 to heat,I1 and sw,O2 to side,I1.{tail_text}
Bind I1 = ring,I1, I2 = sw,I2, O1 = heat,O1, O2 = side,O1, O3 = ring,O2, O4 = ring,O3."""
    doc = {"netlist": {"instances": instances, "connections": connections, "ports": ports}, "models": models}
    question = f"""Problem Description-v3-graft-{style}-{length}-{phase}-{cwl}-{tail_len}:

Build the following three-fragment chain, in this order.
{body}
"""
    return item("graft", "graft_chain", group, question, doc,
                {"style": style, "length": length, "phase": phase, "cwl": cwl,
                 "tail_len": tail_len}, noname)


MAKERS = {
    "wide_bundle": wide_bundle,
    "mixed_bundle": mixed_bundle,
    "heater_chain": heater_chain,
    "core_family": core_family,
    "ring_ports": ring_ports,
    "split_arms": split_arms,
    "ring_bank": ring_bank,
    "mesh_ports": mesh_ports,
    "joint_arms": joint_arms,
    "count_rows": count_rows,
    "graft_chain": graft_chain,
}


def main() -> None:
    global SAX_MODELS, sax
    os.chdir(PIC)
    sys.path.insert(0, str(PIC))
    import sax as sax_mod
    from devices import (  # noqa: WPS433
        OSU, coupler, mmi1x2, mrr, mzi, mzi_2x2, mzi_ps, mzm, mzm_dual,
        straight, straight_heat_metal,
    )

    sax = sax_mod
    SAX_MODELS = {
        "OSU": OSU, "coupler": coupler, "mmi1x2": mmi1x2, "mrr": mrr,
        "mzi": mzi, "mzi_2x2": mzi_2x2, "mzi_ps": mzi_ps, "mzm": mzm,
        "mzm_dual": mzm_dual, "straight": straight,
        "straight_heat_metal": straight_heat_metal,
    }

    rng = random.Random(SEED)
    corpus = load_forbidden()
    test_fp = test_fingerprints()
    test_fp_set = set(test_fp.values())
    kept: list[dict] = []
    rejected: Counter = Counter()
    seen_spec: set[str] = set()
    seen_fp: set[tuple] = set()
    filled = {name: 0 for name in QUOTA}
    attempts = 0
    max_attempts = N_TARGET * 60
    while len(kept) < N_TARGET and attempts < max_attempts:
        attempts += 1
        pending = [name for name, (_locus, quota) in QUOTA.items() if filled[name] < quota]
        if not pending:
            break
        kind = rng.choice(pending)
        group = f"v3-{kind}-{attempts:06d}"
        # Draw the spec with a per-attempt sub-rng so the same spec can be
        # rendered twice (explicit ids / function-only naming) deterministically.
        sub_seed = rng.randrange(2**62)
        noname = rng.random() < 0.5
        try:
            record = MAKERS[kind](random.Random(sub_seed), noname, group)
        except ValueError as exc:
            rejected[f"spec: {str(exc)[:40]}"] += 1
            continue
        spec_key = kind + "|" + json.dumps(record["spec"], sort_keys=True)
        if spec_key in seen_spec:
            rejected["duplicate_spec"] += 1
            continue
        fp = fingerprint(record["reference"])
        if fp in test_fp_set:
            rejected["test_fingerprint"] += 1
            continue
        try:
            sax_ok(record["reference"])
        except Exception as exc:  # noqa: BLE001
            rejected[f"sax:{str(exc)[:60]}"] += 1
            continue
        words = tokens(record["question"])
        q_shingles = {tuple(words[i : i + SHINGLE]) for i in range(max(0, len(words) - SHINGLE + 1))}
        if q_shingles & corpus:
            rejected["shingle"] += 1
            continue
        bad = forbidden_text(record["question"])
        if bad:
            rejected[f"forbidden:{bad}"] += 1
            continue
        if noname:
            lowered = record["question"].lower()
            # The id may appear inside an instance name declared by the spec
            # (mzi_1_2, mzm_dual_3_1). Strip every instance name, then any
            # remaining library id is a naming leak.
            stripped = lowered
            for iname in sorted(record["reference"]["netlist"]["instances"], key=len, reverse=True):
                stripped = stripped.replace(iname.lower(), " ")
            leaked = [
                mid for mid in GLOSSARY
                if re.search(rf"(?<![a-z0-9_]){re.escape(mid.lower())}(?![a-z0-9_])", stripped)
            ]
            if leaked:
                rejected[f"noname_leak:{leaked[0]}"] += 1
                continue
        seen_spec.add(spec_key)
        seen_fp.add(fp)
        kept.append(record)
        filled[kind] += 1
        if len(kept) % 100 == 0:
            print(f"kept {len(kept)}/{N_TARGET} attempts {attempts}", flush=True)
        if attempts % 2000 == 0:
            print(f"progress attempts {attempts} filled {filled} rejected {dict(rejected)}", flush=True)
    if len(kept) < N_TARGET:
        raise SystemExit(f"built {len(kept)}/{N_TARGET} filled={filled} rejected={dict(rejected)}")

    for index, record in enumerate(kept, start=1):
        record["id"] = f"q{index:04d}"
        record["strategy"] = "failure_mass_reweight_unlocked_widths"
        record["question_sha"] = hashlib.sha256(record["question"].encode()).hexdigest()[:12]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / "questions.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    by_locus = Counter(r["locus"] for r in kept)
    by_naming = Counter(r["naming"] for r in kept)
    widths = Counter(r["spec"]["width"] for r in kept if "width" in r["spec"])
    manifest = {
        "strategy": "failure_mass_reweight_unlocked_widths",
        "batch": 3,
        "seed": SEED,
        "count": len(kept),
        "by_template": filled,
        "by_locus": dict(by_locus),
        "by_naming": dict(by_naming),
        "widths": dict(sorted(widths.items())),
        "distinct_fingerprints": len(seen_fp),
        "test_fingerprint_matches": 0,
        "shingle_reject": SHINGLE,
        "sax_checked": len(kept),
        "attempts": attempts,
        "rejected": dict(rejected),
        "path": str(jsonl),
        "changes_vs_batch1": [
            "ports quota 80 -> 240, functional 120 -> 200, ellipsis 280 -> 200, wrong_model 280 -> 120",
            "widths 4 and 8 allowed; exact graph-fingerprint check against all 24 expert references",
            "mixed-device fabrics and composable ring banks raise structural diversity",
            "half the items name devices by function only; the SAX id stays in the reference",
            "joint four-parameter and count-target functional constraints added",
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
