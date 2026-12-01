"""One interface for sense models, so established models can be used, combined and replaced without redesign (docs/sense-integration-plan.md, step 1).

A sense model is a frozen network that turns inputs into one code per input. Each is described by a `SenseModel`:
what it is (name, sense, layer read), where it comes from (module, weights, sha256), what it costs, and its licence.
Models are registered by name. Nothing here trains a sense model.

Memory combines models through `Joint`. It keeps each model's code as a separate part of a key, centred on that model's centre for the input's group (a domain, say).
Stored keys weight every part equally. A query weights the parts as it likes, by fixed weights or a learned `Gate`, and its similarity to a stored key is then
    sum_i w_i cos_i
over models i, with weights summing to 1. Keys never move when query weights change. A part missing from a key (a model added later) is zero there, so it adds nothing.

Model modules (experiments/dinov2_frozen.py, experiments/trocr_frozen.py) implement the networks; this module only needs from each:
    load(device) -> model,  layers(model, **options) -> fn(images tensor) -> {layer: codes tensor},  WEIGHTS, SHA256.
"""
import hashlib
import importlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as Fn


@dataclass(frozen=True)
class Licence:
    """Licence of a model's code and weights, as read at the source. Only the weights' licence binds us when the network is written here, as ours are,
    with no upstream code run or copied. `status`: 'clear' (permissive terms stated for the weights we use), 'unclear' (no terms stated for the weights),
    'restricted' (terms that limit use) or 'unchecked'. Not legal advice; a lawyer decides before any distribution or product use."""
    code: str = 'unknown'
    weights: str = 'unknown'
    sources: tuple = ()
    status: str = 'unchecked'
    checked: str = ''  # date the sources were read
    notes: str = ''


@dataclass(frozen=True)
class SenseModel:
    name: str  # unique, used in keys and reports
    sense: str  # 'sight', ...
    module: str  # import path of the module implementing the network
    layer: str  # which of the module's outputs is the code
    dim: int
    options: dict = field(default_factory=dict)  # passed to module.layers
    inputs: str = ''  # what the encoder expects
    licence: Licence = Licence()
    reference: str = ''

    def impl(self):
        return importlib.import_module(self.module)

    def weights(self):
        m = self.impl()
        return {'path': str(m.WEIGHTS), 'sha256': m.SHA256}

    def verify_weights(self):
        m = self.impl()
        if hasattr(m, 'verify_analytic_filterbank'):
            return bool(m.verify_analytic_filterbank())
        if hasattr(m, 'verify_manifest'):
            return bool(m.verify_manifest())
        w = self.weights()
        h = hashlib.sha256()
        with open(w['path'], 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        return h.hexdigest() == w['sha256']

    def describe(self):
        return {'name': self.name, 'sense': self.sense, 'module': self.module, 'layer': self.layer, 'dim': self.dim, 'options': dict(self.options),
                'inputs': self.inputs, 'licence': {**vars(self.licence), 'sources': list(self.licence.sources)}, 'reference': self.reference, **self.weights()}

    def load(self, device='cpu', chunk=64):
        m = self.impl()
        net = m.load(device)
        if self.sense == 'reading':
            return ReadingEncoder(self, net, m.layers(net, **self.options))
        return Encoder(self, m.layers(net, **self.options), chunk, sum(p.numel() for p in net.parameters()))


class ReadingEncoder:
    """A loaded structured reading sense: raw strings in, core-agnostic `ParseSlate` objects out, with its cost counted."""
    def __init__(self, spec, model, fn):
        self.spec, self.model, self.fn = spec, model, fn
        self.parameters = int(model.parameters)

    def __call__(self, texts, speaker_tiers=None):
        return self.fn(texts, speaker_tiers=speaker_tiers)[self.spec.layer]

    def parse_one(self, text, *, speaker_tier=2, clean_chat=False):
        return self.model.parse_one(text, speaker_tier=speaker_tier, clean_chat=clean_chat)

    def cost(self):
        return self.model.cost()


class Encoder:
    """A loaded sense model: numpy inputs in, raw float32 codes (n, dim) out, in chunks, with its cost counted."""
    def __init__(self, spec, fn, chunk, parameters):
        self.spec, self.fn, self.chunk, self.parameters = spec, fn, chunk, parameters
        self.seconds, self.inputs = 0., 0

    def __call__(self, x):
        t = time.perf_counter()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.chunk):
                r = self.fn(torch.from_numpy(np.ascontiguousarray(x[i:i + self.chunk], dtype=np.float32)))
                out.append(r[self.spec.layer].detach().cpu().numpy().astype(np.float32))
        self.seconds += time.perf_counter() - t
        self.inputs += len(x)
        return np.concatenate(out)

    def cost(self):
        return {'parameters': int(self.parameters), 'inputs': self.inputs, 'seconds': self.seconds,
                'seconds_per_input': self.seconds / self.inputs if self.inputs else None, 'key_bytes': 4 * self.spec.dim}


REGISTRY = {}


def register(spec):
    if spec.name in REGISTRY and REGISTRY[spec.name] != spec:
        raise ValueError(f'{spec.name} is already registered differently')
    REGISTRY[spec.name] = spec
    return spec


def get(name):
    return REGISTRY[name]


GREY = 'grey (n, h, w) float32 in [0, 1]; colour (n, 3, h, w) also accepted by DINOv2'

register(SenseModel(
    'dinov2-s', 'sight', 'experiments.dinov2_frozen', 'patch', 384, inputs=GREY,
    licence=Licence(
        'Apache-2.0', 'Apache-2.0',
        ('https://github.com/facebookresearch/dinov2 README: "DINOv2 code and model weights are released under the Apache License 2.0."',),
        'clear', '2026-11-03',
        'Covers the general DINOv2 backbones, including dinov2_vits14_pretrain.pth. Other models in that repository differ: XRay-DINO and Cell-DINO weights are under the FAIR '
        'Noncommercial Research License and must not be registered without a separate check. Redistributing the weights would carry Apache-2.0 notice duties; '
        'we do not redistribute them (fetched outside the repository).'),
    reference='Oquab et al. 2023, arXiv 2304.07193; ViT-S/14, mean of patch tokens after the final norm'))
register(SenseModel(
    'trocr-s', 'sight', 'experiments.trocr_frozen', 'cls', 384, options={'invert': True}, inputs=GREY,
    licence=Licence(
        'MIT (microsoft/unilm root LICENSE, which trocr/README.md points to)', 'none stated',
        ('https://huggingface.co/microsoft/trocr-small-stage1 (revision d94c4048159050bb51e4105bad0a45dbfd5f3a02): no license field or section',
         'https://github.com/microsoft/unilm/tree/master/trocr README: code under the repository LICENSE (MIT); no terms for the checkpoints'),
        'unclear', '2026-11-03',
        'The checkpoint carries no licence. MIT covers the repository source tree; whether it extends to checkpoints hosted on Hugging Face and Azure blob '
        'storage is not stated. Fine for this research, as an assumption; before distribution or product use, get a statement from Microsoft or replace this model.'),
    reference='Li et al. 2021, arXiv 2109.10282; stage 1 encoder, class token after the final norm, inputs inverted'))
register(SenseModel(
    'mel-spec-128', 'hearing', 'experiments.audio_frozen', 'mel128', 128,
    inputs='mono PCM waveform (n, T) float32 in [-1, 1] at 22,050 Hz',
    licence=Licence(
        'MIT (repository analytic DSP)', 'none (analytic deterministic mel-spectrogram filterbank; zero learned weights)',
        ('Davis & Mermelstein 1980 IEEE TASSP (Mel filterbank); Piczak 2015 ACM MM ESC-50',),
        'clear', '2026-11-30',
        'Pure analytic DSP frontend (32-band log-mel mean, std, 90th-percentile peak, and temporal delta RMS); '
        'zero learned parameters and zero text/speech/CLAP supervision.'),
    reference='Davis & Mermelstein 1980; analytic 32-band log-mel + temporal dynamics (128-d)'))
register(SenseModel(
    'spacy-en-sm-syntax', 'reading', 'experiments.ud_reading_frozen', 'parse_slate', 0,
    options={'clean_chat': False, 'batch_size': 256},
    inputs='UTF-8 English utterance or multi-sentence passage (str | list[str])',
    licence=Licence(
        'MIT (spacy/thinc + repository wrapper)',
        'MIT (explosion/spacy-models en_core_web_sm-3.8.0)',
        ('https://github.com/explosion/spacy-models/releases/tag/en_core_web_sm-3.8.0 (MIT; wheel sha256 1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85)',
         'https://huggingface.co/spacy/en_core_web_sm (MIT license field)'),
        'clear', '2026-12-01',
        'Frozen syntactic peripheral (tok2vec HashEmbed CNN + tagger + transition parser + rule lemmatizer; NER explicitly disabled for Rule #0 compliance). '
        'Zero static word embeddings (vocab.vectors.shape == (0, 0)), zero transformer/MLM pretraining. '
        'Note: underlying training treebank (OntoNotes 5 / ClearNLP) carries LDC data provenance; Explosion distributes the model weights under MIT.'),
    reference='Explosion spaCy en_core_web_sm-3.8.0 (MIT) + ClearNLP dependencies (Choi & Palmer 2012); emits structured ParseSlate (zero stored vectors)'))


def licences():
    """Every registered model's licence status, for reports and for a check before use outside research."""
    return {n: {'status': m.licence.status, 'weights': m.licence.weights, 'checked': m.licence.checked} for n, m in REGISTRY.items()}


class Sense:
    """Several loaded models of one sense, each input encoded once per model."""
    def __init__(self, names, device='cpu', chunk=64):
        self.names = tuple(names)
        self.encoders = {n: get(n).load(device, chunk) for n in self.names}

    def __call__(self, x):
        return {n: e(x) for n, e in self.encoders.items()}

    def describe(self):
        return {n: {**e.spec.describe(), 'cost': e.cost()} for n, e in self.encoders.items()}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def centred(z, c):
    """Subtract a centre, then back to unit length. A code at the centre stays zero, which a read can never match."""
    y = z - c
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)


def join(parts, weights=None):
    """Unit codes from n models joined as sqrt(n) [w_1 z_1, ..., w_n z_n]. Weights are scalars or one per row; by default 1/n each, which gives keys unit length.
    A query with weights w then has dot product sum_i w_i cos_i with a key."""
    n = len(parts)
    weights = [1. / n] * n if weights is None else weights
    w = lambda x: np.asarray(x, np.float32)[..., None] if np.ndim(x) else np.float32(x)
    return np.sqrt(float(n)) * np.concatenate([w(wi) * z for wi, z in zip(weights, parts)], -1).astype(np.float32)


class Joint:
    """How memory combines models: a fixed order of models, one key part each, and a centre per (model, group)."""
    def __init__(self, names):
        self.names = tuple(names)
        self.dims = {n: get(n).dim for n in self.names}
        self.centres = {n: {} for n in self.names}

    @property
    def width(self):
        return sum(self.dims.values())

    def set_centre(self, name, group, c):
        self.centres[name][group] = np.asarray(c, np.float32)

    def code(self, name, group, raw):
        """One model's raw codes as its key part: unit length, centred on the group's centre unless group is None."""
        return unit(raw) if group is None else centred(raw, self.centres[name][group])

    def key(self, codes, group, weights=None):
        """codes: {model: raw codes}. A model missing from codes gives a zero part (a model added after the key was written)."""
        rows = len(next(iter(codes.values())))
        parts = [self.code(n, group, codes[n]) if n in codes else np.zeros((rows, self.dims[n]), np.float32) for n in self.names]
        return join(parts, weights)


class Gate:
    """Per-query weights over models, from their raw unit codes: softmax of one linear layer. Trained with no labels: one view of an image should match
    another view of the same image better than other images, under the weighted similarity sum_i w_i cos_i of the centred codes. No balancing term,
    since inputs need not use the models equally."""
    def __init__(self, layer):
        self.layer = layer

    @classmethod
    def train(cls, raw, views, seed, steps=300, batch=512, lr=1e-2, temperature=.1):
        """raw: list of (n, d_i) raw unit codes of the first view, one per model. views: list of (2, n, d_i) centred codes of two views, one per model."""
        g = torch.Generator(device='cpu').manual_seed(seed)
        W = torch.nn.Linear(sum(r.shape[1] for r in raw), len(raw))
        with torch.no_grad():
            W.weight.copy_(.01 * torch.randn(W.weight.shape, generator=g, device='cpu'))
            W.bias.zero_()
        opt = torch.optim.Adam(W.parameters(), lr=lr)
        X = torch.as_tensor(np.concatenate(raw, 1))
        V = [(torch.as_tensor(v[0]), torch.as_tensor(v[1])) for v in views]
        n = len(X)
        for _ in range(steps):
            idx = torch.randperm(n, generator=g, device='cpu')[:batch].to(X.device)
            w = W(X[idx]).softmax(1)
            S = w[:, :1] * (V[0][0][idx] @ V[0][1][idx].T)
            for i in range(1, len(V)):
                S = S + w[:, i:i + 1] * (V[i][0][idx] @ V[i][1][idx].T)
            loss = Fn.cross_entropy(S / temperature, torch.arange(len(idx), device=X.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        W.requires_grad_(False)
        return cls(W), float(loss.detach())

    def __call__(self, raw):
        return self.layer(torch.as_tensor(np.concatenate(raw, 1))).softmax(1).detach().cpu().numpy()

    def parameters(self):
        return sum(p.numel() for p in self.layer.parameters())


class KeptMemory:
    """Memory over a growing set of centres that keeps what it holds when sight adapts (docs/sense-stable-v1-pilot.md).

    - Each fact is written under one centre, for key and value alike; units are partitioned by centre, so a write merges only with units in its own coordinates.
    - A read codes the query on every centre, scores each centre's units in that centre's coordinates, and takes the best unit; the value is decoded on the
      winning unit's centre.
    - With frozen_gate, each centre keeps the gate it opened with, so an unchanged query's score against an unchanged unit never changes when centres open
      or the gate is refitted. Without it, every centre uses the current gate.
    make_memory() returns a memory with write(z, v) or write_tagged(z, v, row), and arrays a, u, n and count h (src.sparse_local_memory.Memory, or a tagged one).
    values='coded' stores a target coded on the fact's centre (decode() compares it with candidates there); values='raw' stores the target's raw codes,
    concatenated in model order, so a value can be passed back to whatever reads those codes (docs/sense-memory-core-v1-design.md). Raw values are in the
    frozen models' own coordinates, so they are invariant to centres and gates by construction.
    Read cost: O(k d) to code a query on k centres plus O(h d) to score h units once; state: k centres, k gates when frozen, and the units."""

    def __init__(self, models, make_memory, frozen_gate=True, values='coded'):
        assert values in ('coded', 'raw')
        self.models, self.make_memory, self.frozen_gate, self.values = tuple(models), make_memory, frozen_gate, values
        self.centres, self.parts, self.gates, self.gate = [], [], [], None

    def open_centre(self, centre, gate):
        """centre: {model: raw centre vector}; gate: the gate refitted when this centre opened (it becomes the current gate too)."""
        self.centres.append({n: np.asarray(centre[n], np.float32) for n in self.models})
        self.parts.append(self.make_memory())
        self.gates.append(gate)
        self.gate = gate
        return len(self.centres) - 1

    def refit(self, gate):
        """A new current gate. Frozen centres keep theirs."""
        self.gate = gate

    def _parts(self, codes, j):
        rows = len(next(iter(codes.values())))
        return [
            centred(codes[n], self.centres[j][n][None])
            if n in codes
            else np.zeros((rows, len(self.centres[j][n])), np.float32)
            for n in self.models
        ]

    def _weights(self, g, codes):
        if g is None or any(n not in codes for n in self.models):
            return None
        w = g([unit(codes[n]) for n in self.models])
        return [w[:, i] for i in range(len(self.models))]

    def key(self, codes, j):
        return join(self._parts(codes, j))

    def write(self, cue, target, centre_ids, rows=None):
        """cue, target: {model: raw codes}; centre_ids: the centre of each fact (picked by its cue), used for both sides.
        Returns, for each fact written, (its index in this call, its centre, the units it went to)."""
        centre_ids = np.asarray(centre_ids)
        written = []  # (fact index in this call, centre, units it went to), so diagnostics can track what each unit took
        for j in np.unique(centre_ids):
            m = centre_ids == j
            z = self.key({n: cue[n][m] for n in self.models if n in cue}, j)
            if self.values == 'raw':
                v = np.concatenate([np.asarray(target[n][m], np.float32) for n in self.models], 1)
            else:
                v = self.key({n: target[n][m] for n in self.models if n in target}, j)
            mem = self.parts[j]
            units = []
            for i, (zi, vi) in enumerate(zip(z, v)):
                if rows is None:
                    units.append(mem.write(zi, vi))
                else:
                    units.append(mem.write_tagged(zi, vi, np.asarray(rows)[m][i]))
            written.extend((int(k), int(j), np.asarray(u)) for k, u in zip(np.flatnonzero(m), units))
        return sorted(written, key=lambda w: w[0])

    def scores(self, codes):
        """(q, h) scores against every unit, with the centre and index of each column."""
        blocks, cen, idx = [], [], []
        for j, mem in enumerate(self.parts):
            if not mem.h:
                continue
            g = self.gates[j] if self.frozen_gate else self.gate
            blocks.append(join(self._parts(codes, j), self._weights(g, codes)) @ mem.a[:mem.h].T)
            cen.append(np.full(mem.h, j))
            idx.append(np.arange(mem.h))
        return np.concatenate(blocks, 1), np.concatenate(cen), np.concatenate(idx)

    def read(self, codes):
        """Best unit per query: its centre, index within the centre, score, and value (mean content)."""
        S, cen, idx = self.scores(codes)
        b = S.argmax(1)
        c, i = cen[b], idx[b]
        value = np.stack([self.parts[cc].u[ii] / self.parts[cc].n[ii] for cc, ii in zip(c, i)])
        return {'centre': c, 'unit': i, 'score': S[np.arange(len(b)), b], 'value': value, 'column': b}

    def decode(self, read, candidates):
        """Index of the candidate each value matches best, with candidates coded on each read's winning centre (coded values only)."""
        assert self.values == 'coded', 'raw values are read by whatever takes the raw codes'
        Zc = {c: self.key(candidates, c) for c in np.unique(read['centre'])}
        return np.array([int((read['value'][r] @ Zc[c].T).argmax()) for r, c in enumerate(read['centre'])])

    def state_bytes(self):
        """Occupied and allocated bytes: every unit array (address sum c, address a, content sum u: float32; count n: int64), centres, and gates."""
        occ = alloc = 0
        for mem in self.parts:
            per = mem.c.itemsize * (mem.c.shape[1] + mem.a.shape[1]) + mem.u.itemsize * mem.u.shape[1] + mem.n.itemsize
            occ += mem.h * per
            alloc += mem.H * per
        cb = 4 * sum(sum(len(c[n]) for n in self.models) for c in self.centres)
        gb = 4 * sum(g.parameters() for g in (self.gates if self.frozen_gate else [self.gate]) if g is not None)
        return {'units_occupied': occ, 'units_allocated': alloc, 'centres': cb, 'gates': gb}
