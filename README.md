# Relational Core (working title)

A research project on learning relations: how a neural system can pick up relations from examples, compose
them, and keep learning without forgetting.

## Vision

A system that learns continually and understands the world through the relations between entities, while staying
small enough to run without specialised hardware.

## Where it stands

- An agent acts in small grid worlds. Objects, relations and skills are stored as numeric arrays, and relations are
  learned from examples.
- It recognises an unfamiliar object by the role it plays, plans over multi-step options, and learns from surprises.
- On development seeds it solved 300 of 396 episodes, against 264 for a standard MLP. Confirmation seeds are unrun.
- Side effects that involve several objects remain the main weakness, and results there vary strongly by seed.

## Next

- **A small toolkit of relational operations:** identity, converse, composition, union, intersection, complement and
  iteration, plus pair or event nodes for relations among more than two entities.
- **Choosing which rules to follow:** searching for a chain of relations that reaches a goal, and inducing a new
  relation from a few examples.
- **Analogy:** understanding new entities by how known relations act on them, apart from what they look like.
- **Connecting unrelated domains:** finding the shared structure between domains, with or without shared anchors.
- **Later:** consolidation and sleep, larger worlds and real senses.

## Further reading

- [Experiment index](docs/experiment-index.md): every study, its contract, results and how to reproduce it.
- [Architecture and next directions](docs/architecture-and-next-directions.md): the current architecture and the
  reasoning behind the next tracks.
- [Memory interface checkpoint](docs/memory-interface-checkpoint.md): what the latest line settled and what it left
  open.

## Setup

Requires Python >= 3.10.

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

Each study's run command is listed in the experiment index.

## License and Copyright

Copyright © 2026 Debjit Biswas. All rights reserved.

This repository is publicly available for viewing and scientific discussion. No license is granted to copy, modify,
redistribute, or commercially use the source code or documentation, except as permitted by applicable law or GitHub's
Terms of Service.

For permissions, please contact the repository owner.
