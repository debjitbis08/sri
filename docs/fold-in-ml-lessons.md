# Broader ML lessons for fold-in

2026-11-10. Research discussion following `set-new-entities-scale-long.md`.
No contract, implementation or experiment. These are interpretations and candidate
directions, not demonstrations that the cited methods solve this architecture.

## Sources and search record

Web searches on 2026-11-10: ResNet/degradation/identity mapping; SimCLR/projection
head; VICReg; MAML; maximally interfered retrieval; GEM; RotatE negative sampling;
Hamaguchi out-of-KB entities; DAgger. Also searched Zhang et al. on generalization,
DomainBed and multi-objective learning; these were not used to recommend a design.

### Reachability is different from expressivity

- **[read: introduction and §3.1]** [He et al., ResNet](https://arxiv.org/html/1512.03385v1):
  a deeper plain network can represent a shallower solution plus identities, yet
  training can perform worse. Residual parametrization improves optimization.
- **[read: local results]** With fixed norms and undetached mapping, BCE warm starts
  place all four copies; random starts plateau with failures. Successful placement
  is reachable in this representation, but not reliably from the tested random starts.
- **[analogy]** Make a working behavior the starting point for refinement. This
  motivates protecting BCE answers while improving mapping, rather than treating
  low mapping error as sufficient. It does not establish an identity shortcut for
  this model or explain its exact optimization geometry.
- **[derived]** Merely writing a directly optimized code as x = x_BCE + delta,
  with unconstrained delta and otherwise identical updates, is a coordinate
  translation and does not produce ResNet's architectural advantage. A meaningful
  change needs constraints, a different parametrization or a different learned map.

### The geometry used for a training loss need not be the geometry used by consumers

- **[abstract]** [Chen et al., SimCLR](https://proceedings.mlr.press/v119/chen20j.html)
  find that a nonlinear transformation between representations and contrastive
  loss improves learned representations.
- **[analogy]** Our one code is operator input, mapping target, candidate answer
  and source of type features. Their preferred geometries may conflict. Separate
  readouts could share entity information without enforcing identical coordinates.
- **[hypothesis]** A learned interface between roles could reduce this conflict.
  It would change the frozen architecture and must retain set composition and
  converse behavior; SimCLR establishes neither property.

### Agreement is not sufficient for useful representation

- **[abstract]** [Bardes et al., VICReg](https://arxiv.org/abs/2105.04906) separate
  agreement from variance and covariance controls to avoid collapse in image SSL.
- **[read: local results]** Undetached mapping reduces residuals while shrinking
  codes and damaging answers; fixing norms helps.
- **[derived]** Individual norm constraints prevent shrinking to zero but do not
  guarantee different entities remain distinguishable: identical unit vectors
  have nonzero norm and no between-entity diversity.
- **[analogy]** Measure distinction between entities and false-answer margins
  independently of mapping residual. This is not evidence that covariance
  regularization is needed or that diversity collapse caused current retention.

### Being trained to know is different from being trained to acquire knowledge

- **[abstract]** [Finn et al., MAML](https://proceedings.mlr.press/v70/finn17a.html)
  train parameters for good performance after a few adaptation steps on new tasks.
- **[abstract]** [Hamaguchi et al.](https://ijcai.org/proceedings/2017/250) train a
  GNN to embed unseen entities from auxiliary triples without retraining.
- **[analogy]** Jointly fitting old entities and operators does not explicitly
  train operators to admit independently fitted future codes. A base-training
  episode could withhold entities, introduce them from facts, and evaluate new
  answers plus old-answer retention. This changes the original frozen-base study.
- **[hypothesis]** Such training could learn an extensible space. Compare a simple
  support encoder before expensive differentiation through fitting, and hold out
  structures beyond repeated copies to test generalization. No guarantee here.

## Local repairs remain useful, but answer narrower questions

- **[abstract]** [MIR](https://arxiv.org/abs/1908.04742) replays memories predicted
  to be harmed by updates. **[read: §3 excerpt]** [GEM](https://papers.neurips.cc/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf)
  uses memory-loss inequalities. **[analogy]** Target queries at risk of new-answer
  intrusion; use an independent query pool and account for mining costs. A sampled
  loss constraint is not a guarantee on discrete answer-set retention.
- **[abstract]** [RotatE](https://arxiv.org/abs/1902.10197) uses self-adversarial
  negative sampling. **[analogy]** High-scoring false new candidates are informative
  negatives. Exclude legitimately changed answers; this is not testing RotatE.
- **[abstract]** [DAgger](https://proceedings.mlr.press/v15/ross11a.html) addresses
  sequential prediction where predictions alter later inputs. **[analogy]** Inspect
  actual intermediate query states before attributing C′ to gate distribution
  shift. C′ is specifically converse answering and converse chains, not a duplicate
  of T. No such failure cause has been established here.

The strategic question is whether introduction should remain an after-training
procedure or become a capability the base is trained to support. The immediate
working reference remains BCE followed by undetached mapping with class-assisted
norm constraints; it still fails retention and C′.
