# Concept Modeling and Latent-Space Manipulation: Literature Assay and Research Guidance

**Date:** 2026-07-04  
**Scope:** current ML / mechanistic-interpretability / generative-model literature, emphasizing arXiv + primary conference / lab sources.  
**Question:** how should a research project represent, discover, validate, and manipulate human-meaningful concepts in latent space?

**Interactive guide:** [Concept Modeling + Latent Space: Interactive Guide](concept_modeling_latent_space_interactive_guide.html)

## Executive takeaways

1. **“Concept” is no longer one thing.** Current work uses at least five operational meanings: human-labeled bottleneck variable, linear direction/subspace, sparse dictionary feature, causal abstraction variable, and controllable generator edit. Treat these as complementary views, not mutually exclusive definitions.
2. **The cutting edge is shifting from named concept probes to discovered sparse features and causal circuits.** Sparse autoencoders (SAEs), transcoders, crosscoders, and attribution graphs are now the most active path toward locating machine-native concepts inside frontier models.
3. **Human interpretability and causal control diverge.** A feature can be nameable yet not causal; a causal feature can be hard to name; a concept bottleneck can leak non-concept information. Faithfulness needs intervention tests, not just readable labels.
4. **Linear directions work surprisingly often, but geometry matters.** Activation steering, CAVs, function vectors, LEACE, and concept sliders all exploit approximate linearity. Recent theory argues that “linear representation” depends on counterfactual semantics and the inner product / metric used.
5. **Best near-term research bet:** build a **hybrid concept workspace**: sparse feature discovery over frozen foundation-model latents + human/LLM naming + causal validation + explicit edit operators. Avoid betting everything on supervised CBMs or raw prompt-space control.

## Mental model: a concept object

For this project, represent a concept as a typed object, not just a vector:

```text
Concept := {
  name: optional human/LLM label,
  support: examples + counterexamples + generating prompts,
  representation: direction | subspace | sparse-feature set | bottleneck node | causal variable,
  location: model, layer(s), token/time positions, modality stream,
  semantics: natural-language description + known aliases/contrasts,
  causal_profile: measured effects under activation/weight/input interventions,
  edit_operator: add / subtract / project / ablate / clamp / compose,
  reliability: confidence, leakage score, off-target effects, OOD stability
}
```

This makes the key distinction explicit: **concept discovery** identifies candidate latent factors; **concept grounding** names/aligned them; **concept validation** tests causal role; **concept manipulation** defines safe, local edit operators.

## Landscape taxonomy

### 1. Concept activation vectors and linear probes

**Core idea.** Define a human concept by positive/negative examples, learn a direction in hidden-state space, then measure or intervene along that direction.

- TCAV introduced Concept Activation Vectors as human-friendly directions in a model’s internal state, with directional-derivative tests for class sensitivity ([Kim et al., 2018](https://proceedings.mlr.press/v80/kim18d.html)).
- The linear representation hypothesis asks when high-level concepts are represented as directions and how geometry should be defined; Park et al. formalize it using counterfactuals and a causal inner product ([Park et al., 2023](https://arxiv.org/abs/2311.03658)).
- LEACE gives a closed-form linear concept-erasure operator that makes a concept undecodable by any linear classifier while minimally changing representations under broad norms ([Belrose et al., 2023](https://arxiv.org/abs/2306.03819)).
- 2026 work continues to probe capacity and formal limits of linear representations ([How Many Features Can a Language Model Store Under the Linear Representation Hypothesis?](https://arxiv.org/html/2602.11246v1)).

**Usefulness.** Fast, simple, empirically strong baseline. Excellent for known binary or contrastive concepts.

**Limitations.** Linear probes can detect information that the model does not use; directions can entangle multiple semantics; erasure may remove decodability without removing causal use; metric choice changes the answer.

### 2. Concept Bottleneck Models (CBMs) and concept-space prediction

**Core idea.** Force prediction through human-understandable concepts: `x -> c -> y`.

- Original CBMs showed competitive task accuracy plus test-time human correction of predicted concepts ([Koh et al., 2020](https://arxiv.org/abs/2007.04612)).
- Post-hoc CBMs retrofit existing neural networks, often using multimodal models or external concept descriptions when direct concept labels are unavailable ([Yuksekgonul et al., 2022/ICLR 2023](https://arxiv.org/abs/2205.15480)).
- Label-Free CBMs avoid concept labels by using language/vision-language structure to construct concept bottlenecks at scale ([Oikarinen et al., 2023](https://arxiv.org/abs/2304.06129)).
- Zero-shot CBMs extend this logic using large concept banks and retrieval rather than task-specific training ([Zero-shot CBMs, 2025](https://arxiv.org/abs/2502.09018)).
- Newer branches include hierarchical label-free CBMs ([HIL-CBM, 2026](https://arxiv.org/abs/2604.02468)) and multimodal CBMs with dual concept bottlenecks across modalities ([Multimodal CBMs, 2026](https://arxiv.org/html/2606.19882v1)).

**Cutting-edge concern.** The field is now focused on **faithfulness** and **leakage**:

- “There Was Never a Bottleneck” argues ordinary CBMs do not ensure the bottleneck contains only concept information, undermining intervention semantics ([2025](https://arxiv.org/html/2506.04877v3)).
- Work on faithfulness of post-hoc CBMs argues downstream accuracy is insufficient; random or misaligned projections can look good while not faithfully representing concepts ([2026](https://arxiv.org/html/2606.30498v1)).
- A counter-current argues some leakage can improve predictive utility, so the right question is not “zero leakage” but controlled, measured leakage aligned with use case ([In Defense of Information Leakage, 2026](https://arxiv.org/html/2606.10669v1)).

**Usefulness.** Best when humans must inspect/intervene and concept vocabulary is domain-relevant: medicine, science, safety monitoring, debugging spurious correlations.

**Limitations.** Expensive labels, incomplete concept sets, concept dependency, leakage, brittle interventions, and the tendency to mistake readable explanations for causal ones.

### 3. Sparse dictionary features: SAEs, transcoders, crosscoders

**Core idea.** Neural representations are superposed; learn an overcomplete sparse basis whose active latents correspond more often to monosemantic features.

Key arc:

- SAEs were shown to recover more interpretable language-model directions than neuron baselines and to support finer causal analysis ([Cunningham et al., 2023](https://arxiv.org/abs/2309.08600)).
- OpenAI scaled k-sparse autoencoders to very large latent counts and introduced scaling/evaluation metrics; the paper reports a 16M-latent SAE on GPT-4 activations ([Gao et al., 2024](https://arxiv.org/abs/2406.04093)).
- Gemma Scope released open JumpReLU SAEs over many Gemma 2 layers/sub-layers, making systematic community experiments practical ([Lieberum et al., 2024](https://arxiv.org/abs/2408.05147)).
- Anthropic’s Claude 3 Sonnet work showed SAEs can extract interpretable features from production-scale models and be used for feature steering ([Anthropic, 2024](https://transformer-circuits.pub/2024/scaling-monosemanticity/)).
- Sparse feature circuits move from individual features to causal graphs of feature interactions ([Marks et al., 2024/ICLR 2025](https://arxiv.org/abs/2403.19647)).
- Transcoders approximate MLP computations with sparse, interpretable features and are better suited than plain SAEs for feature-to-feature circuit analysis ([Dunefsky et al., 2024](https://arxiv.org/abs/2406.11944)).
- Anthropic’s 2025 attribution-graph work uses cross-layer transcoders to trace prompt-specific computations through feature graphs ([Circuit Tracing, 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Biology of a Large Language Model, 2025](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)).
- Vision-language SAEs are now extending this paradigm beyond text; SAEs on CLIP/VLM representations improve monosemanticity and can steer multimodal outputs ([SAEs for VLMs, 2025](https://arxiv.org/html/2504.02821v3)).

**Cutting-edge nuance.** A 2025 position paper argues SAEs are stronger for discovering unknown concepts than for directly acting on known user-specified concepts ([Use SAEs to Discover Unknown Concepts, Not to Act on Known Concepts](https://arxiv.org/html/2506.23845v1)). SAE evaluation is also contested; robustness and monosemanticity benchmarks remain immature ([Evaluating SAEs for Monosemantic Representation, 2025](https://arxiv.org/html/2508.15094v1)).

**Usefulness.** Best current unsupervised path for discovering machine-native concepts; natural substrate for concept inventories and latent-space monitoring.

**Limitations.** Feature splitting, feature absorption, dead latents, layer locality, naming ambiguity, reconstruction error, unclear causal completeness, and uncertain transfer across models/modalities.

### 4. Representation engineering and activation steering

**Core idea.** Read and write high-level model states directly in activation space at inference time.

- Representation Engineering frames top-down “reading” and “control” of high-level states such as honesty or harmlessness ([Zou et al., 2023](https://arxiv.org/abs/2310.01405)).
- Activation Addition computes prompt-difference steering vectors and adds them during forward passes ([Turner et al., 2023](https://arxiv.org/abs/2308.10248)).
- Contrastive Activation Addition averages contrastive pairs to steer behaviors such as factuality or sycophancy while limiting capability degradation ([Panickssery et al., 2023/ACL 2024](https://arxiv.org/abs/2312.06681)).
- Function vectors show that in-context learned tasks can be condensed into causal internal vectors that trigger task behavior in new contexts ([Todd et al., 2023/ICLR 2024](https://arxiv.org/abs/2310.15213)).
- Feature-guided activation additions combine activation steering with SAE features for more interpretable steering vectors ([FGAA, 2025](https://arxiv.org/html/2501.09929)).

**Usefulness.** Rapid experiments; no weight updates; good for behavioral controls, ablations, and concept-operator prototypes.

**Limitations.** Layer/token placement matters; coefficients are brittle; steering can induce off-target style/capability shifts; success metrics often depend on model-graded evaluations; vectors may work behaviorally without being mechanistically faithful.

### 5. Vision-language concept spaces and open-vocabulary concepts

**Core idea.** Use CLIP/VLM spaces as semantically structured latent spaces where text labels, image regions, and concepts can align.

- SpLiCE decomposes CLIP embeddings into sparse nonnegative combinations of semantic concepts, enabling task-agnostic interpretability and concept editing ([Bhalla et al., 2024](https://arxiv.org/abs/2402.10376)).
- VLM concept discovery work shows concept prompts are shortcut-prone; robust discovery needs both visual discriminativeness and language mutual information ([Zang et al., 2024](https://arxiv.org/abs/2404.12652)).
- CLIP-grounded CBMs and concept localization methods are growing, but hallucinated concept detections and category-name bias remain key failure modes.

**Usefulness.** Strong bridge from human labels to model latents; useful for multimodal concept banks, data audits, spurious-correlation detection, and retrieval.

**Limitations.** CLIP’s text-image alignment is not a ground-truth ontology; it inherits web biases; prompt wording affects concept activation; concept presence can be hallucinated from class priors.

### 6. Generative-model latent editing

**Core idea.** Identify semantic directions or parameter edits in a generator, then move samples or weights along these directions.

- Diffusion models can expose semantic latent spaces such as h-space, with approximate linearity/consistency across timesteps ([Kwon et al., 2022](https://arxiv.org/abs/2210.10960)).
- Erased Stable Diffusion fine-tunes weights to remove named concepts, styles, or unsafe content rather than relying only on inference-time filtering ([Gandikota et al., 2023](https://arxiv.org/abs/2303.07345)).
- Unified Concept Editing applies closed-form edits to text-to-image diffusion models for scalable debiasing, style erasure, and moderation ([Gandikota et al., 2023/WACV 2024](https://arxiv.org/abs/2308.14761)).
- Concept Sliders learn low-rank LoRA directions for continuous, composable concept control in diffusion models ([Gandikota et al., 2023/ECCV 2024](https://arxiv.org/abs/2311.12092)).
- 2026 work continues this line with closed-form double-projection erasure ([Closed-Form Concept Erasure via Double Projections](https://arxiv.org/html/2604.10032v1)) and better semantic disentanglement in latent diffusion VAEs ([Send-VAE, 2026](https://arxiv.org/html/2601.05823v1)).

**Usefulness.** Mature testbed for concept manipulation because edits have visible consequences.

**Limitations.** Text prompt ≠ concept; erasure can suppress surface triggers while leaving latent capability; edits often trade target removal against collateral damage; concepts can re-emerge via paraphrases, composition, or adversarial prompts.

### 7. Causal representation learning and causal abstraction

**Core idea.** A concept should be a variable in an abstract causal model that faithfully summarizes lower-level neural computation.

- Causal abstraction formalizes when a high-level causal model is a faithful simplification of a neural network; this unifies interventions, path patching, concept erasure, SAEs, and activation steering under one language ([Geiger et al., 2023](https://arxiv.org/abs/2301.04709)).
- “Learning Interpretable Concepts” connects causal representation learning and foundation-model interpretability, proposing conditions under which concepts can be recovered from diverse environments ([Rajendran et al., 2024](https://arxiv.org/abs/2402.09236)).
- Causally Reliable CBMs structure the concept bottleneck according to real-world causal mechanisms and learn concept structure from observations + background knowledge ([C2BM, 2025](https://arxiv.org/abs/2503.04363)).

**Usefulness.** Best theoretical foundation for deciding whether manipulation is meaningful rather than merely cosmetic.

**Limitations.** Requires interventions/diverse environments or strong assumptions; hard to scale to high-dimensional foundation models; identifying the right abstraction level is itself a research problem.

## What is “cutting edge” in 2026?

### A. Concept discovery is becoming sparse, open-vocabulary, and model-internal

The frontier is not manually specifying 20 concepts and training a bottleneck. It is discovering thousands to millions of sparse features in internal activations, then naming, clustering, validating, and composing them. Open SAE releases (Gemma Scope), production-scale SAE studies, VLM SAEs, and circuit-tracing pipelines are the practical state of the art.

**Implication:** build tooling for feature dictionaries, not just concept labels.

### B. Concept manipulation is moving from single vectors to operators with collateral-damage metrics

Linear add/subtract remains a baseline, but strong systems now evaluate:

- targeted effect size,
- off-target degradation,
- reversibility,
- composability,
- robustness to paraphrase/OOD inputs,
- whether the target concept is suppressed, transformed, or merely hidden from a probe.

Diffusion sliders and UCE are the clearest examples; LEACE and activation steering provide analogous operators for representation spaces.

### C. Faithfulness is the central bottleneck

Readable concept activations are no longer enough. Modern papers repeatedly attack leakage, random-projection performance, hallucinated CLIP concepts, and probe-vs-use gaps. The bar is now:

1. concept decodability,
2. semantic alignment,
3. causal effect on outputs,
4. intervention predictability,
5. OOD stability,
6. bounded collateral damage.

### D. Causality is becoming the language of serious concept claims

If a project claims “the model represents concept C,” it should specify whether this means:

- C is linearly decodable,
- C is sparsely activated,
- C causally mediates a behavior,
- C is a node in an abstract causal model,
- editing C changes behavior while preserving non-C behavior.

These are different claims requiring different tests.

### E. Multimodal latent spaces are a major opportunity

VLMs and diffusion models make concept research experimentally rich because concepts can be expressed as text, image regions, generated counterfactuals, and activation features. Current work is still fragmented; a unified concept object spanning text/image/generator activations would be novel and useful.

## Recommended research direction

### Build a “Concept Graph Latent Workspace”

A strong project architecture:

1. **Backbone:** freeze one or more foundation models: LLM, CLIP/VLM, diffusion U-Net/DiT.
2. **Capture:** collect activations at selected layers, token/time positions, and modalities.
3. **Discover:** train or reuse SAEs / transcoders / sparse decompositions to identify machine-native features.
4. **Name:** map sparse features to human labels using top-activating examples, LLM-generated descriptions, CLIP/text retrieval, and contrastive examples.
5. **Ground:** attach concept supports: examples, counterexamples, prompt templates, image regions, nearest neighbor concepts, hierarchy links.
6. **Validate:** run causal tests: activation patching, feature clamping, ablation, LEACE-style erasure, counterfactual generation, OOD stress tests.
7. **Graph:** learn edges among concepts via co-activation, intervention effects, and known causal/domain structure.
8. **Manipulate:** implement edit operators over features/subspaces: scale, add, subtract, project out, clamp, compose, and conditional route.
9. **Audit:** report efficacy + side effects with standardized metrics.

### Minimal technical prototype

Start with one modality before generalizing.

**LLM prototype**

- Model: Gemma 2 + Gemma Scope SAEs.
- Dataset: contrastive concept pairs for behaviors or semantic topics.
- Methods: compare CAV/CAA vectors, SAE-feature selections, and LEACE projections.
- Metrics: steering success, perplexity/capability preservation, feature sparsity, off-target behaviors, intervention locality.
- Deliverable: concept object API + concept edit operators + report cards.

**VLM prototype**

- Model: CLIP/SigLIP + sparse concept decomposition or VLM SAE.
- Dataset: CUB, Waterbirds, CelebA, ImageNet subset, synthetic CLEVR-style controls.
- Methods: SpLiCE-like sparse decompositions + concept localization + intervention through downstream classifier or MLLM.
- Metrics: concept accuracy, localization IoU if available, spurious-correlation removal, OOD generalization.

**Diffusion prototype**

- Model: Stable Diffusion / SDXL / FLUX-like accessible model.
- Methods: concept sliders vs UCE/erasure vs latent h-space edits.
- Metrics: CLIP target score, identity/content preservation, LPIPS/FID-like quality, user/rater preference, adversarial prompt robustness.

### Evaluation suite: non-negotiable checks

For every concept `c`, measure:

| Axis | Question | Candidate metric |
|---|---|---|
| Decodability | Can `c` be read from latents? | probe AUC / mutual information / calibration |
| Alignment | Does `c` mean what label says? | top activations, human/LLM agreement, counterexamples |
| Causality | Does changing `c` change target behavior? | activation patching, ablation, mediation effect |
| Locality | Does changing `c` avoid unrelated changes? | off-target eval, representation distance, task retention |
| Robustness | Does `c` persist OOD/paraphrase/domain shift? | held-out prompts/datasets, adversarial variants |
| Composability | Can `c1 ∘ c2` be predicted from individual edits? | additive-effect error, interaction terms |
| Leakage | Does concept channel carry non-concept task info? | residual predictability, random-projection baseline, concept erasure audit |
| Human utility | Does concept help users debug/control? | intervention study, time-to-fix, corrected error rate |

## Open problems worth targeting

1. **Concept identity across layers/models/modalities.** When are two features “the same concept”? Crosscoders and representation alignment are promising but unresolved.
2. **Granularity control.** Concepts form hierarchies: “animal” → “bird” → “striped wing.” Flat bottlenecks are inadequate.
3. **Feature naming reliability.** LLM-generated labels are useful but can hallucinate. Need adversarial counterexamples and calibrated uncertainty.
4. **Causal completeness.** Sparse dictionaries may explain selected behavior but miss attention mechanisms, residual errors, or distributed effects.
5. **Intervention semantics.** Adding a vector, clamping a feature, and projecting out a subspace are different interventions; they need formal semantics.
6. **Dynamic concepts.** Concepts may be context-dependent trajectories, not static directions: token position, layer, timestep, and modality all matter.
7. **Safe manipulation.** Erasure/editing can cause capability loss or hidden residual capability. Need red-team evaluation and paraphrase robustness.
8. **Benchmarks with ground truth.** Synthetic worlds remain essential for causal truth; natural datasets test ecological validity; both are needed.

## Practical recommendations

- **Do not start with a custom CBM unless concept labels are central to the domain.** Start post-hoc over a strong frozen encoder.
- **Use at least three concept representations in parallel:** contrastive linear vector, sparse feature set, and causal intervention profile.
- **Treat SAEs as discovery tools first.** Use them to propose candidate concepts; validate known concepts with targeted probes/interventions.
- **Make leakage visible rather than pretending it is absent.** Report residual task information carried by concept channels.
- **Prefer concept subspaces/feature sets over single axes** for non-binary or hierarchical concepts.
- **Use generated counterfactuals aggressively.** For VLM/diffusion, counterfactual generation is the cheapest path to concept stress tests.
- **Record failed edits.** Failures reveal entanglement and are more scientifically useful than cherry-picked sliders.
- **Separate naming from control.** A concept can be controllable before it has a perfect name; a name can be fluent before it is controllable.

## Suggested reading order

1. TCAV — concept directions and sensitivity ([Kim et al., 2018](https://proceedings.mlr.press/v80/kim18d.html)).
2. CBM original + PCBM + Label-Free CBM ([Koh 2020](https://arxiv.org/abs/2007.04612), [Yuksekgonul 2022](https://arxiv.org/abs/2205.15480), [Oikarinen 2023](https://arxiv.org/abs/2304.06129)).
3. Linear representation hypothesis + LEACE ([Park 2023](https://arxiv.org/abs/2311.03658), [Belrose 2023](https://arxiv.org/abs/2306.03819)).
4. SAE foundations + scaling + Gemma Scope ([Cunningham 2023](https://arxiv.org/abs/2309.08600), [Gao 2024](https://arxiv.org/abs/2406.04093), [Lieberum 2024](https://arxiv.org/abs/2408.05147)).
5. Circuit tracing / attribution graphs ([Anthropic 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)).
6. Activation steering and function vectors ([Turner 2023](https://arxiv.org/abs/2308.10248), [Panickssery 2023](https://arxiv.org/abs/2312.06681), [Todd 2023](https://arxiv.org/abs/2310.15213)).
7. Concept sliders / UCE / diffusion latent spaces ([Kwon 2022](https://arxiv.org/abs/2210.10960), [UCE 2023](https://arxiv.org/abs/2308.14761), [Concept Sliders 2023](https://arxiv.org/abs/2311.12092)).
8. Causal abstraction + causal concept learning ([Geiger 2023](https://arxiv.org/abs/2301.04709), [Rajendran 2024](https://arxiv.org/abs/2402.09236), [C2BM 2025](https://arxiv.org/abs/2503.04363)).

## Bibliography / source map

### Foundations and concept explanations

- Kim et al. 2018. “Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV).” ICML/PMLR. https://proceedings.mlr.press/v80/kim18d.html
- Koh et al. 2020. “Concept Bottleneck Models.” https://arxiv.org/abs/2007.04612
- Yuksekgonul et al. 2022. “Post-hoc Concept Bottleneck Models.” https://arxiv.org/abs/2205.15480
- Oikarinen et al. 2023. “Label-Free Concept Bottleneck Models.” https://arxiv.org/abs/2304.06129
- Zero-shot Concept Bottleneck Models. 2025. https://arxiv.org/abs/2502.09018
- HIL-CBM. 2026. https://arxiv.org/abs/2604.02468
- Multimodal Concept Bottleneck Models. 2026. https://arxiv.org/html/2606.19882v1
- “There Was Never a Bottleneck in Concept Bottleneck Models.” 2025. https://arxiv.org/html/2506.04877v3
- “On the Faithfulness of Post-Hoc Concept Bottleneck Models.” 2026. https://arxiv.org/html/2606.30498v1
- “In Defense of Information Leakage in Concept-based Models.” 2026. https://arxiv.org/html/2606.10669v1

### Sparse features and mechanistic interpretability

- Cunningham et al. 2023. “Sparse Autoencoders Find Highly Interpretable Features in Language Models.” https://arxiv.org/abs/2309.08600
- Gao et al. 2024. “Scaling and evaluating sparse autoencoders.” https://arxiv.org/abs/2406.04093
- Lieberum et al. 2024. “Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2.” https://arxiv.org/abs/2408.05147
- Anthropic 2024. “Extracting Interpretable Features from Claude 3 Sonnet.” https://transformer-circuits.pub/2024/scaling-monosemanticity/
- Marks et al. 2024. “Sparse Feature Circuits.” https://arxiv.org/abs/2403.19647
- Dunefsky et al. 2024. “Transcoders Find Interpretable LLM Feature Circuits.” https://arxiv.org/abs/2406.11944
- Anthropic 2025. “Circuit Tracing: Revealing Computational Graphs in Language Models.” https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Anthropic 2025. “On the Biology of a Large Language Model.” https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- “Use Sparse Autoencoders to Discover Unknown Concepts, Not to Act on Known Concepts.” 2025. https://arxiv.org/html/2506.23845v1
- “Evaluating Sparse Autoencoders for Monosemantic Representation.” 2025. https://arxiv.org/html/2508.15094v1
- “Sparse Autoencoders Learn Monosemantic Features in Vision-Language Models.” 2025. https://arxiv.org/html/2504.02821v3

### Linear geometry, erasure, and steering

- Belrose et al. 2023. “LEACE: Perfect linear concept erasure in closed form.” https://arxiv.org/abs/2306.03819
- Park et al. 2023. “The Linear Representation Hypothesis and the Geometry of Large Language Models.” https://arxiv.org/abs/2311.03658
- Zou et al. 2023. “Representation Engineering: A Top-Down Approach to AI Transparency.” https://arxiv.org/abs/2310.01405
- Turner et al. 2023. “Steering Language Models With Activation Engineering.” https://arxiv.org/abs/2308.10248
- Panickssery et al. 2023. “Steering Llama 2 via Contrastive Activation Addition.” https://arxiv.org/abs/2312.06681
- Todd et al. 2023. “Function Vectors in Large Language Models.” https://arxiv.org/abs/2310.15213
- “Interpretable Steering of Large Language Models with Feature Guided Activation Additions.” 2025. https://arxiv.org/html/2501.09929
- “How Many Features Can a Language Model Store Under the Linear Representation Hypothesis?” 2026. https://arxiv.org/html/2602.11246v1

### Multimodal / generative latent concepts

- Bhalla et al. 2024. “Interpreting CLIP with Sparse Linear Concept Embeddings (SpLiCE).” https://arxiv.org/abs/2402.10376
- Zang et al. 2024. “Pre-trained Vision-Language Models Learn Discoverable Visual Concepts.” https://arxiv.org/abs/2404.12652
- Kwon et al. 2022. “Diffusion Models already have a Semantic Latent Space.” https://arxiv.org/abs/2210.10960
- Gandikota et al. 2023. “Erasing Concepts from Diffusion Models.” https://arxiv.org/abs/2303.07345
- Gandikota et al. 2023/2024. “Unified Concept Editing in Diffusion Models.” https://arxiv.org/abs/2308.14761
- Gandikota et al. 2023/2024. “Concept Sliders: LoRA Adaptors for Precise Control in Diffusion Models.” https://arxiv.org/abs/2311.12092
- “Closed-Form Concept Erasure via Double Projections.” 2026. https://arxiv.org/html/2604.10032v1
- “Boosting Latent Diffusion Models via Disentangled Representation Alignment.” 2026. https://arxiv.org/html/2601.05823v1

### Causal concepts and broad latent-space framing

- Geiger et al. 2023. “Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability.” https://arxiv.org/abs/2301.04709
- Rajendran et al. 2024. “Learning Interpretable Concepts: Unifying Causal Representation Learning and Foundation Models.” https://arxiv.org/abs/2402.09236
- De Felice et al. 2025. “Causally Reliable Concept Bottleneck Models.” https://arxiv.org/abs/2503.04363
- Yu et al. 2026. “The Latent Space: Foundation, Evolution, Mechanism, Ability, and Outlook.” https://arxiv.org/html/2604.02029v1
