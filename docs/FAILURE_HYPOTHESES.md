# SmolVLA failure hypotheses

Use these as experiment decisions, not as conclusions from a single plot.

| Hypothesis | Observe | Figure / report field | Supporting pattern | Next experiment |
|---|---|---|---|---|
| Action chunk is too long / replanning is sparse | tail drift, overlap MAE, boundary delta | chunk heatmaps, `chunk_*` features | later chunk actions disagree more; failures rise at long open-loop intervals | compare replan 5/10/20/50 with matched seeds |
| Image orientation or view mapping is wrong | raw vs adapter frames; view ablation | `raw_vs_transformed`, contact sheet | flipped scene or one view ablation has unexpectedly no effect | fix mapping/flip, then replay fixtures |
| State normalization/layout is wrong | state range and action range | distribution-shift report | eval values outside train range or abrupt saturation | verify 8-D construction and exported normalizer |
| Action scaling is wrong | action norms/saturation | action timelines/distributions | near-zero commands or repeated clipping | check delta action unit and postprocessor |
| Grasp timing fails | first close vs object motion/distance | gripper timeline, taxonomy | close occurs far from object; repeated close/open | re-label data or tune replan / gripper handling |
| Oscillation or excessive rotation | sign flips, jerk, cumulative rotation | action/rotation/jerk figures | alternating directions or large rotation before approach | compare smoothing or shorter replans offline |
| Approach / transport fails | EEF-object and object-target distance (privileged) | progress curves when state is available | no approach vs approach then no transport | separate data/task or camera ablation experiments |
| Visual perturbation sensitivity | chunk MAE/cosine under variants | offline sensitivity outputs | small brightness/shift changes action strongly | augmentation or transform audit |
| Inference latency harms control | p95 `/act`, replan timing | timeline and report summary | slow replans coincide with failures | profile GPU, precision, chunk interval |

Collision timing is interpreted only from the evaluation-compatible displacement
proxy or simulator state. It is never treated as a policy input.
