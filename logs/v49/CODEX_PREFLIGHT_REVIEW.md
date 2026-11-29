PATCH_LIST

1. **Class IDs and truncation.** Worker 2 asserts one token per class and uses the same IDs for training and scoring. The full pretokenization pass aborts on cell overflow. The padded sequence length is logged without checking the model’s positional limit.
2. **Label leakage.** Detective scores the class from the preceding causal position. Storyteller scores features under both hypothetical classes. Neither scoring path reads the held-out label.
3. **A40 safety.** Worker 1 probes 1,000 queries, then scores chunks of 25,000. Its fallback holds two fitted caches at once and bypasses the probe.
4. **Subfold gate.** Scalar candidates fit Ridge and blend weights on `tr_sf`. For Field-24 and combos using it, globally cross-fitted LR scores on `tr_sf` can depend on labels from `va_sf`. Combo hygiene can also compare OOF scores against themselves.
5. **Launch budget.** The conditional 9,000-second dead-man alone costs $1.475 at $0.59/hr. A Worker 1 failure also stops the remaining workers under `pipefail`.

**Fixes**

- `worker_1_tabpfn35_f0.py` — Score in the same 1,000-row chunks used for the probe. Apply VRAM and runtime checks to each fallback bag, and release each fitted cache before starting the next.
- `step2_f0_gate.py` — Nest Field-24 LR cross-fitting inside each outer `tr_sf`, then refit on `tr_sf` to score `va_sf`. Use matching fitted pipelines for test hygiene and exclude combos from promotion until they have genuine test scores.
- `on_pod.sh` — Enforce pod teardown by 8,500 seconds from billing start through the launcher, including when the in-pod timer cannot arm. Record Worker 1 timeout or failure and continue to Workers 3 and 2.
