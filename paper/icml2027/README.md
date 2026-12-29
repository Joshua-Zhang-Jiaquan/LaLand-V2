# Anonymous ICML 2027 working draft

[Compiled working draft](main.pdf) · [Figure generator](figure.py)

The draft has not been submitted. The review footer comes from the official template. The manuscript reports development and synthetic measurements only. The paired development results cover routing, the frozen reader, a protected-search H100 replay, six state comparisons, a four-cell H/L decoder comparison and five frozen prefix interventions at one training seed. Confirmation remains outside this draft. Human verification and a final anonymity review are pending. No submission or release is authorized by this directory.

## Build and review

Use the [ICML 2027 call](https://icml.cc/Conferences/2027/CallForPapers), [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions), [generative AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) and [official style bundle](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). The review draft uses the anonymous default mode. The official styles are external dependencies. In a clean build directory copy the TeX files, bibliography and results directory, then extract the official style and bibliography style beside main.tex.

| Artifact | SHA-256 |
|---|---|
| icml2027.zip | c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31 |
| icml2027.sty | ae6767d55ac414ed7dcfa51d6c2cd14e4a29ca19f02e9d300e60549639905844 |
| icml2027.bst | 0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764 |

    pdflatex -halt-on-error main.tex
    bibtex main
    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error main.tex

Confirm eight main pages or fewer, all body floats before the references, a legible bibliography and an appendix in the same PDF. Check embedded metadata, anonymous author block, links, figures and supplementary material. Revisit the impact and AI disclosure statements after any substantive changes. Human authors must verify the full research record and the precise scope of all AI assistance.

## Results interface

Run `python state_records.py --render` to reproduce the state section, its appendix table and Figure 3. The source pins cover six frozen endpoint reports, six paired trajectories, the teacher preparation receipt and the CPU initialization replay. The lexical endpoint is shared with the routing insert. Figure 3 uses one versus two applications of the same cell (S31 and S21). Matplotlib 3.9.2 rendered the archived PDF and SVG. The checker pins their exact bytes. Inspect changed renderings before updating the figure hashes.

The first trainer-clock crossing and the equal-exposure endpoint use different checkpoints. The table uses each trainer's exit hours, adding the separately measured pre-save teacher charge to both dependent recipes. The finalist clock uses the pre-save student crossing and follows a distinct rule. These comparisons remain exploratory.

Run `python decoder_records.py --render` for the decoder and prefix inserts. This step needs Python 3.10+ and the standard library. It reads the nine additional public inputs in results/decoder.sha256 and shares six reports, the S21 versus S17 trajectory and the initialization audit with the state renderer. It recomputes all 147 H/L factorial point estimates from aggregate cell means, checks the 84 simple contrasts and intervals against the paired trajectories, and verifies the native prefix replay against the original aggregate outcomes in each domain. Joint bootstrap limits come from the pinned factorial and prefix records. Marginal intervals alone cannot reproduce them. To repeat the public checks from this directory, run

    python decoder_records.py --render
    python -m unittest -q test_decoder_records
    python verify.py

The independent graph check uses NumPy and runs with `PYTHONPATH=../../experiments/icml2027 python -m factorial_dev.verify ../../results/icml2027/screens/factorial-hl.json`. Changes to the H/L subset, decoder order, checkpoint clock, trained depth or document inventory require a separate review. A completed three-factor design would need its own pinned full aggregate and a new generated appendix insert. Keep the four-cell exploratory analysis, caption and contrasts intact when adding that comparison.

The main file loads results/phase_a.tex, results/routing.tex, results/state.tex and results/decoder.tex. The appendix loads results/state_detail.tex and results/decoder_detail.tex. Regenerate the second insert and Figure 2 with `python screen_records.py --render` from this directory. The template uses the inputs listed in results/routing.sha256. The generated table and figure should be checked against the originals before uploading a PDF. Run `python paper/icml2027/figure.py` at the repository root to regenerate the single-column figure in results/phase_a.pdf. It plots the wrong-minus-correct masked loss and paired 95% intervals for A-128, B-128 and B-4736 from the three diagnostic aggregates. The horizontal axis includes zero. Increasing positive values favor correct pages. The plot excludes identifying metadata. The pilot section compiles without its figure.

Run this check from this directory after integration with the published aggregate directory.

    python verify.py --phase-a ../../results/icml2027/phase-a

The checker reads 11 pilot aggregates, one synthetic order probe and 36 additional unique records, verifies their hashes, reconstructs every measured table row, and checks pilot identities, counts, abstract effect sizes, bibliography keys and cross-references. It does not reproduce the original per-document resampling, verify all prose or replace PDF review. Update pins only after independently verifying changed records. Keep aggregate hashes and this working log out of an anonymous supplement if they could identify the source.

| Evidence | Aggregate files | Scope |
|---|---|---|
| Suffix loss and context benefit | score-pilot.json | A/B step 128 at equal positions, B step 4,736 as later follow-up |
| Single-key routing and interventions | diag-a128.json, diag-b128.json, diag-b4736.json, paired-pilot.json | Paired development documents, masked answer loss |
| Plan reset | attention-b4736.json | Overlapping CPU replay, analyzed separately |
| Linked causal answers | score-pilot.json | Per-token loss, per-query exact, per-page retrieval |
| Synthetic supervision | tiny-gain.json, tiny-evidence.json, tiny-loop.json | Deliberately simple repeated targets |
| Synthetic pointer | tiny-copy.json, tiny-copy-loop.json | Fixed-weight head ablation and shifted pages |
| Pilot boundary | endpoint-8834.json, score-pilot-16k.json | End of the original 16K curriculum |
| Objective | objectives.json, score-objectives.json | Selection and later independent serial replay |
| Route and pointer | anchor.json and four component reports | Complete evidence and generation on the same 512 linked questions |
| Protected pair | conditional-coverage.json, conditional-cpu.json and conditional-h100.json | Reconcile input and checkpoint digests, then pair losses and generation within each backend |
| State depth | trajectory-31-21.json and both endpoints | Matched parameter count, training exposure and early alarm with overshoot |
| Other state recipes | trajectory-21-17.json, trajectory-22-21.json, trajectory-23-21.json, trajectory-24-22.json, trajectory-24-23.json and corresponding endpoints | Local, persistent and latent interventions |
| Decoder and cell | factorial-hl.json, trajectory-25-17.json, trajectory-26-21.json, trajectory-26-25.json, S25 and S26 reports | Shared document draws and exploratory contrasts at fixed positions and first alarms |
| Clock accounting | timing-hl.json and state-clocks.json | Steady training, validation plus synchronization, pre-save endpoints, trainer exit and allocation |
| Prefix intervention | prefix-order.json | Native masked checkpoints only, 256 natural continuations and 32 distant binding trials |
| Teacher charge | teacher-clock.json | Match both student reports and the frozen step-128 teacher |
| Initialization | [initial_weights/cpu.json](../../experiments/icml2027/initial_weights/cpu.json) | Reconstructed named tensors and recipe digests on CPU. Original GPU initialization was unavailable for comparison. |

The procedural label Initial counts fully masked top-1 choices at slot zero. The predicted answer is scored after the full reveal. The reported CPU BF16 pointer-route comparison uses CPU baselines throughout. The hardware reader replacement stays paired on H100s. The early one-hour alarms include validation overshoot and do not qualify for finalist selection.

The [four-distinct-token probe](../../experiments/icml2027/architecture/BINDING.md) is pinned directly in verify.py.

After replacing results, revisit the abstract, conclusion and limitations. The prospective tests follow the research plan. No result here supports robust long-distance generation, the superiority of any hierarchy, a general gain from iteration, a matched cost advantage, scaling or a comparison against a larger external model. Keep confirmation data sealed until protocol lock and defer submission pending matched confirmation, independent long-range evidence and transfer replication.
