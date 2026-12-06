# D2 public replication update

Paper: **Input Sensitivity or Context Value? Auditing Parent-Comment Review in LLM Hate Speech Moderation**

- [Current English manuscript](paper/manuscript-en.pdf) and [LaTeX source](paper/english)
- [Earlier Chinese manuscript](paper/manuscript-zh.pdf) and [source](paper/chinese)
- [Consolidated experiment report](reproduction/followup/experiment_report.md) and [follow-up evidence](reproduction/followup/)
- [Full pipeline and pinned CPU environment](reproduction/README.md)

Neutral filler produced decision changes on all four models' own frozen CAD lists. At equal error costs, three models improved relative to the same-batch target-only rerun. The exploratory matched-flip comparison did not distinguish filler from near-threshold flipping at the matched counts. Across four models and four cost ratios, no multiplicity-adjusted interval favored adding 655 parent-review calls.

## Verify the research artifacts without a GPU

Use Python 3.10 or 3.11 from the repository root.

~~~sh
python -m pip install -r reproduction/requirements-cpu.txt
python d2_experiment/replay_public.py
python d2_experiment/replay_followup.py
~~~

The two scripts verify the historical analyses and the four-model follow-up, respectively. The follow-up checks frozen-list C4 and matched-flip results and refits the nested shared-threshold policies. See the [follow-up guide](reproduction/followup/README.md) for coverage and input provenance. The full inference pipeline obtains original datasets and checkpoints from the [upstream sources](reproduction/README.md).
