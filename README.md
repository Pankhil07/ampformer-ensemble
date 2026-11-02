# AMPFormer-ensemble

Predicts minimum inhibitory concentration (MIC) of antimicrobial peptides
against 11 clinically relevant bacterial strains.

The ensemble has four members, aggregated on the pMIC scale:

| Member | Representation | Model |
| --- | --- | --- |
| `pcats_rf` | modlamp pepCATS cross-correlation + global descriptors | random forest |
| `esm2_rf` | ESM2 650M embeddings (`shukla_group_peptide_650M`) | random forest |
| `hyformer_rf` | Hyformer embeddings (`peptides_34M`) | random forest |
| `apex` | APEX's own deep ensemble (40 models) | — |

Members are combined as `mean - 0.5 * std`, so peptides the members disagree
about are scored conservatively rather than optimistically.

## Install

```bash
git clone https://github.com/Pankhil07/ampformer-ensemble
cd ampformer-ensemble
uv sync
```

## Get the weights

Nothing needs doing: the first prediction downloads whatever is missing. The
probes come from the [`Pankhil07/ampformer-ensemble-weights`][hf] model
repository on Hugging Face (161 MB, pinned to the `v1` tag) and APEX is cloned
from GitLab (1.7 GB), both into `~/.cache/ampformer-ensemble/weights`.

[hf]: https://huggingface.co/Pankhil07/ampformer-ensemble-weights

To fetch them up front instead — on a cluster, where the compute node may have
no outbound network and the login node does:

```bash
uv run ampformer-ensemble fetch-weights
uv run ampformer-ensemble status
```

That leaves:

```
weights/
├── pcats_rf.joblib       101 MB
├── esm2_rf.joblib         31 MB
├── hyformer_rf.joblib     29 MB
└── apex/                 cloned from GitLab, 1.7 GB
```

The package looks for `$AMPFORMER_ENSEMBLE_WEIGHTS` first, then for a
`weights/` directory beside where you run it, then in
`~/.cache/ampformer-ensemble/weights`. Set the variable to keep them anywhere
else — useful on a cluster, where they belong on shared storage rather than in
a home directory:

```bash
export AMPFORMER_ENSEMBLE_WEIGHTS=/shared/storage/ampformer-weights
```

Turn the automatic download off with `EnsembleMIC(auto_fetch=False)`, or
`predict --no-auto-fetch` on the command line. A missing file then raises
instead of reaching for the network. The SLURM scripts set `HF_HUB_OFFLINE=1`,
which has the same effect for the Hugging Face download.

If the model repository is private, log in once with `hf auth login`, or set
`$HF_TOKEN` in the environment. Point the package at a different repository
with `$AMPFORMER_ENSEMBLE_HF_REPO` or `fetch-weights --hf-repo <id>`.

<details>
<summary>Other sources for the probes</summary>

```bash
# copy from a directory that already has them
uv run ampformer-ensemble fetch-weights --from-local /path/to/probes

# download from any plain HTTP location
uv run ampformer-ensemble fetch-weights --probes-url <base url>

# the shared Drive folder, which predates the Hugging Face repository
uv run ampformer-ensemble fetch-weights --drive
```

The Drive option needs the folder shared with "Anyone with the link". Drive
serves an HTML scan-warning page instead of the file for anything over about
100 MB, and `pcats_rf.joblib` is 101 MB, so this path goes through `gdown`.
Every source checks each file for a pickle header before keeping it, whichever
way it arrived.

</details>

## Reproducing a score

Downloads are pinned to the `v1` tag of the weights repository, which does not
move. Pinning the code alongside it fixes the whole prediction:

```bash
git checkout weights-v1
uv sync
```

## Use

```python
from ampformer_ensemble import predict

predict(["GIGKFLHSAKKFGKAFVGEIMNS", "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"])
```

One row per sequence:

| column | meaning |
| --- | --- |
| `sequence`, `length` | the input |
| `geomean_mic_uM` | geometric mean MIC in µM across all 11 strains |
| `n_active_strains` | how many strains fall below 32 µM |
| `n_strains` | 11 |
| `<strain> (uM)` | per-strain MIC in µM, one column per strain |

Change the activity cutoff with `predict(seqs, active_threshold_um=16)`.

For a plain array instead, `(len(sequences), 11)` µM in `TARGETS` order:

```python
from ampformer_ensemble import predict_matrix, TARGETS

predict_matrix(["GIGKFLHSAKKFGKAFVGEIMNS"])   # -> np.ndarray, shape (1, 11)
```

## Running on a GPU

Both default to CPU, even on a machine with a GPU, so that the same input
gives the same numbers wherever it runs. You have to ask:

```python
predict(sequences, device="cuda", apex_device="cuda")
predict_matrix(sequences, device="cuda", apex_device="cuda")
```

Any keyword other than `active_threshold_um` configures the predictor. On a
machine with a GPU you did not ask to use, a warning says so.

`predict()` and `predict_matrix()` keep one process-wide predictor and reuse
it, rebuilding only when the configuration changes -- so repeating the call
above costs nothing, but alternating between `device="cuda"` and the default
reloads every member each time. For anything beyond a one-off, hold a
predictor yourself:

```python
from ampformer_ensemble import EnsembleMIC

predictor = EnsembleMIC(device="cuda", apex_device="cuda", batch_size=256)
predictor.predict(sequences)
```

Only the ESM2 and Hyformer featurizers move to the GPU. The pepCATS
descriptors and all three random forests are CPU work either way, so expect
the transformer time to disappear rather than the whole run to scale.

Members can also be switched off:

```python
EnsembleMIC(include_probes=False)   # APEX alone
EnsembleMIC(include_apex=False)     # the three random forests alone
```

Both reduced forms keep the same targets, scale and output format, so their
results are directly comparable to a full run.

## Command line

```bash
uv run ampformer-ensemble predict peptides.fasta -o predictions.csv
uv run ampformer-ensemble predict - --device cuda < peptides.txt
```

Input is a FASTA file, one sequence per line, or `-` for stdin.

## Notes on the inputs

- Only the 20 standard amino acids are accepted; anything else raises.
- Sequences shorter than 3 residues raise — the pepCATS cross-correlation needs
  at least that many.
- Sequences longer than 50 residues warn: APEX's encoder truncates them, so that
  member sees only the first 50. The other three members see the whole peptide.
- Duplicate sequences are predicted once and the result broadcast back.

## Scale

Internally everything is pMIC, i.e. `-log10(MIC in M)`, which is the scale the
members were trained on and the scale they are averaged on. The reported µM
values are `10 ** (6 - pMIC)`, APEX's convention. The geometric mean over
strains is therefore `10 ** (6 - mean pMIC)`.

## Running the models

Loading all four members needs a lot of memory; run on a compute node, not a
login node. `slurm/predict.sh` is a starting point.

## Targets

```
A. baumannii ATCC 19606          P. aeruginosa PA14
E. coli ATCC 11775               S. aureus ATCC 12600
E. coli AIC221                   S. aureus ATCC BAA-1556 - MRSA
E. coli AIC222 - CRE             E. faecalis ATCC 700802 - VRE
K. pneumoniae ATCC 13883         E. faecium ATCC 700221 - VRE
P. aeruginosa PAO1
```

The first seven are Gram-negative, the last four Gram-positive; see
`GRAM_NEGATIVE_TARGETS` and `GRAM_POSITIVE_TARGETS`.

## Credits

APEX is by the Machine Biology Group and is fetched unmodified from
[gitlab.com/machine-biology-group-public/apex](https://gitlab.com/machine-biology-group-public/apex).
The random-forest members were trained in the `ampformer` research codebase.
