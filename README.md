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

Weights are not in the repository: the three random forests are 154 MB and
APEX's checkpoints are 1.7 GB.

**1. Download the probes.** Get the three `.joblib` files from
[this Drive folder](https://drive.google.com/drive/folders/1SuOhmzFEHmxI3qnMksA57RDKioxRMdRW?usp=sharing) and put them in a `weights/` directory:

```
weights/
├── pcats_rf.joblib       101 MB
├── esm2_rf.joblib         31 MB
└── hyformer_rf.joblib     29 MB
```

Or let the package do both steps for you, which pulls the same folder:

```bash
uv run ampformer-ensemble fetch-weights
```

**2. Clone APEX** into the same directory:

```bash
uv run ampformer-ensemble fetch-weights --apex-only
```

That leaves:

```
weights/
├── pcats_rf.joblib
├── esm2_rf.joblib
├── hyformer_rf.joblib
└── apex/                 cloned from GitLab, 1.7 GB
```

**3. Check it found everything:**

```bash
uv run ampformer-ensemble status
```

The package looks for `$AMPFORMER_ENSEMBLE_WEIGHTS` first, then for a
`weights/` directory beside where you run it, then in
`~/.cache/ampformer-ensemble/weights`. Set the variable to keep them anywhere
else — useful on a cluster, where they belong on shared storage rather than in
a home directory:

```bash
export AMPFORMER_ENSEMBLE_WEIGHTS=/shared/storage/ampformer-weights
```

<details>
<summary>Scripted alternatives to step 1</summary>

```bash
# copy from a directory that already has them
uv run ampformer-ensemble fetch-weights --from-local /path/to/probes

# download from any plain HTTP location
uv run ampformer-ensemble fetch-weights --probes-url <base url>

# download straight from the shared Drive folder
uv run ampformer-ensemble fetch-weights --drive <folder link>
```

The Drive option needs the folder shared with "Anyone with the link". Drive
serves an HTML scan-warning page instead of the file for anything over about
100 MB, and `pcats_rf.joblib` is 101 MB, so this path goes through `gdown` and
checks every file for a pickle header before keeping it. Downloading manually
in a browser avoids that problem altogether, which is why it is the default
advice above.

</details>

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

`predict()` and `predict_matrix()` build a predictor on first call and reuse it.
To run on a GPU, or to switch members off, build one yourself and keep it:

```python
from ampformer_ensemble import EnsembleMIC

predictor = EnsembleMIC(device="cuda", apex_device="cuda", batch_size=256)
predictor.predict(sequences)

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
