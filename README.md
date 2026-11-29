# Unsupervised modelling for functional category induction

Research code accompanying Mila Marcheva-Nash's PhD thesis, based on Percy
Liang's Unsupervised NLP Modeling Toolkit 1.1. The thesis experiments use HMMs
with English and Bulgarian morphemically tokenised input, developmental staging,
priming and gradual unlocking. The original toolkit documentation, copyright
and research/education licence are retained in [README](README).

## Data and saved results

- **English FCI:** [Hugging Face release](https://huggingface.co/datasets/milamarcheva/morphemically_tokenised_english_cds).
  The ordered/shuffled `sample-data/sents_Brown_*_plusTest.raw` files contain
  295,245 training rows followed by 1,450 evaluation rows. Gold labels are in
  [sample-data/en_categoryinduction_gold/all_tags.txt](sample-data/en_categoryinduction_gold/all_tags.txt).
  See the [source credits and CC BY-NC-SA 4.0 notice](sample-data/en_categoryinduction_gold/NOTICE.md).
- **Bulgarian FCI:** [gold labels and annotation guidelines](sample-data/bg_categoryinduction_gold/)
  cover 350 evaluation utterances. The historical training streams contain
  book-derived text and are excluded from the current public tree; see
  [data access and provenance](sample-data/bg/README.md).
- **UD-CHILDES-BG / PS-CHILDES-BG:** the separate corpus release is in
  [UD-CHILDES-BG](https://github.com/milamarcheva/UD-CHILDES-BG).
- **Saved baselines:** [experiments/baseline-experiments](experiments/baseline-experiments/)
  contains predictions, configurations and results for 1, 5, 10 and 20 passes.
  Its scripts and recorded absolute paths describe the original experiment environment.

## Quick start

Run commands from the repository root. Python 3.9+ is sufficient for scoring and
the checks below; matplotlib is optional for PNG plots (otherwise SVG is used).
No model training or private training data is needed to verify the saved scores:

```sh
python3 -m unittest discover -s tests -v
```

This checks the evaluator and rerun helper, including all eight saved
English/Bulgarian baseline results against their recorded metrics.

To score your own run directories, pass the appropriate gold file explicitly:

```sh
python3 eval_outputs.py /path/to/english/run-directories \
  --gold sample-data/en_categoryinduction_gold/all_tags.txt \
  --out /tmp/english_scores.tsv
```

For paired condition folders add `--groups compliant,noncompliant` (or the
actual folder names, such as `MLUcompliant,noncompliant`). Runs are matched by
anchor combination and order index; if either counterpart is missing or
misaligned, both are omitted with a warning. Add `--strict` to stop instead.
The default prediction selection uses `test.current.test.pred.test_all` or
iteration `0`; it does **not** automatically score the final training pass.
The tests select the exact checkpoint for each published baseline.

### Running the toolkit

The included JAR can run with Java and the bundled Scala 2.10.2 runtime;
the saved 20-pass baselines used Java 21. A small upstream toy example is:

```sh
java -Dfile.encoding=UTF-8 \
  -cp induction.jar:experiments/baseline-experiments/provenance/scala-library-2.10.2.jar \
  induction.Induction -create -modelType hmm -K 2 \
  -Options.stage2.numIters 2 -initNoise 0.1 \
  -inputPaths sample-data/hmm.tag -inputFormat tag \
  -execDir outputs/toy-hmm.out
```

Rebuilding the source requires **JDK 8 and Scala 2.10.2** on `PATH`:
`make JAVA_HOME=/path/to/jdk8`. The older Java/Ruby versions in the original
README describe the upstream release, not this build configuration.

`script_singlemorpheme.py` and `script_singlemorpheme_bg.py` are historical batch
launchers with fixed experiment settings, output paths and overwrite flags.
Review those settings before execution. The Bulgarian script preserves the
local third batch of five anchor combinations (100 orders per condition).
`rerun_missing_mlucompliant.py` reports missing, empty or unfinished English
runs; it prints commands by default and executes them only with `--run`.

## Licensing

Software remains under the original research/education permission in
[README](README); retain its copyright and modification notice. This does not
license third-party datasets. The English FCI licence applies only to the files
listed in its [NOTICE](sample-data/en_categoryinduction_gold/NOTICE.md).
Bulgarian source terms and excluded book-derived inputs are documented
[separately](sample-data/bg/README.md). Historical Git commits may still contain
the removed inputs; this cleanup does not rewrite repository history or grant
redistribution rights to those copies.
