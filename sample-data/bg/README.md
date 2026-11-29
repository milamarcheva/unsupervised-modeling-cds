# Bulgarian experimental inputs

The historical Bulgarian HMM experiments used mixed CHILDES/LabLing and
children's-book material. Seven text-bearing input files have been removed
from the current public tree because work-by-work redistribution rights for
the book material have not been established. Their former filenames, row
counts and SHA-256 checksums are recorded in [excluded_inputs.tsv](excluded_inputs.tsv).
The older filename containing `copyrightsafe` was not evidence of permission;
that file also contains book text.

Local research copies are retained and ignored by Git. To rerun the historical
Bulgarian training, obtain the required source material under applicable rights
and prepare the corresponding inputs locally. The manifest can verify an
existing authorised copy. The mixed streams have 239,244 training rows;
`plusTest` versions append the 350 evaluation rows. No publicly cleared,
drop-in replacement for those historical streams is supplied here.

The related [UD-CHILDES-BG repository](https://github.com/milamarcheva/UD-CHILDES-BG)
contains corpus preparation code and source provenance, including
[book sources](https://github.com/milamarcheva/UD-CHILDES-BG/blob/main/docs/book_sources.csv).
Its UD/PS corpora are separate datasets, not substitutes for these mixed inputs.
The category-range metadata remains here; saved model predictions and numerical
results remain in `experiments/baseline-experiments/`.

## Source terms

The toolkit's software licence and the English FCI licence do not license these
Bulgarian source texts. Chitanka's statement that its resources are freely
accessible does not establish permission from every author or translator to
redistribute or relicense their works.

For CHILDES/LabLing-derived content, retain credits to Velka Popova and Dimitar
Popov and the applicable TalkBank notices. The related corpus repository records
the [data terms](https://github.com/milamarcheva/UD-CHILDES-BG/blob/main/LICENSE-DATA)
and [source/access qualification](https://github.com/milamarcheva/UD-CHILDES-BG/blob/main/NOTICE.md).
These document TalkBank's default CC BY-NC-SA terms and the unresolved historical
LabLing-specific access restriction; they do not certify blanket clearance.
The Bulgarian FCI labels and guidelines remain in
[bg_categoryinduction_gold](../bg_categoryinduction_gold/); no broader licence
for third-party text is granted by publishing the annotations.

This exclusion affects the current tree, not older Git history. It preserves
the experiment record without treating the removed texts as a licensed dataset.
