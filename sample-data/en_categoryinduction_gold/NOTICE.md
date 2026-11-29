# English FCI data: sources, attribution and licence

## Scope

The English Functional Category Induction (FCI) release is distributed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See [LICENSE](LICENSE) for the legal text. This covers the English
CHILDES-derived sentence sequences and accompanying FCI annotations, including
the ordered and shuffled experiment files and the individual annotation files.
It does not license software in linked repositories or unrelated corpora.

The FCI adaptation is credited to Mila Marcheva, Theresa Biberauer and Weiwei
Sun (2025). Copyright and attribution for the source transcripts and earlier
annotations remain with the original corpus contributors.

## Source material and citations

The release draws on North American English child-directed speech from
CHILDES and its derived resources. Please cite the FCI paper and the relevant
source publications, retain source credits and licence notices, and identify
any further modifications when sharing an adaptation.

- **FCI adaptation:** Marcheva, M., Biberauer, T., & Sun, W. (2025).
  [Functional category induction with theory-neutral cognitive biases](https://escholarship.org/uc/item/1wh925mk).
  Proceedings of the Annual Meeting of the Cognitive Science Society, 47.
- **CHILDES:** MacWhinney, B. (2000). *The CHILDES Project: Tools for Analyzing
  Talk*, third edition. Mahwah, NJ: Lawrence Erlbaum Associates.
  [Database](https://talkbank.org/childes/) and
  [citation requirements](https://talkbank.org/0share/citation.html).
- **Brent/Siskind:** Brent, M. R., & Siskind, J. M. (2001). The role of exposure
  to isolated words in early vocabulary development. *Cognition*, 81, 31-44.
  [Corpus documentation](https://talkbank.org/childes/access/Eng-NA/Brent.html);
  [corpus DOI](https://doi.org/10.21415/T5MG74).
- **CHILDES Treebank:** Pearl, L., & Sprouse, J. (2013). Syntactic islands and
  learning biases: Combining experimental syntax and computational modeling
  to investigate the language acquisition problem. *Language Acquisition*,
  20, 23-68. [Pearl-Sprouse source documentation](https://talkbank.org/childes/access/Derived/Pearl_Sprouse.html)
  provides the constituent corpus references and prior annotation credits;
  those attributions remain applicable to the portions used here.
- **UCI Brent derived resource:** Phillips, L., & Pearl, L. (2015). The Utility
  of Cognitive Plausibility in Language Acquisition Modeling: Evidence From
  Word Segmentation. *Cognitive Science*. https://doi.org/10.1111/cogs.12217.
  [Source documentation](https://talkbank.org/childes/access/Derived/UCI_Brent_Syl.html)
  identifies Brent/Siskind as its underlying corpus.

We acknowledge CHILDES support from NICHD HD082736, as requested by TalkBank.
The Pearl-Sprouse source also acknowledges NSF BCS-0843896 and BCS-1347028.
These acknowledgements describe support for the source resources, not funding
of this FCI release.

## Changes from the source resources

The FCI preparation selects child-directed utterances, applies linguistically
motivated morphemic tokenisation, and provides sequences ordered by Brown's
morpheme order or shuffled. The evaluation subset adds manual functional-category
labels. The accompanying paper and annotation guidelines describe these choices.
The .txt viewer files are byte-identical copies of the original .raw text files.
This licensing update does not change utterances, labels, ordering or splits.

## Licence basis and retained rights

[TalkBank's Ground Rules](https://talkbank.org/0share/rules.html), reviewed on
25 November 2026, state CC BY-NC-SA 4.0 as the default for its data unless
otherwise indicated. The source pages above describe the resources and their
attribution requirements. The original source-download dates and version
identifiers are not recorded in this release; the review date is not a claim
that the data were downloaded on that date.

Retain original source notices, including any CC BY-NC-SA 3.0 notices. The
4.0 licence here applies to the FCI adaptation; it does not replace an earlier
licence on unmodified source material. Section 4(b) of
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode)
permits adaptations under a later licence version with the same elements.

An earlier annotation README displayed an MIT label. That label did not
grant MIT rights over third-party CHILDES material. This release corrects
the dataset's licence notice; valid permissions previously granted by actual
rightsholders remain unaffected.

Sharing and adaptation under CC BY-NC-SA require attribution, noncommercial
use, indication of changes, and ShareAlike licensing of adaptations. The legal
code governs, including its exceptions, limitations and disclaimer of warranties.
No endorsement by the original corpus contributors or TalkBank is implied.

## Location in the experiment repository

This notice and the adjacent LICENSE cover the English corpus text and FCI
annotation data in this directory, including draft annotation variants, and
the following files in the parent sample-data directory:

- sents_Brown_order_plusTest.raw
- sents_Brown_shuffled_plusTest.raw
- test_en.txt

They do not apply to copy_col.sh, the toolkit software, Bulgarian data or
other unrelated sample datasets. Percy Liang's software permission and
copyright notice remain in the repository's root README.

The published English FCI release is available at
https://huggingface.co/datasets/milamarcheva/morphemically_tokenised_english_cds
