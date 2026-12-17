# What changed in individual reading lists?

These are **post hoc examples** from the held-out primary comparison. They illustrate contrasting behaviors and do not estimate their frequency. Each cell gives **distinct paper–path matches / known paper hits** at a budget of 15. Unlisted recommendations remain unjudged. The final column counts eligible reference papers before retrieval.

| Survey topic and ID | OldMethod-Final (E6) | Current | Combined | Eligible |
|---|---:|---:|---:|---:|
| Neural speech synthesis · 2106.15561 | **9 / 9** | 4 / 5 | 7 / 7 | 35 |
| Cultural awareness in language models · 2411.00860 | 3 / 3 | 2 / 2 | **4 / 4** | 18 |
| Video-language understanding · 2406.05615 | 0 / 0 | **1 / 1** | 0 / 0 | 35 |
| Reasoning with language model prompting · 2212.09597 | 0 / 0 | 0 / 0 | 0 / 0 | 22 |

## Neural speech synthesis — the same candidates yield different coverage

Ordinary and paired search both inspected the same 126 papers, including 23 survey papers. E6 and Combined each touched 14 reference paths. E6 supplied nine distinct representatives for those paths and Combined supplied seven. *Non-Autoregressive Neural Text-to-Speech*, selected by both, appears under six survey paths. This illustrates how counting every touched path can obscure reliance on a single paper.

E6 also recovered *Parallel WaveNet* and *High Fidelity Speech Synthesis with Adversarial Networks*, both absent from Combined. Current recovered two papers missed by the other two lists, *Style Tokens* and *Towards End-to-End Prosody Transfer*. It sacrificed breadth elsewhere. Since the candidate sets coincide, these differences arise downstream of retrieval.

## Cultural awareness — a Combined win that a simple baseline shares

All three lists recovered *Beyond Aesthetics* and *BertaQA*. E6 and Combined added *BLEnD*. Combined also included *Navigating Text-to-Image Generative Bias across Indic Languages*, raising its match count to four. The ordinary pool held seven known papers and paired search retained all seven.

The relevance-only E1 selector found the same four known papers and shared 14 of 15 selections with Combined. Removing either graph importance or coverage from Combined also preserved four matches. The advantage over E6 and Current here gives little reason to credit either additional component.

## Video-language understanding — better selection despite a weaker pool

Current alone among the three recovered *LAVENDER*, its sole hit. The paired pool held two known papers among 192 inspected, down from three among 200 with ordinary search. Of the 31 papers brought in exclusively by paired search, none was a known reference. *LAVENDER* was therefore already available in the ordinary pool.

Applying Current's display rule to groups built once on the ordinary pool recovered no hits. Its list shared just one ID with the iterative list. All eight specialized probes had nonpositive gain. The observed win concerns which available paper reached the reader. It cannot establish that renewal discovered new reference papers.

## Language model prompting — the shared screen blocks every known paper

The 0.80 cosine floor with the exact-phrase exception admitted only three papers. All three methods returned those same three, including *KnowGPT* and *Enhancing Chain of Thought Prompting*. Their recorded years span 2023–2025, later than the survey's 2022 arXiv identifier. Topical similarity and agreement with this historical list can diverge.

With the screen removed, the ordinary top 200 contained 12 known papers. E6 on this pool recovered eight hits and seven matches in 15 slots. Even ungated hybrid ranking alone recovered six hits and six matches. No selector could repair the original exclusion. The control changes candidate availability and the ranking pool together, so it does not identify a universally better threshold.

**Traceability.** Join the survey ID in [query metadata](../results/split.json) to `qid` in the [selection records](../results/test.jsonl), filtering to `k = 15`. The [title lookup](../results/examples.json) uses survey ID then core ID. The [search diagnostics](../results/test_diagnostics.json) give pool counts, gains and candidate changes. See [measurement definitions](04_measurement.md) for how one paper can touch many paths while supplying a single match.
