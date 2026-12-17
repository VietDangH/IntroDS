# Full lists without a cosine cutoff

**Exploratory follow-up.** The primary experiment underfilled 31 of 67 topics. The protocol had already specified ungated ordinary-pool E6 and one-build Combined checks at 15. After observing the underfill, we repeated the complete comparison at all three budgets without the cosine gate. These are the same test surveys. This extension is not an independent replication and does not change the development winner, method definitions or primary outcomes.

All three systems now rank over 130,855 valid document vectors with the eligibility floor at −1. RRF ranks are recomputed on that universe. The combined method still uses paired pages and fractional coverage. The current method retains its native selection rule and both anchors for any visible direction. The systems share 200 inspection positions per survey. All returned exactly 5, 15 or 30 distinct core papers as requested. The follow-up reproduces every preplanned ordinary-pool E6, fixed Combined and ungated hybrid ID list at 15.

## Results with equal list lengths

Each cell reports distinct matches / known papers, averaged within and then across linked families.

| Budget | OldMethod-Final selector | Current | Combined |
|---|---:|---:|---:|
| 5 | 0.743 / 0.811 | 0.379 / 0.379 | 0.605 / 0.638 |
| 15 | **1.582 / 1.777** | 0.805 / 0.856 | 1.266 / 1.384 |
| 30 | 2.257 / 2.627 | 0.963 / 1.037 | 1.952 / 2.254 |
| 15, assessment IDs unseen on development | 1.076 / 1.221 | 0.561 / 0.615 | 0.964 / 1.073 |

At 15, E6 attained 16.98% eligible recall and 25.02% direct path coverage. Combined reached 14.67% and 21.78%. Current reached 8.23% and 14.65%. Current's known hits were almost unchanged from its screened condition even after filling all slots. More inspected and displayed papers do not necessarily produce more reference matches.

| Difference in matches at 15 | Estimate | Paired 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| E6 − Current | +0.777 | [0.477, 1.102] | 30 / 24 / 5 |
| E6 − Combined | +0.316 | [0.161, 0.483] | 19 / 37 / 3 |
| Combined − Current | +0.460 | [0.155, 0.800] | 23 / 27 / 9 |

The empirical ordering persisted at equal set lengths. The extra computation of the paired methods did not establish an advantage over E6. Whether ungated performance transfers to other topic families is untested. The direction evidence remains incomplete, and the full-size recommendation requirement may produce irrelevant papers for out-of-domain topics.

## Why the adaptive loop deserves a narrower claim

Paired search used 534 probes, of which 231 had positive exclusive gain. It introduced 2,728 candidates absent from the corresponding ordinary pools. This gained 19 survey hits while losing 20, with 411 duplicate page positions. The ordinary pools jointly contained 294 known examples and paired pools 293. These totals count instances across surveys. Specialized pages changed what was inspected, but the evidence does not support a net increase in known examples.

Keeping all directions open changed one final candidate pool and zero displayed sets at 15. There were typically more retained groups than available turns, so closing a direction often could not affect the schedule. Simply applying E6 to the paired pool yielded 1.565 matches versus 1.582 on ordinary results. Removing coverage from Combined raised its score to 1.325, while removing graph evidence reduced it to 1.073. The additional fractional coverage term again lacks demonstrated value.

Median sums of measured search and selection stages per topic were 0.290 s for E6, 1.716 s for Current and 1.780 s for Combined. The experimental adapter for Combined includes the original map construction. Query embedding and cold initialization are separate. The median number of full semantic scans for paired search rose from one to nine.

**Practical interpretation.** Keep ungated E6 as the leading candidate for full-length lists in a new, independently specified study. Retain screened E6 as the frozen primary study configuration. A test-driven change of the designated winner or a new threshold sweep would invalidate the held-out interpretation. For deployment, check topic relevance and whether a user prefers abstention to weak fillers.

[Follow-up code](../open_screen.py) · [Selections](../results/ungated/test.jsonl) · [Summary](../results/ungated/summary.csv) · [Paired comparisons](../results/ungated/contrasts.csv) · [Timing and pool logs](../results/ungated/diagnostics.json)
