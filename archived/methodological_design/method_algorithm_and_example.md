# Algorithm and a worked literature map

[Main specification](proposed_method.md) · [Evaluation](method_evaluation_plan.md)

These are mathematical procedures for future implementation. No code, trained model or benchmark run is included. The numerical example uses fictional records and deliberately chosen vectors.

## 1. State and conventions

* **Frozen inputs.** Corpus and model manifests, eligibility mask, year and venue fields, title phrase counts and positions, token sets and text offsets, lexical postings, unit paper vectors, observed core adjacency. Keep labels and evaluation records outside this interface.
* **Per request.** T is the topically eligible core set, P the inspected IDs, $\pi_0$ the original order, c remaining charged slots. A seen ID must never reappear in a later search page. Simultaneous pages may overlap.
* **Per direction.** Immutable normalized phrase, display spelling, ordered pair of anchors, creation number. Mutable membership cache, count of paired turns and a permanent open/closed search flag. Suppression controls visibility for the current build only. It neither deletes the record nor reopens a closed search.
* **Parameters.** The common semantic floor $\tau_q$, token frequency ceiling $\gamma$, peer floor $\sigma$ and duplicate threshold $\delta$ are fixed before inference. B, s, m, H, h and K respectively control total charged positions, initial positions, one page, proposed phrases per build, carriers per phrase and registered groups. Optional b limits distinct displayed IDs.
* **Ties.** Use descending score, then ascending original rank when stated, then bytewise ID order. Creation numbers increase as phrases are registered. Title n-grams never span fields. All arithmetic below uses exact values before any presentation rounding.

## 2. Offline and online pseudocode

~~~text
PREPARE(snapshot, model manifest)
    Parse current core and reference tables and validate joins.
    Keep eligibility IDs separately from any target ID dictionary.
    For each core record preserve text, metadata, missingness and source offsets.
    Derive normalized title, abstract tokens and two- and three-token title phrases.
    Count each token and title phrase once per document for document frequencies.
    Build lexical postings and lengths from title plus abstract.
    Encode raw title, separator, available abstract using frozen paper adapter.
    Store unit first-token vector, vector status and truncation flag.
    Retain observed directed core-to-core adjacency and row coverage status.
    Return versioned read-only artifacts. No prediction labels are input.
~~~

~~~text
MAP(q, core filters, artifact view, settings, optional b)
    Validate request and settings. Use the view that excludes forbidden sources.
    Compute a unit query vector and normalized query tokens.
    Form T from eligible core IDs passing the dense floor or literal full query.
    If T is empty, return an empty map with a reason.
    Rank T separately by dense cosine and positive BM25, no rank for missing scores.
    Combine by reciprocal rank fusion to give the original order π₀.
    P ← first min(s,B,|T|) distinct IDs in π₀
    c ← B minus |P|
    registry, failed-pair cache and turn log ← empty
    G ← BUILD(P,registry)
    While c > 0 and T contains an unseen ID
        U ← T minus P
        F ← retained, open records in G with a usable anchor vector
        If F is empty or c = 1
            Q ← first min(m,c,|U|) unseen IDs of π₀
            charge |Q| and record original-search provenance
            P ← P union Q
        Otherwise
            g ← minimum in F by (turn count, current member count, creation number)
            a ← min(m, floor(c/2), |U|)
            (D,Q,gain) ← TEST(g,G,P,U,a)
            advance g's turn count
            If gain ≤ 0, permanently close g's search
            charge 2a and log both pages, overlaps, votes, predicate versions and gain
            P ← P union D union Q
        Subtract this turn's charge from c
        G ← BUILD(P,registry) using the enlarged pool
    Return DISPLAY(G,P,π₀,b) with trace and stopping reason
~~~

“Charge” records the cost once. The subtraction at the bottom applies it. If an original-only page creates fresh directions they may receive later probes. The topically eligible set is computed before any routing. A stopping flag is either exhaustion of eligible records or exhaustion of charged positions, with both recorded if they coincide.

### Build the current map

~~~text
PEER(p,i,j)
    For each paper take its distinct allowed tokens, excluding q and p tokens.
    If fewer than two token types remain in common, return 0.
    Return common count divided by square root of the product of set sizes.

MEMBERS(g,P)
    For each uncached i in P compare it with each anchor of g other than itself.
    Store e as the smaller available PEER score, or the single score for an anchor.
    Store shared token types and source offsets for each comparison.
    Return all i with e at least σ.

COMPATIBLE(g,h)
    Require an anchor of g outside the current membership of h.
    Require an anchor of h outside the current membership of g.
    Require Jaccard similarity of the two membership sets strictly below δ.
    All three tests must pass.
~~~

~~~text
BUILD(P,registry)
    G ← empty
    Visit all registered records, open or closed, in creation order.
        Refresh MEMBERS on P, including on previously suppressed records.
        Retain in G exactly when compatible with all already retained records.
    If the registry has K records, return G.

    Enumerate unregistered title phrases supported by at least two distinct IDs in P.
    Remove phrases entirely in the query and phrases with overly common endpoints.
    For each p compute J in the main specification with the full permitted title DF.
    Keep positive J. Skip failed strength checks with unchanged first h carriers.
    Order by decreasing J, then longer phrase, then spelling.
    For each of the first H remaining phrases, until K records exist
        Take at most h title carriers in original topic order.
        Find their strongest PEER pair, ties by lower worst rank, then sorted IDs.
        If its strength is below σ
            remember the failed ordered carrier signature and continue
        Create a temporary predicate with this phrase and the two anchors.
        Compute its membership over all P, even papers lacking the phrase.
        If compatible with every current record in G
            freeze its anchors, take the earlier anchor's literal label span
            register as open with zero turns and the next creation number
            append it to G
        Otherwise discard the temporary record and note the conflicting group.
    Return G
~~~

This is a greedy selection of mutually compatible predicates. It can miss a better cover. A later label with identical support is suppressed, without merging its name into a claim of synonymy. Future iterations may reconsider an incompatible unregistered phrase. Paper membership is recalculated from the frozen predicate and is independent of the route that found the paper.

### Compare two searches

~~~text
TEST(g,G,P,U,a)
    Freeze all current predicates and memberships before looking at the pages.
    X ← members of g that belong to no other retained direction
    S ← union of X and g's anchors, restricted to valid paper vectors
    μ ← arithmetic mean of their unit vectors
    D ← a highest scoring IDs of U under (query cosine + paper dot μ)/2
         Break ties by ID. Place missing vectors last in original order.
    Q ← first a IDs of U in the original order
    For each i in the union of D and Q
        Apply each frozen predicate by comparison only with its two anchors.
        z(i) ← 1 if i matches g and no other retained direction, otherwise 0
    gain ← (sum of z over D minus sum of z over Q) divided by a
    Return both pages and gain
~~~

A paper on both pages is checked once but counted once on **each** side of the difference. Seen status is updated only after both lists have been selected. Resolving one page first and excluding it from the other would bias the test.

### Choose the displayed result

~~~text
DISPLAY(G,P,π₀,b)
    limit ← min(b,|P|) if supplied, otherwise |P|
    visible groups and S ← empty
    Visit groups with a non-anchor member first, then the remaining groups.
    Within each tier prefer lower worst anchor rank, then earlier creation.
        If the union of S and both anchors fits, admit group and union its anchors into S.
    For each visible group, order members by descending e, then original rank and ID.
    In the same group order cycle through lists, adding one unseen member per turn.
    Stop at limit or when a whole cycle adds nobody.
    Fill spare slots by π₀ restricted to P minus S.
    Attach all passing memberships for admitted directions to every ID in S.
    For each admitted group choose the displayed member of highest mean peer score.
    Break ties by original rank and ID. Show supporting tokens, spans and counts.
    Mark visible two-paper groups tentative. Flag duplicate risk on the visible sets.
    Show unassigned items separately, including budget-related omissions.
    Attach recorded core edges induced by S and label shared paper IDs between groups.
    Verify eligibility, both anchors, nonempty evidence and endpoint consistency.
    Reject an inconsistent result. Otherwise return map and warnings.
~~~

If b is one, the best inspected topic match can be displayed without a group. If b is zero the display is empty. A record can be in several membership lists but consumes only one paper slot. Keep assignment and heading counts as separate effort measures.

## 3. Worked example · Positional embeddings

**All titles, scores, vectors, budgets and citations below are invented for arithmetic illustration.** The example demonstrates behavior. It supplies no estimate of scientific quality.

### Corpus

Use the topic *positional embeddings*. Each row is a core paper. The abstract column lists the entire synthetic abstract as tokens. Punctuation separates the fields. The auxiliary identity Ω has no source row and is never displayed.

| ID | Title | Abstract tokens | Observed outgoing IDs |
|---|---|---|---|
| a | Positional Embeddings — Rotary Scaling | phase angle stretch extrapolation | b, Ω |
| b | Rotary Scaling — Positional Embeddings | phase angle stretch frequency | Ω |
| c | Positional Embeddings — Relative Bias | distance bucket offset locality | d |
| d | Relative Bias — Positional Embeddings | distance bucket offset attention | empty |
| e | Phase Stretch | angle wavelength | a |
| f | Angle Bucket | phase stretch distance offset | a, c |
| g | Index Windows | positional embeddings window length tests baseline | empty |
| h | Geometric Artifacts | positional embeddings rotary scaling image rotation | Ω |
| i | Angle Period | phase angle stretch | empty |
| j | Token Order | positional embeddings indexing permutation task ablation | g |
| k | Memory Layout | positional embeddings cache stride tensor layout | empty |
| l | Sequence Length | positional embeddings sample length corpus measurement | k |
| m | Position Codes | positional embeddings symbolic coding benchmark results | l |

Paper i has four distinct residual words, *angle, period, phase, stretch*. The abstract repeats *angle*. The set-based verifier counts that word once.

Choose $\tau_q=0.60$, $\gamma=0.90$, $\sigma=0.55$, $\delta=0.80$, $s=4$, $m=1$, $B=10$, $b=8$, $h=4$, $H=8$ and $K=4$. These settings make a short calculation possible. The letters h and m in the ID column denote papers even though the same letters also name settings.

Consider an orthonormal coordinate system with topic axis Q, rotary axis A and relative-bias axis B. Use unit query $(1,0,0,\ldots)$. For any row, a residual component of length $\sqrt{1-Q^2-A^2-B^2}$ lies on its own perpendicular axis. This constructs feasible unit vectors without requiring a real encoder.

| IDs | Q coordinate | A coordinate | B coordinate |
|---|---:|---:|---:|
| a, b | .80 | .60 | 0 |
| c, d | .80 | 0 | .60 |
| g, h, j, k, l, m | .75, .74, .73, .72, .71, .70 respectively | 0 | 0 |
| e | .68 | $\sqrt{1-.68^2}\approx .7332$ | 0 |
| f | .66 | .52 | .52 |
| i | .64 | $\sqrt{1-.64^2}\approx .7684$ | 0 |

All pass the semantic floor. The ten literal matches each have eight tokens including the two query words once. Their lexical BM25 scores tie. With ID tie-breaking they have the same order as their dense ranks. The other three papers have no lexical rank. For a, $R_a=2/61$. For g, $R_g=2/65$. For e, $R_e=1/71$. The original order is therefore **a, b, c, d, g, h, j, k, l, m, e, f, i**.

### Initial directions

The first four IDs consume four slots. The phrase *positional embeddings* is excluded. Only *relative bias* and *rotary scaling* recur in at least two of these titles. Each has two title carriers among all 13 core records. The occurrence of *rotary scaling* in h's abstract is irrelevant to the title count.

$$
J=\log 3\,\log\!\left(\frac{3/6}{3/15}\right)=\log3\,\log(2.5)\approx1.007.
$$

The frequency ceiling removes none of the needed terms. After masking the query and name, a and b share three words in two four-word sets. Their score is $3/\sqrt{4\cdot4}=0.75$. Likewise c and d share *distance, bucket, offset*, scoring 0.75. Cross-pair scores fail. Both groups pass. Their intersection is empty. Alphabetical tie-breaking registers **relative bias first**. Call it B and call rotary scaling A.

### Three turns

| Turn | Chosen direction | Original page | Direction page | Exclusive votes, direction vs original | Decision | Charged total |
|---|---|---|---|---|---|---:|
| 1 | B | g | f | 0 vs 0 | Stop searching B. Keep f. | 6 |
| 2 | A | h | e | 1 vs 0 | Renew A | 8 |
| 3 | A | j | i | 1 vs 0 | Eligible to renew, but budget ends | 10 |

**Turn 1.** $\mu_B=(.8,0,.6,\ldots)$. The direction score for f is $(.66+.8(.66)+.6(.52))/2=.750$. The best remaining ordinary paper g scores $.675$ by this direction rule, and e scores $.612$. Hence f wins. Its residual terms are *angle, bucket, phase, stretch, distance, offset*. It shares three with each of a and b, and three with each of c and d. Each score is $3/\sqrt{24}\approx .612$, above .55. Paper g passes neither group. Paper f belongs to both, so it earns no exclusive vote. The tie closes the specialized B search but leaves its group visible. The two sets now share one paper out of five. Each has two anchors outside the other.

**Turn 2.** The bridge f cannot steer either centroid. $\mu_A=(.8,.6,0,\ldots)$. Candidate e scores $.9(.68)+.3(.7332)=.8320$. Candidate i scores about .8065 and h scores .666. Paper e has three words in common with each rotary anchor and four residual words in total. Its support is .75 for A and zero for B. Paper h actually uses the words *rotary scaling*. Masking the query and label leaves *geometric, artifacts, image, rotation*. It has no qualifying peer support. This is an ambiguous topic match, not evidence that every use of the phrase describes the same scientific approach. The gain is $1-0=1$.

**Turn 3.** The updated rotary feedback set is {a,b,e}. Its centroid is $(.76,.6444,0,\ldots)$. Paper i scores approximately $(.64+.76(.64)+.6444(.7684))/2=.8108$ against .6424 for j. The extra paper i has no outgoing references and no literal query words. It still passes both rotary anchor checks with .75. The position budget is exhausted. New title phrases in this example do not obtain a second carrier.

### Display and evidence

The inspected set is {a,b,c,d,e,f,g,h,i,j}. Full A contains {a,b,e,f,i}. Full B contains {c,d,f}. Their inspected Jaccard similarity is $1/7$. The map admits the four anchors, then A adds e, B adds f, and A adds i. One spare slot goes to g by original rank. Papers h and j are inspected but not displayed.

* **Rotary scaling** displays a, b, e, i and f. Among a, b, e and i all pair scores are .75. Each has score about .612 with f. Their mean is $(3(.75)+.6124)/4=.7156$. Paper f averages .6124. The first topic rank breaks the tie in favor of **a**.
* **Relative bias** displays c, d and f. Papers c and d each average $(.75+.6124)/2=.6812$. Paper f averages .6124. The representative is **c**.
* **Shared work** is f, with matched terms from both anchor pairs. **Unassigned** is g. There are eight distinct displayed papers and eight direction assignments, because f appears twice and g has none.
* **Observed references** are a→b, c→d, e→a, f→a and f→c. No claim of extension follows. The auxiliary identity is absent from the output. No years were specified in the toy inputs, so a chronology is deliberately omitted.

### Where simpler methods can differ or win

An ordinary search that inspects its first ten papers and clusters them cannot place e, f or i because all three were outside that pool. Equal turns using the same direction priorities would visit B again on turn three. Its leading original and specialized result would both be j, which cancels and consumes both charged slots. That difference isolates a scheduling decision in this constructed example. With equal *distinct* inspection counts the baseline would need another item. Report both comparisons in a real test.

The example also reveals a failure. Stopping B after the bridge could hide an excellent next B paper. If the first page is short, one tie is weak evidence. A real direction expressed entirely through synonyms may never acquire two title carriers, and a paper discussing the right method with entirely different supporting vocabulary can fail the lexical verifier. A polysemous phrase can still survive if two papers use the same misleading vocabulary. The proposal does not solve these cases by asserting that a group is scientifically valid. Test the stopping decision on reserved continuations, vary page depth and compare against a simple semantic organizer.
