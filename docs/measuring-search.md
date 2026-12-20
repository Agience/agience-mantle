# Measuring search

How Mantle's search, find and lookup are measured: what is asked, how an answer is judged, and which
numbers are reported. The method is fixed before any result is read, and every published number for
search comes from it.

## What is measured

Search answers in two steps, and each is measured on its own.

- **Rank.** The order of the candidates: does what is needed come first?
- **Selection.** Where the list is cut: does the returned set hold everything needed and little else?

A ranker can be good and its cut poor, or the reverse. One number for both hides which one failed.

## The question sets

- **Test set.** Held out. Its questions come from real use: closed work items and the queries people
  and agents made of their own stores. They are written and judged by people who do not tune search,
  and no change to search is tuned against them.
- **Development set.** The 40 recall questions in `src/mantle/scripts/bench_recall.py`, and any
  question added while working. Tuning and debugging use this set only.
- **Agent tasks.** Real tasks an agent ran against a store, each with the context the task needed,
  used for the selection measures.

The test set's size is computed, not chosen. From the development set's per-question paired
differences between a configuration and the baseline, n is the number of questions that detects a
difference of 5 points in each primary measure at a two-sided 5% level with 80% power, for the
smallest effect that matters, and never fewer than 200. Where the arms disagree on many questions,
the paired spread is large and n grows: 200 questions then detect about 10 points, not 5.

Each set is versioned with the corpus it is asked over. A result names both versions.

## Judging relevance

Candidates are judged by pooling. For each question, the top 20 of every configuration under test
are pooled, duplicates removed, and every pooled artifact is judged before any measure is computed.
Judges see the question and the artifact, never which configuration found it or where it ranked.

Each pooled artifact gets one of three grades:

| Grade | Meaning | Gain |
| --- | --- | --- |
| needed | the answer cannot be given without it | 3 |
| useful | it helps, but the answer stands without it | 1 |
| not relevant | anything else | 0 |

The gains are exponential (2^grade - 1), so a needed artifact counts for three useful ones.

A sample of 50 questions is judged twice, by different judges. Agreement is quadratic-weighted
Cohen's kappa, and it must reach 0.6; below that, the judging guide is rewritten and the questions
judged again. An artifact a later run returns that was never pooled is judged the same way, and the
result says how many were.

## Rank

The primary measure is **nDCG@10** with the gains above. Secondary measures, reported but not used
for a claim on their own: **MRR** over the first needed artifact, and **recall@k** for k = 1, 3 and
10 over the needed artifacts.

## Selection

The relevant set is the artifacts judged needed or useful, for precision and recall alike.

The primary measure is **F1** of the returned set against the relevant set. Secondary measures:
precision, recall, tokens returned per question, and **missing**, the questions where a needed
artifact was left out.

Over the agent tasks, each call also reports the share of returned context the answer used and the
share of needed context that was missing. An artifact counts as used when a judge, reading the
answer and the artifact without knowing which configuration returned it, finds that the answer
draws on it: it cites it, or states something only that artifact holds.

## Comparisons

The baseline is the semantic arm alone. Every configuration is compared with it on the same
questions, by the primary measures:

- the difference, with its 95% interval from 10,000 bootstrap resamples, drawn by cluster:
  questions from the same source (one work item, one document) are resampled together;
- a paired permutation test on the per-question differences, 10,000 permutations;
- across all the comparisons in one result, p-values adjusted by Holm's method.

A gain is claimed only when the interval excludes zero and the adjusted test is significant. The
parameter-free cut is compared, by selection F1, with fixed cuts of 3, 5 and 10 on the same ranked
lists, by the same tests.

## Running it

One command runs a configuration over a set and writes every per-question result, the measures and
their intervals to one JSON file. The file records the commit, the corpus and set versions, the
embedding model and the random seed, so the same command on the same versions gives the same
numbers.

Every run over the test set is logged with its commit, time and configuration, and counted: a result
reports how many looks at the test set came before it. A configuration changed after a look is a new
configuration.

## Review

The method is reviewed before its first result is used. Each published result is checked against
it: the set it ran on, the pooling and judging, the measures and the comparisons with the baseline.
