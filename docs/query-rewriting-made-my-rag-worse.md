# Query rewriting made my RAG worse. The evidence is thinner than I thought.

I added a query rewriting step to my retrieval pipeline, measured it, and turned
it off. I still think turning it off was right. When I went back to write it up,
the reason I had been giving for it did not hold up as well as the number
suggested.

## What I built

Before searching, one LLM call turns the question into a short keyword query:
drop words like "what is" and "can", keep every technical term and identifier.
The search uses the rewritten query. The reranker and the answering model still
get the original question. If the call fails, the original question is used.

The idea was reasonable. My documents are full of exact identifiers, half of the
search is BM25, and BM25 cares about terms, not grammar.

## What I measured

I ran RAGAS on **8 questions**, all about one document (MISRA Compliance).

| Run (`evaluation/results/`) | Faithfulness | Answer relevancy | Context precision |
|---|---|---|---|
| `eval_results_20260827_201254.json`, without rewriting | 0.815 | 0.974 | 0.684 |
| `eval_results_20260827_201948.json`, with rewriting | 0.682 | 0.972 | 0.684 |

A faithfulness drop from 0.815 to 0.682. The result files do not record the
configuration they ran with; which run had rewriting on comes from the note I
wrote in `src/techdoc/config.py`.

One answer changed in a way that stood out. To "What are the two categories of
MISRA guidelines?" the first run said Mandatory and Advisory. The second said
Rules and Directives. I recorded that as a correct answer turned into a wrong
one.

Later, on 30 and then 36 questions, a deterministic retrieval check (was the
right page in the top 8, and how high) gave the same recall@8, MRR and nDCG@8
with and without rewriting, to three decimals. So there was an extra LLM call per
question and nothing to show for it. Those runs were printed to the terminal and
not saved.

## What is wrong with my evidence

**Eight questions is very few.** One answer flipping can move the average a lot.

**The score moves a lot between runs anyway.** The same 8 questions were scored
two more times that day: 0.938 earlier
(`eval_results_20260827_161258.json`) and 0.882 a few minutes after the
rewriting run (`eval_results_20260827_202714.json`). I cannot tell from the files
what differed between those runs, so I cannot say how much of the spread is the
judge and how much is the pipeline. A drop of 0.13 sits inside a range of 0.68 to
0.94.

**My example was wrong.** Page 23 of the document lists three categories:
Mandatory, Required and Advisory. Page 16 says a guideline is described as either
a rule or a directive. So "Rules and Directives" is a defensible answer to a
question asking for two, and "Mandatory and Advisory" leaves one category out.
The ground truth in my own dataset says Mandatory or Advisory. I wrote the
question badly and then used it as proof.

**The judge was not shown what the model saw.** My evaluation script fetched the
contexts for scoring with a separate plain search on the original question. The
pipeline answered from rewritten-query results after reranking. Faithfulness asks
whether the answer is supported by the contexts, so an answer built on different
passages can score low while being grounded in what the model actually had. This
is the version of the script committed the day after these runs; it also explains
why context precision is identical in both rows. I have since changed the script
to score the passages the model received. I have not re-run the comparison.

**My explanation was a guess.** I wrote that rewriting stripped the framing of
the question. The answering model always got the full question, so rewriting
could only act by changing which passages were retrieved. I did not save the
rewritten queries or the passages, so I cannot check what happened.

## Where it stands

Rewriting is off (`QUERY_REWRITE_ENABLED=false`). The reason I can defend is the
boring one: it costs a call and has not been shown to help. "It made faithfulness
worse" is something I observed once, on a small sample, with a flawed
measurement.

The evaluation set is now 120 questions over six documents, part of it held out.
I have not measured rewriting on it yet.

What I would do differently:

- Save the configuration, the rewritten query and the retrieved passages in every
  result file.
- Run each configuration more than once before comparing two single numbers.
- Check the ground truth against the page before using a question as an anecdote.
- Make the evaluation read its contexts from the pipeline, never from a second
  search of its own.
