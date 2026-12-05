# Databricks Dolly 15K training examples

The `starter/dolly-*.jsonl` files contain a filtered subset of **databricks-dolly-15k**, written by Databricks employees. The original dataset is provided under [Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/). The subset uses the same license. [Original dataset and data statement](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a)

NOTAI retained selected context-free records from open question answering, general question answering, brainstorming, and creative writing. Records were filtered for length, context-dependent wording, and repeated instructions. Their original fields and text are preserved. Authors' factual claims can contain errors or reflect the time of writing.

NUMB 1.1.1 adds `dolly-extra-qa.jsonl` from the same upstream release. This file includes short summarization, extraction, classification, and closed question answering examples alongside additional context-free prompts. The tool in `tools/expand_starter_corpus.py` selects whole records and avoids duplicating an existing instruction. No fields were rewritten.
