Judge: Qwen/Qwen2.5-14B-Instruct-AWQ  |  generator: see scripts/rag.py

### verified questions (n=0 answerable)

| mode | faithfulness | answer_relevancy | context_precision | context_recall | section_hit@5 | section_MRR | false_refusal | refusal_acc |
|---|---|---|---|---|---|---|---|---|
| dense | – | – | – | – | – | – | – | – |
| hybrid | – | – | – | – | – | – | – | – |
| hybrid_rerank | – | – | – | – | – | – | – | – |

### all questions (n=132 answerable)

| mode | faithfulness | answer_relevancy | context_precision | context_recall | section_hit@5 | section_MRR | false_refusal | refusal_acc |
|---|---|---|---|---|---|---|---|---|
| dense | 0.928 | 0.894 | 0.934 | 0.992 | 0.932 | 0.797 | 0.023 | 0.923 |
| hybrid | 0.936 | 0.888 | 0.939 | 0.996 | 0.924 | 0.748 | 0.015 | 0.846 |
| hybrid_rerank | 0.933 | 0.902 | 0.956 | 1.000 | 0.977 | 0.812 | 0.030 | 0.846 |
