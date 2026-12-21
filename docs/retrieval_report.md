# Policy retrieval report

The semantic baseline uses TF-IDF cosine similarity because it is deterministic and runs offline. Sentence-transformers is an optional upgrade. Fixed-chunk and semantic labels use the same local TF-IDF ranker in this offline demo; this is documented rather than misrepresented as a true embedding model.

{
  "fixed_chunk": {
    "Hit@1": 0.9090909090909091,
    "Hit@3": 0.9090909090909091
  },
  "semantic": {
    "Hit@1": 0.9090909090909091,
    "Hit@3": 0.9090909090909091
  },
  "keyword": {
    "Hit@1": 0.7272727272727273,
    "Hit@3": 1.0
  }
}

Out-of-scope questions are evaluated separately using the exact fallback: `No policy found for this question.`
