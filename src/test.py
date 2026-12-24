from rank_bm25 import BM25Okapi

corpus = [
    "Hello there good man!",
    "It is quite windy in London",
    "How is the weather today?",
]


query = "windy london"


tokenized_corpus = [doc.lower().split() for doc in corpus]
tokenized_query = query.split()


# build bm25
# here it just precalculte
# the tf of each word in the whole corpus (TF IDF )
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(tokenized_query)
top_docs = bm25.get_top_n(tokenized_query, corpus, n=1)
print("Scores:", scores)
print("Top document:", top_docs)
print("Pre-calculated IDFs:", bm25.idf)
print("Word counts per doc:", bm25.doc_freqs)
