from typing import List, Tuple
from rank_bm25 import BM25Okapi
import jieba

#4.======= BM25关键词搜索

def chinese_tokenizer(text: str) -> List[str]:
    """使用jieba 进行中文分词"""
    return list(jieba.cut(text.strip()))

def bm25_search(query: str, docs: List[str]) -> List[Tuple[int, float]]:
    """BM25检索:返回(文档索引,BM25分数)"""
    tokenized_docs = [chinese_tokenizer(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    tokenized_query = chinese_tokenizer(query)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return ranked