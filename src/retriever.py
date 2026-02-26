import os
import pickle
import numpy as np
import torch
import chromadb
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- 核心改进：手动实现稳定的 Reranker 驱动 ---
class StableReranker:
    def __init__(self, model_name='BAAI/bge-reranker-v2-m3'):
        print(f"🧠 正在通过 Transformers 加载精排模型: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.cuda().half().eval() # 锁定 3060 显卡，开启半精度加速

    def compute_score(self, pairs):
        with torch.no_grad():
            inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512).to('cuda')
            # BGE Reranker 输出的是 logit，需要用 sigmoid 归一化
            scores = self.model(**inputs, return_dict=True).logits.view(-1,).float()
            scores = torch.sigmoid(scores)
            return scores.cpu().numpy().tolist()

class FinancialRetriever:
    def __init__(self, db_path="./chroma_db", collection_name="nvidia_2024_v3", cache_path="chunks_cache_v3.pkl"):
        self.db_path = db_path
        self.cache_path = cache_path
        self.collection_name = collection_name
        
        # 1. 初始化模型（使用我们定义的稳定版 Reranker）
        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", device="cuda")
        self.reranker = StableReranker() 
        
        # 2. 连接向量库
        self.client = chromadb.PersistentClient(path=self.db_path)
        
        # 数据重构判断：166 块太少，必须重做
        if not os.path.exists(self.cache_path):
            print("🚨 启动高密度索引重构 (目标: 700+ Chunks)...")
            self._rebuild_index("nvidia_2024.md")
        
        # 3. 加载检索组件
        self.collection = self.client.get_collection(name=self.collection_name, embedding_function=self.embedding_fn)
        with open(self.cache_path, "rb") as f:
            self.chunks = pickle.load(f)
            
        tokenized_corpus = [c.page_content.lower().split() for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print(f"✅ 系统封装完成！当前块数: {len(self.chunks)}")

    def _rebuild_index(self, md_path):
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 核心优化：递归切分，提高数据密度
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=120,
            separators=["\n# ", "\n## ", "\n---", "\n\n", "\n", " "]
        )
        docs = text_splitter.create_documents([content])
        
        collection = self.client.get_or_create_collection(name=self.collection_name, embedding_function=self.embedding_fn)
        collection.add(
            ids=[f"id_{i}" for i in range(len(docs))],
            documents=[d.page_content for d in docs]
        )
        with open(self.cache_path, "wb") as f:
            pickle.dump(docs, f)

    def search(self, query, top_k=5, rerank_top_n=60):
        # 向量检索
        vector_res = self.collection.query(query_texts=[query], n_results=100)
        vector_ids = vector_res['ids'][0]

        # BM25 检索
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = np.argsort(bm25_scores)[::-1][:100]
        bm25_ids = [f"id_{i}" for i in top_bm25_indices]

        # RRF 融合
        fused_scores = {}
        for rank, doc_id in enumerate(vector_ids):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (60 + rank + 1)
        for rank, doc_id in enumerate(bm25_ids):
            fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (60 + rank + 1)
        
        fused_ranking = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:rerank_top_n]
        
        # 精排
        candidate_docs = []
        for doc_id, _ in fused_ranking:
            idx = int(doc_id.split('_')[1])
            candidate_docs.append({"id": doc_id, "content": self.chunks[idx].page_content})
        
        pairs = [[query, doc['content']] for doc in candidate_docs]
        rerank_scores = self.reranker.compute_score(pairs)
        
        for i, score in enumerate(rerank_scores):
            candidate_docs[i]['rerank_score'] = score
            
        return sorted(candidate_docs, key=lambda x: x['rerank_score'], reverse=True)[:top_k]