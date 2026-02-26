# NVIDIA-Finance-Agent: 分布式财报投研助手

本项目是为**金融投研场景**设计的 AI Agent。通过 **LangGraph** 实现 CRAG（修正检索增强生成）架构。

### 🌟 核心亮点
- **分布式协同**：本地 D 盘处理检索（RAG），远端 AutoDL (RTX 3090) 承担 vLLM 审计任务。
- **高密度检索**：针对英伟达财报进行了 1918 个切片的向量化，支持元数据（页码）精准溯源。
- **自愈路由**：当本地知识不足时，Agent 自动调用 Tavily API 进行联网搜索补全信息。

### 🛠️ 技术栈
- **框架**: LangChain, LangGraph (Stateful Multi-agent)
- **推理**: vLLM (Qwen2.5-7B-Instruct), GLM-4-Flash
- **检索**: BGE-M3 (Embedding + Reranker), ChromaDB
- **前端**: Streamlit (流式输出)

### 🚀 快速启动
1. 启动远端 vLLM 并建立 SSH 隧道。
2. 配置 `.env` 文件中的 API Keys。
3. 运行 `python server.py --port 8001`。
4. 运行 `streamlit run app.py`。