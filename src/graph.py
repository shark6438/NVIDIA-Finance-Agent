import os
from typing import List, TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# LangChain & LangGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END, add_messages

# 导入本地组件
from .retriever import FinancialRetriever

load_dotenv()

# --- 1. 状态定义 ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    documents: List[str]  # 现在存储的是带元数据的格式化字符串
    web_search_needed: bool

# --- 2. 结构化输出模具 ---
class GradeDocuments(BaseModel):
    binary_score: Literal["yes", "no"] = Field(
        default="no", 
        description="文档内容是否足以回答用户提出的问题"
    )

# --- 3. 智能体节点类 ---
class FinanceAgentGraph:
    def __init__(self):
        # 1. 初始化主推理模型 (Qwen2.5 on AutoDL)
        self.llm = ChatOpenAI(
            model="qwen2.5",
            openai_api_key="EMPTY",
            openai_api_base="http://127.0.0.1:6006/v1",  # 对应 SSH 隧道端口
            temperature=0, 
            streaming=True
        )

        # 2. 初始化审计模型 (绑定结构化输出)
        # 确保 invoke() 返回的对象具有 .binary_score 属性
        self.grader_llm = self.llm.with_structured_output(GradeDocuments)

    def set_retriever(self, retriever_instance: FinancialRetriever):
        self.retriever = retriever_instance

    def retrieve_node(self, state: AgentState):
        print("--- [Node] 检索本地财报 (D盘向量库) ---")
        last_query = state["messages"][-1].content
        # 从本地 1918 个切片中检索最相关的 3 个
        results = self.retriever.search(last_query, top_k=3)
        
        # 核心修改：封装元数据（文件名与页码）
        formatted_docs = []
        for i, res in enumerate(results):
            source = res.get('metadata', {}).get('source', '未知文件')
            page = res.get('metadata', {}).get('page', 'N/A')
            doc_str = f"【资料ID: {i+1}】\n来源: {source}\n页码: {page}\n内容: {res['content']}"
            formatted_docs.append(doc_str)
            
        return {"documents": formatted_docs}

    def grade_node(self, state: AgentState):
        print("--- [Node] 审计相关性 (远端 GPU 算力) ---")
        question = state["messages"][-1].content
        documents = state["documents"]
        filtered_docs = []
        search_needed = False
        
        system_prompt = "你是一名财务审计专家。判断提供的文档片段是否包含回答问题所需的关键财务数据。请严格输出 JSON 格式。"
        
        for doc in documents:
            res = self.grader_llm.invoke([
                ("system", system_prompt),
                ("human", f"问题: {question} \n\n 待审计文档: {doc}")
            ])
            # 只有审计通过的文档才会被送入下一步
            if res.binary_score == "yes":
                filtered_docs.append(doc)
            else:
                search_needed = True  # 只要有一份不达标，就考虑联网补充信息
        
        return {"documents": filtered_docs, "web_search_needed": search_needed}

    def web_search_node(self, state: AgentState):
        print("--- [Node] 联网搜索 (Tavily API) ---")
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        
        question = state["messages"][-1].content
        response = tavily.search(query=question, search_depth="advanced", k=3)
        
        # 将联网搜索结果也格式化为一致的标签格式
        new_contents = []
        for i, res in enumerate(response.get("results", [])):
            web_doc = f"【资料ID: Web-{i+1}】\n来源: {res['url']}\n内容: {res['content']}"
            new_contents.append(web_doc)
        
        return {"documents": state["documents"] + new_contents, "web_search_needed": False}

    def generate_node(self, state: AgentState):
        print("--- [Node] 生成研报 (GLM-4 云端合成) ---")
        context = "\n\n---\n\n".join(state["documents"])
        
        system_msg = f"""你是一名资深的金融分析师。请根据参考资料撰写专业的答复。
        
        【写作规范】:
        1. 必须基于资料回答，若资料不足请说明。
        2. 必须在引用信息的句子末尾标注资料来源，格式为 [n] 或 [Web-n]。
        3. 回答最后必须列出“参考源清单”，列出每个 ID 对应的文件名和页码（或网址）。
        
        【参考资料】:
        {context}"""

        # 这里的模型可以根据需求切换，目前建议使用 GLM-4 保证中文研报质量
        streaming_llm = ChatOpenAI(
            model="glm-4-flash", 
            temperature=0.2,
            streaming=True, 
            openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
            openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
        )

        res = streaming_llm.invoke([("system", system_msg)] + state["messages"])
        return {"messages": [res]}

    def decide_to_generate(self, state: AgentState):
        # 路由逻辑：如果审计不通过或完全没搜到资料，则去联网
        if state["web_search_needed"] or not state["documents"]:
            print("--- [Router] 本地知识不足，转向联网搜索 ---")
            return "web_search"
        print("--- [Router] 资料充足，转向研报生成 ---")
        return "generate"

    def compile_graph(self, checkpointer):
        workflow = StateGraph(AgentState)
        
        # 定义节点
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("grade", self.grade_node)
        workflow.add_node("web_search", self.web_search_node)
        workflow.add_node("generate", self.generate_node)

        # 逻辑连线
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges("grade", self.decide_to_generate, {
            "web_search": "web_search",
            "generate": "generate"
        })
        workflow.add_edge("web_search", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile(checkpointer=checkpointer)