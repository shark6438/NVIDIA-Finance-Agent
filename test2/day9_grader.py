import os
from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    question: str
    documents: List[str]
    web_search_needed: bool
    generation: str

class GradeDocuments(BaseModel):
    """用于判断文档相关性的二元评分模型"""
    binary_score: Literal["yes", "no"] = Field(
        description="文档是否与问题相关, 'yes' 表示相关, 'no' 表示不相关"
    )

# 初始化 LLM
llm = ChatOpenAI(
    model="glm-4-flash", 
    temperature=0,
    openai_api_key=os.getenv("ZHIPUAI_API_KEY"),
    openai_api_base="https://open.bigmodel.cn/api/paas/v4/"
)

# 【关键修复 1】：增加 method="json_mode"
structured_llm_grader = llm.with_structured_output(GradeDocuments, method="json_mode")

def grade_documents(state: AgentState):
    print("--- 审计员正在核查文档相关性 ---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    search_needed = False

    # 【关键修复 2】：Prompt 中必须明确提到 JSON
    system_prompt = """你是一名专业的财务审计员。
    你的任务是判断所提供的【文档】是否与用户的【问题】相关。
    如果文档包含能回答问题的线索，输出 JSON 格式：{"binary_score": "yes"}。
    如果不相关，输出 JSON 格式：{"binary_score": "no"}。
    不要写任何解释。"""

    for doc in documents:
        res = structured_llm_grader.invoke([
            ("system", system_prompt),
            ("human", f"问题: {question} \n\n 文档内容: {doc}")
        ])
        
        # 此时 res 是一个 GradeDocuments 对象
        if res.binary_score == "yes":
            print("✅ 发现相关文档")
            filtered_docs.append(doc)
        else:
            print("❌ 发现无关干扰项")
            search_needed = True 

    return {
        "documents": filtered_docs, 
        "web_search_needed": search_needed
    }

if __name__ == "__main__":
    test_state_ok = {
        "question": "英伟达营收",
        "documents": ["NVIDIA 2024财年营收达到创纪录的609亿美元。"]
    }
    test_state_noise = {
        "question": "英伟达营收",
        "documents": ["红烧肉的做法：先放糖色，再加老抽。"]
    }

    print("\n测试相关文档:")
    res_ok = grade_documents(test_state_ok)
    print(f"结果记录: {res_ok['documents']}")

    print("\n测试‘做菜’干扰项:")
    res_noise = grade_documents(test_state_noise)
    print(f"web_search_needed 标记: {res_noise['web_search_needed']}")