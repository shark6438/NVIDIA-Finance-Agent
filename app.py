import streamlit as st
import requests
import json

# --- 1. 页面配置 ---
st.set_page_config(page_title="英伟达财报专家", page_icon="📈", layout="wide")

st.title("shark 英伟达财报 AI 投研助手")
st.markdown("---")

# --- 2. 侧边栏配置 ---
with st.sidebar:
    st.header("⚙️ 系统配置")
    api_url = st.text_input("后端 API 地址", value="http://127.0.0.1:8001/chat")
    thread_id = st.text_input("会话 ID (Thread ID)", value="beijing_intern_test")
    
    if st.button("清除聊天历史"):
        st.session_state.messages = []
        st.rerun()

    st.info("提示：确保你的 server.py 正在后台运行。")

# --- 3. 初始化聊天历史 ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 4. 渲染历史消息 ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 5. 聊天输入逻辑 ---
if prompt := st.chat_input("请输入关于英伟达财报的问题..."):
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 调用后端并处理流式输出
    with st.chat_message("assistant"):
        placeholder = st.empty()  # 创建一个占位符，用于动态显示字块
        full_response = ""
        
        try:
            # 向 FastAPI 发起 POST 请求，开启流式接收
            payload = {"message": prompt, "thread_id": thread_id}
            response = requests.post(api_url, json=payload, stream=True)
            
            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        # 遵循 SSE 协议解析：data: {"chunk": "..."}
                        decoded_line = line.decode('utf-8')
                        if decoded_line.startswith("data: "):
                            data_str = decoded_line[6:] # 去掉 "data: "
                            
                            if data_str == "[DONE]":
                                break
                            
                            try:
                                data_json = json.loads(data_str)
                                chunk = data_json.get("chunk", "")
                                full_response += chunk
                                # 实时更新网页内容，产生“蹦字”效果
                                placeholder.markdown(full_response + "▌")
                            except:
                                continue
                
                # 完成后去掉光标
                placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                st.error(f"后端报错: {response.status_code}")
                
        except Exception as e:
            st.error(f"连接失败: {str(e)}")