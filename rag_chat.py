# 1. 导入必要的工具包
# ==============================================================================
import streamlit as st  # 导入 Streamlit 库，用于快速制作网页界面
from openai import OpenAI  # 导入 OpenAI 官方库，用于和 DeepSeek 的 API 对话
import pdfplumber  # 导入 PDF 读取库，用于从 PDF 文件中提取文字
import os
import docx2txt

# --- 下面是 RAG (检索增强生成) 核心相关的库 ---
# 用于把长文章切成小块的工具
# ✅ 新写法 (推荐)
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 用于构建向量数据库的工具 (这里用 FAISS，因为它安装简单，不需要 C++ 编译环境)
from langchain_community.vectorstores import FAISS
# 用于把文字变成向量（数学坐标）的模型
from langchain_huggingface import HuggingFaceEmbeddings

# ==============================================================================
# 2. 页面基础设置
# ==============================================================================
st.title("📚 zylsr版本  AI 助手 (RAG版 - FAISS)")  # 设置网页的大标题

# 初始化 OpenAI 客户端 (连接 DeepSeek)
client = OpenAI(
    # ⚠️ 严重警告：这里必须换成你自己的 DeepSeek API Key
    api_key=st.secrets["DEEPSEEK_API_KEY"],
   # api_key="sk-2603c114350b46ee9d619acda2c3e2c9",
    base_url="https://api.deepseek.com"  # 指向 DeepSeek 的服务器地址
)


# ==============================================================================
# 3. 初始化嵌入模型 (Embedding Model)
# ------------------------------------------------------------------------------
# 这个模型的作用是把"汉字"翻译成"一串数字列表"，这样电脑才能计算两句话的相似度。
# 我们使用 @st.cache_resource 装饰器，让这个模型只加载一次，
# 防止每次你点按钮，网页都重新下载和加载模型（那会非常慢）。
# ==============================================================================
@st.cache_resource
def get_embedding_model():
    # 使用 HuggingFace 上免费且轻量的模型 'all-MiniLM-L6-v2'
    # 第一次运行时，它会自动从网上下载约 100MB 的模型文件到你电脑
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


# 调用上面的函数，加载模型并赋值给变量 embedding_model
embedding_model = get_embedding_model()


# ==============================================================================
# 4. 核心功能函数：构建知识库
# ------------------------------------------------------------------------------
# 这个函数负责把一大坨文本（text_content）变成一个可以搜索的数据库（vector_store）
# ==============================================================================
def build_vector_store(text_content):
    # (1) 创建切割器
    # chunk_size=500: 把文章切成每块 500 个字
    # chunk_overlap=50: 每块之间保留 50 个字的重叠（防止一句话刚好被切成两半，意思不连贯）
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)



    # (2) 执行切割，得到一堆小片段 (chunks)
    chunks = splitter.split_text(text_content)


    # === 监控代码开始：查看切块结果 ===
    with st.expander("🕵️‍♂️ [调试] 点击查看切分后的文本块"):
        st.write(f"✅ 一共切成了 {len(chunks)} 块")
        # 只显示前3块，避免刷屏
        for i, chunk in enumerate(chunks[:3]):
            st.write(f"--- 第 {i + 1} 块 ---")
            st.write(chunk)  # 如果你的 chunk 是对象，可能要写 chunk.page_content
    # === 监控代码结束 ===




    # 在网页上显示一行小字，告诉用户切了多少块
    st.write(f"📖 正在把书切成 {len(chunks)} 个小块...")



    # (3) 创建向量数据库
    # FAISS.from_texts 会做两件事：
    #   a. 调用 embedding_model 把每个小块文字变成向量
    #   b. 建立一个高效的索引，方便以后快速搜索
    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embedding_model
    )

    # 把建好的库返回出去
    return vector_store


# # ==============================================================================
# # 5. 侧边栏：文件上传区域
# # ==============================================================================
# with st.sidebar:  # 进入侧边栏布局
#     st.header("📂 知识库上传")  # 侧边栏标题
#
#     # 创建上传按钮，限制只能传 PDF
#     uploaded_file = st.file_uploader("上传长文档 (PDF)", type=["pdf"])
#
#     # 逻辑判断：
#     # 1. 如果用户上传了文件 (uploaded_file 存在)
#     # 2. 并且这个文件还没被处理过 ("vector_store" 不在 st.session_state 记忆里)
#     if uploaded_file and "vector_store" not in st.session_state:
#         text_content = ""  # 准备一个空字符串存全文
#
#         # 简单的 PDF 读取逻辑
#         if uploaded_file.name.endswith(".pdf"):
#             try:
#                 # 打开 PDF 文件
#                 with pdfplumber.open(uploaded_file) as pdf:
#                     # 遍历每一页
#                     for page in pdf.pages:
#                         # 提取这一页的文字
#                         text = page.extract_text()
#                         if text:
#                             text_content += text + "\n"  # 拼接到全文里
#
#                 # 提示读取成功
#                 st.success(f"PDF 读取完成，共 {len(text_content)} 字。")
#
#                 # === 关键步骤：调用刚才写的函数建库 ===
#                 with st.spinner("正在把书塞进大脑... (构建索引)"):  # 显示一个转圈圈的加载动画
#                     # 建好库后，把它存进 session_state 这个"保险箱"里
#                     # 这样网页刷新后，库还在，不用重新建
#                     st.session_state["vector_store"] = build_vector_store(text_content)
#
#                 st.success("✅ 知识库构建完成！")  # 成功提示
#
#             except Exception as e:
#                 # 如果出错了，显示错误信息
#                 st.error(f"读取失败: {e}")
#
#     # 清空按钮：如果用户想换一本书，点击这个按钮
#     if st.button("🗑️ 清空知识库"):
#         # 如果记忆里有库，就删掉它
#         if "vector_store" in st.session_state:
#             del st.session_state["vector_store"]
#         st.rerun()  # 强制刷新网页，重置状态

# ==============================================================================
# 5. 侧边栏：知识库管理 (升级版：支持保存和加载)
# ==============================================================================
with st.sidebar:
    st.header("📂 知识库管理")

    # --- 功能 A: 加载旧记忆 ---
    # 检查电脑里有没有一个叫 "my_knowledge_base" 的文件夹
    if os.path.exists("my_knowledge_base"):
        st.write("💿 发现已保存的知识库！")
        if st.button("🔄 加载旧知识库"):
            with st.spinner("正在读取硬盘里的记忆..."):
                # 关键代码：从硬盘加载索引
                # allow_dangerous_deserialization=True 是必须的，为了防止加载恶意文件（这里是我们自己存的，所以安全）
                st.session_state["vector_store"] = FAISS.load_local(
                    "my_knowledge_base",
                    embedding_model,
                    allow_dangerous_deserialization=True
                )
            st.success("✅ 老知识库加载成功！")

    st.divider()  # 画一条分割线

    # --- 功能 B: 上传新文档 ---
    uploaded_file = st.file_uploader("上传文档 (PDF/Word/Txt)", type=["pdf", "docx", "txt"])

    if uploaded_file:
        # 如果用户上传了新文件，且还没有处理过
        if st.button("🚀 开始处理新文件"):
            text_content = ""

            # --- 新的通用读取逻辑 ---
            if uploaded_file is not None:
                # 获取文件名后缀 (比如 .pdf, .docx)
                file_extension = os.path.splitext(uploaded_file.name)[1].lower()

                try:
                    # 1. 处理 PDF
                    if file_extension == ".pdf":
                        with pdfplumber.open(uploaded_file) as pdf:
                            for page in pdf.pages:
                                text = page.extract_text()
                                if text: text_content += text + "\n"

                    # 2. 处理 Word (.docx)
                    elif file_extension == ".docx":
                        # docx2txt 可以直接从二进制流里提取文字
                        text_content = docx2txt.process(uploaded_file)

                    # 3. 处理 TXT (.txt)
                    elif file_extension == ".txt":
                        # txt 需要注意编码，通常是 utf-8
                        text_content = uploaded_file.read().decode("utf-8")

                    else:
                        st.error("不支持的文件格式！只支持 PDF, DOCX, TXT。")
                        st.stop()

                    # --- 下面是通用的建库逻辑 (不用改) ---
                    st.success(f"读取完成，共 {len(text_content)} 字。")

                    # 如果内容太少，可能是空文件
                    if len(text_content.strip()) < 10:
                        st.warning("这就尴尬了...文件里好像没几个字？")
                    else:
                        with st.spinner("正在构建新索引..."):
                            st.session_state["vector_store"] = build_vector_store(text_content)
                        st.success("✅ 新知识库构建完成！")

                except Exception as e:
                    st.error(f"读取文件时发生了错误: {e}")

    st.divider()

    # --- 功能 C: 保存当前知识库 ---
    # 只有当内存里有知识库时，才显示保存按钮
    if "vector_store" in st.session_state:
        st.write("🧠 当前大脑已就绪")
        if st.button("💾 保存当前知识库到硬盘"):
            # 关键代码：保存到本地文件夹 "my_knowledge_base"
            st.session_state["vector_store"].save_local("my_knowledge_base")
            st.success("✅ 保存成功！下次启动可以直接加载了。")

        # 清空按钮
        if st.button("🗑️ 清空当前记忆"):
            del st.session_state["vector_store"]
            st.rerun()

# ==============================================================================


st.divider()  # 画一条分割线

# --- 功能 D: 模型参数调优 ---
st.header("⚙️ 思维调节")

# 1. 创造力滑块 (Temperature)
# 范围 0.0 到 1.5，默认 0.7
temperature = st.slider(
    "🧠 创造力 (Temperature)",
    min_value=0.0,
    max_value=1.5,
    value=0.7,
    step=0.1,
    help="数值越高，回答越发散有趣；数值越低，回答越严谨固定。"
)

# 2. 检索数量滑块 (Top K)
# 范围 1 到 10，默认 3
k_value = st.slider(
    "📚 每次参考片段数 (Top K)",
    min_value=1,
    max_value=10,
    value=3,
    step=1,
    help="数值越高，AI 读的内容越多，但速度变慢；数值越低，回答越精简。"
)



# ==============================================================================
# 6. 辅助函数：问题改写 (Contextualize Question)
# ------------------------------------------------------------------------------
# 这个函数的作用是：结合上下文，把用户的"短问题"改成"独立的长问题"
# ==============================================================================
def get_standalone_question(messages, current_question):
    # 提取最近的 2 轮对话作为上下文 (太远了没必要)
    # 格式：User: xxx / Assistant: xxx
    history_text = ""
    for msg in messages[-4:]:  # 取最后4条消息
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    # 构造改写任务的提示词
    rewrite_prompt = f"""
    给定以下对话历史和用户最新的问题，请把用户的问题改写成一个独立的、完整的句子。
    如果用户的问题已经很完整，或者跟上下文无关，就保持原样。
    不要回答问题，只负责改写问题！

    === 对话历史 ===
    {history_text}

    === 用户最新问题 ===
    {current_question}

    === 改写后的独立问题 ===
    """

    # 调用 AI 进行改写 (这是一个快速的中间步骤)
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": rewrite_prompt}],
        temperature=0.1  # 改写要严谨，不要发散
    )

    return response.choices[0].message.content.strip()



# 7. 主聊天界面逻辑
# ==============================================================================

# (1) 初始化聊天历史
# 如果记忆里没有 messages，就新建一个列表，并放入系统提示词
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "system", "content": "你是一个基于知识库的 AI 助手。"}]

# (2) 显示历史消息
# 遍历 messages 列表，把之前的对话画在屏幕上
for msg in st.session_state["messages"]:
    if msg["role"] != "system":  # 系统提示词不显示给用户看
        with st.chat_message(msg["role"]):  # 根据角色(user/assistant)自动选头像
            st.write(msg["content"])

# (3) 接收用户输入
user_input = st.chat_input("问问关于这本书的任何细节...")

# (4) 处理用户输入
if user_input:
    # --- 步骤 A: 这是一个需要联网搜索的问题吗？ ---
    # 默认假设不需要改写
    search_query = user_input

    # 如果有历史记录，我们先尝试改写问题
    if len(st.session_state["messages"]) > 1:
        with st.spinner("🤔 正在思考你的言外之意..."):
            standalone_question = get_standalone_question(st.session_state["messages"], user_input)

            # 在调试框里显示改写结果 (让你看到 AI 有多聪明)
            with st.expander(f"🧠 [调试] 问题重写"):
                st.write(f"原问题: {user_input}")
                st.write(f"改写后: {standalone_question}")

            # 把改写后的问题作为搜索关键词
            search_query = standalone_question

    final_prompt = user_input  # 最终发给 AI 回答时，还是把用户原话发过去，比较自然

    # --- 步骤 B: RAG 核心检索 ---
    if "vector_store" in st.session_state:
        vector_store = st.session_state["vector_store"]

        # ⚠️ 关键点：这里用 search_query (改写后的) 去搜，而不是 user_input
        docs = vector_store.similarity_search(search_query, k=k_value)

        # 监控搜索结果
        with st.expander(f"🔍 [调试] 基于 '{search_query}' 的检索结果"):
            for i, doc in enumerate(docs):
                st.info(f"📄 参考片段 {i + 1}")
                st.write(doc.page_content)

        context_text = "\n\n".join([doc.page_content for doc in docs])

        final_prompt = f"""
        基于以下参考资料回答用户问题。

        === 参考资料 ===
        {context_text}

        === 用户问题 ===
        {user_input} 
        """

        # (可选功能) 在网页上展开一个小窗口，让你看到 AI 到底参考了书里的哪几段话
        # 这对于调试非常有帮助，让你知道它有没有找对地方
        with st.expander("🕵️‍♂️ AI 查阅到的原文片段"):
            st.text(context_text)

    # === 发送请求给 AI ===

    # 1. 在网页上显示用户说的话
    with st.chat_message("user"):
        st.write(user_input)

    # 2. 把含有参考资料的 prompt 存入历史记录
    # (注意：为了让 AI 记得上下文，我们存入的是 final_prompt)
    st.session_state["messages"].append({"role": "user", "content": final_prompt})

    # 3. 调用 AI 并显示流式回复
    with st.chat_message("assistant"):
        # 调用 DeepSeek API
        stream = client.chat.completions.create(
            model="deepseek-chat",
            messages=st.session_state["messages"],
            stream=True,  # 开启打字机效果
            temperature = temperature
        )
        # 实时显示 AI 的回复
        response = st.write_stream(stream)

    # 4. 把 AI 的回复存入历史记录
    st.session_state["messages"].append({"role": "assistant", "content": response})