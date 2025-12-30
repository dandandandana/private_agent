from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from config import config
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage, AIMessage
import tools
from tools import IntentAnalysisTool, SummaryTool

# FastAPI 实例
app = FastAPI(
    title="MetaGPT Agent 后端接口",
    description="LLM智能助手API（MetaGPT Agent）。",
    version="1.0.0"
)

# 允许跨域
origins = [
    "*",  # 实际部署建议限定为你的前端nginx的域名，比如 "http://your-nginx.com"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化LLM和工具（只初始化一次）
llm = ChatTongyi(
    api_key=config.LLM_API_KEY,
    model=config.LLM_MODEL,
    temperature=config.LLM_TEMPERATURE
)
tools.summary_tool = SummaryTool(llm)
tools.intent_tool = IntentAnalysisTool(llm)

from agents.main_agent import MainAgent
main_agent = MainAgent(llm=llm)
# 聊天历史(可选,生产建议Session/DB实现)
messages: List[HumanMessage | AIMessage] = []

# 请求&响应模型
class ChatRequest(BaseModel):
    user_input: str
    messages: Optional[List[dict]] = None  # 用于前端历史同步（可选）

class ChatResponse(BaseModel):
    reply: str

@app.get("/api/init", tags=["MetaGPT"], summary="获取后端初始化配置")
async def api_init():
    return {
        "project": config.PROJECT_NAME,
        "llm_model": config.LLM_MODEL,
        "llm_deep_thinking": config.LLM_DEEP_THINKING,
        "llm_enable_search": config.LLM_ENABLE_SEARCH,
        "summary_length": config.SUMMARY_DEFAULT_LENGTH,
        "summary_enabled": config.LLM_ENABLE_SUMMARY,
    }

@app.post("/api/chat", response_model=ChatResponse, tags=["MetaGPT"], summary="与Agent主逻辑对话")
async def chat_api(req: ChatRequest):
    global messages
    # 支持前端同步历史（可选用dict,此处仅示例，严格生产建议转换成Message对象）
    if req.messages is not None:
        messages.clear()
        for msg in req.messages:
            if msg.get("role") == "user":
                messages.append(HumanMessage(content=msg.get("content", "")))
            elif msg.get("role") == "ai":
                messages.append(AIMessage(content=msg.get("content", "")))
    user_input = req.user_input.strip()
    # 用户快捷指令
    if user_input.lower() in ['exit', 'quit']:
        return ChatResponse(reply="👋 已退出会话")
    if user_input.lower() == 'deep':
        config.LLM_DEEP_THINKING = not config.LLM_DEEP_THINKING
        return ChatResponse(reply=f"🔄 深度思考已 {'开启' if config.LLM_DEEP_THINKING else '关闭'}")
    if user_input.lower() == 'net':
        config.LLM_ENABLE_SEARCH = not config.LLM_ENABLE_SEARCH
        return ChatResponse(reply=f"🌐 联网搜索已 {'开启' if config.LLM_ENABLE_SEARCH else '关闭'}")

    try:
        reply = main_agent.run(user_input, messages)
        return ChatResponse(reply=reply)
    except Exception as e:
        return ChatResponse(reply=f"❌ 错误: {str(e)}")

@app.get("/api/ping", tags=["MetaGPT"], summary="健康检查")
async def api_ping():
    return {"status": "ok"}

# 本地开发支持直接启动
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)