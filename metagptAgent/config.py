# config.py
from pydantic_settings import BaseSettings
from typing import Optional, Dict, Any
import os

class AppConfig(BaseSettings):
    # LLM 配置 (通义千问)
    LLM_API_KEY: str = os.getenv("METAGPT_LLM_API_KEY", "")
    LLM_API_TYPE: str = "dashscope"  # 通义千问必须为 "dashscope"
    LLM_MODEL: str = "qwen-max"  # 可选: qwen-max, qwen-plus
    LLM_TEMPERATURE: float = 0.2  # 0.0~1.0
    LLM_ENABLE_SEARCH: bool = True  # 是否启用搜索
    LLM_DEEP_THINKING: bool = True  # 是否开启深度思考（高级推理）
    # 在config.py的AppConfig类中可补充
    TOOL_TIMEOUT: int = 30  # 工具调用超时时间（秒）
    AGENT_TIMEOUT: int = 60  # Agent调用超时时间（秒）
    # Redis 配置
    REDIS_HOST: str = "8.145.37.105"        # Redis 服务器地址 (spring.data.redis.host)
    REDIS_PORT: int = 6379                  # Redis 端口 (spring.data.redis.port)
    REDIS_DB: int = 1                       # Redis 数据库编号 (spring.data.redis.database)
    REDIS_PASSWORD: Optional[str] = "Z2929886zzt."  # Redis 密码 (spring.data.redis.password)
    REDIS_TIMEOUT: int = 3000               # Redis 连接超时时间 毫秒 (spring.data.redis.timeout)
    REDIS_USE: bool = True                  # 是否启用Redis作为缓存/消息队列
    # 项目基础配置
    PROJECT_NAME: str = "metagptAgent"
    LOG_LEVEL: str = "INFO"  # DEBUG/INFO/WARNING/ERROR
    MAX_RETRIES: int = 3  # API 调用重试次数
    LLM_ENABLE_SUMMARY: bool = True  # 是否启用总结功能
    SUMMARY_DEFAULT_LENGTH: str = "简洁"  # 默认总结粒度："简洁"|"详细"
    SUMMARY_MAX_TEXTS: int = 10  # 单次最大总结文本数量

    # 本地知识库配置
    KNOWLEDGE_ENABLE: bool = True  # 是否启用本地知识库
    KNOWLEDGE_PATH: str = "knowledge/docs"  # 文档存放目录
    VECTOR_DB_PATH: str = "knowledge/vector_db"  # 向量数据库存储路径
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"  # 嵌入模型（轻量级适合本地）
    KNOWLEDGE_TOP_K: int = 3  # 检索返回的_topK_结果数

    # FastAPI 配置
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8087

    # 搜索配置
    SEARCH_API_KEY: str = "57a37a590a993806342a2cf618b7d3ddafac58a673d9ee48076246174e888f79"  # SerpAPI密钥
    SEARCH_DEFAULT_NUM_RESULTS: int = 3  # 默认搜索结果数量

    # 校验方法
    def validate_summary_config(self) -> bool:
        if self.LLM_ENABLE_SUMMARY and self.SUMMARY_DEFAULT_LENGTH not in ["简洁", "详细"]:
            raise ValueError("总结粒度必须为 '简洁' 或 '详细'")
        return True
    # ScrapingBee 爬虫配置
    SCRAPINGBEE_API_KEY: str = os.getenv("METAGPT_SCRAPINGBEE_API_KEY", "RMSZ5BNPQPSCNFA2S5LHT8FWCP4CAV4NHOVOMZ8N0XCYP2WQ145F9I481QU18XQCZ1HO02P2X3SLZM1Z")
    SCRAPINGBEE_API_URL: str = "https://app.scrapingbee.com/api/v1/"
    SCRAPINGBEE_DEFAULT_PARAMS: Dict[str, Any] = {
        "render_js": "false",
        "country_code": "cn"
    }
    class Config:
        env_file = ".env"  # 从 .env 文件加载
        env_file_encoding = 'utf-8'
        env_prefix = "METAGPT_"  # 所有环境变量前缀: METAGPT_LLM_MODEL

    # 通义千问专用验证 (确保正确配置)
    def validate_qwen(self) -> bool:
        if self.LLM_API_TYPE != "dashscope":
            raise ValueError("通义千问必须使用 dashscope API 类型")
        if not self.LLM_MODEL.startswith(("qwen-turbo", "qwen-max", "qwen-plus")):
            raise ValueError(f"无效的通义千问模型: {self.LLM_MODEL}")
        return True

    # 深度思考验证 (确保合理使用)
    def validate_deep_thinking(self) -> bool:
        if self.LLM_DEEP_THINKING and self.LLM_MODEL == "qwen-max":
            raise ValueError(
                "qwen-turbo 不支持深度思考！请切换到 qwen-max 或 qwen-plus"
            )
        return True

    # 添加搜索配置验证
    def validate_search_config(self) -> bool:
        if self.LLM_ENABLE_SEARCH and not self.SEARCH_API_KEY:
            raise ValueError("启用搜索功能时，必须提供SEARCH_API_KEY")
        return True

# 创建配置实例
config = AppConfig()

# 用于快速验证配置
if __name__ == "__main__":
    print("✅ 项目配置加载成功!")
    print(f"  • 模型: {config.LLM_MODEL}")
    print(f"  • 温度: {config.LLM_TEMPERATURE}")
    print(f"  • 搜索: {config.LLM_ENABLE_SEARCH}")
    print(f"  • 深度思考: {config.LLM_DEEP_THINKING}")
    print(f"  • 日志级别: {config.LOG_LEVEL}")
    print(f"  • FastAPI监听: {config.API_HOST}:{config.API_PORT}")

    # 验证深度思考配置
    try:
        config.validate_deep_thinking()
        print("  • 深度思考配置有效 ✅")
    except ValueError as e:
        print(f"  • 深度思考配置错误 ❌: {str(e)}")
    print(f"  • 总结功能: {config.LLM_ENABLE_SUMMARY} (默认粒度: {config.SUMMARY_DEFAULT_LENGTH})")
    try:
        config.validate_summary_config()
        print("  • 总结配置有效 ✅")
    except ValueError as e:
        print(f"  • 总结配置错误 ❌: {str(e)}")
    try:
        config.validate_search_config()
        print("  • 搜索配置有效 ✅")
    except ValueError as e:
        print(f"  • 搜索配置错误 ❌: {str(e)}")
    config.validate_qwen()