"""
entity/logger.py

专用于agents/base_agent.py基类的logger适配，避免各agent logger参数未传入或重复配置。
全局唯一、与config.py动态适配，确保日志级别、格式统一。
建议仅由BaseAgent及其子类import使用：from entity.logger import agent_logger
"""

import logging
try:
    from config import config
    _LOG_LEVEL = config.LOG_LEVEL
except Exception:
    # 防止config加载失败时默认INFO
    _LOG_LEVEL = "INFO"

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

logging.basicConfig(level=_LOG_LEVEL, format=_LOG_FORMAT)

agent_logger = logging.getLogger("agent")
agent_logger.setLevel(_LOG_LEVEL)

if not agent_logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    agent_logger.addHandler(handler)

