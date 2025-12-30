# metagptAgent/knowledge/user_intent_summary.py
from typing import List, Optional, Dict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.chat_models import ChatTongyi
from config import config
import logging
from datetime import datetime

# 配置日志
logger = logging.getLogger(__name__)


class UserIntentAnalyzer:
    """分析并总结用户提问意图的工具类"""

    def __init__(self, llm: ChatTongyi):
        self.llm = llm
        self.intent_history: Dict[str, str] = {}  # 存储意图总结历史 {会话ID: 意图总结}
        self.current_session_id: Optional[str] = None  # 当前会话ID

    def set_session(self, session_id: str):
        """设置当前会话ID"""
        self.current_session_id = session_id
        logger.debug(f"已设置当前会话ID: {session_id}")

    def _generate_intent_prompt(self, user_input: str, history: List[BaseMessage] = None) -> str:
        """生成用于分析用户意图的提示词"""
        history_context = ""
        if history:
            history_context = "\n".join([
                f"{'用户' if isinstance(msg, HumanMessage) else 'AI'}：{msg.content[:50]}..."
                for msg in history[-3:]  # 只取最近3条历史
            ])

        return f"""请分析用户的真实需求和意图：
用户当前输入：{user_input}
{"对话历史参考：" + history_context if history_context else ""}

要求：
1. 提炼用户的核心诉求（是什么问题/需求）
2. 判断是否需要外部信息支持（是/否）
3. 总结为简洁的一句话（不超过50字）
"""

    def analyze_intent(
            self,
            user_input: str,
            history: List[BaseMessage] = None
    ) -> Optional[str]:
        """
        分析用户输入的意图

        Args:
            user_input: 用户当前输入内容
            history: 对话历史消息列表

        Returns:
            意图总结字符串，失败时返回None
        """
        if not user_input.strip():
            logger.warning("用户输入为空，无法分析意图")
            return None

        try:
            prompt = self._generate_intent_prompt(user_input, history)
            response = self.llm.invoke(prompt)
            intent_summary = response.content.strip()

            # 保存到历史记录
            if self.current_session_id:
                self.intent_history[self.current_session_id] = intent_summary

            logger.debug(f"用户意图分析结果: {intent_summary}")
            return intent_summary

        except Exception as e:
            logger.error(f"用户意图分析失败: {str(e)}")
            return None

    def get_intent_history(self) -> Dict[str, str]:
        """获取所有会话的意图历史"""
        return self.intent_history

    def export_intent_summary(self, file_path: str = "knowledge/intent_summary.txt") -> bool:
        """
        导出意图总结到文件

        Args:
            file_path: 导出文件路径

        Returns:
            导出成功与否
        """
        try:
            with open(file_path, "a", encoding="utf-8") as f:
                f.write(f"===== 意图总结导出 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                for session_id, intent in self.intent_history.items():
                    f.write(f"会话ID: {session_id}\n意图: {intent}\n\n")
                f.write("=" * 50 + "\n\n")
            logger.info(f"意图总结已导出至 {file_path}")
            return True
        except Exception as e:
            logger.error(f"意图总结导出失败: {str(e)}")
            return False