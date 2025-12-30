from typing import List, Optional, Any
from langchain_core.messages import BaseMessage, HumanMessage
import logging
import os

# 可直接作为默认LLM的导入与初始化（如ChatTongyi）
try:
    from langchain_community.chat_models import ChatTongyi
    _DEFAULT_LLM = ChatTongyi()
except Exception as _e:
    _DEFAULT_LLM = None  # 若初始化出错仍允许使用，但应警告

# 配置日志
logger = logging.getLogger(__name__)

# 读取意图扩写知识库内容（只读一次，后续缓存）
def _load_intent_knowledge(knowledge_path: str = "knowledge/docs/intent.txt") -> str:
    if not os.path.exists(knowledge_path):
        logger.warning(f"意图知识库文件不存在: {knowledge_path}")
        return ""
    with open(knowledge_path, "r", encoding="utf-8") as f:
        return f.read()

INTENT_KNOWLEDGE = _load_intent_knowledge()

class IntentAnalysisTool:
    """
    用户意图分析工具
    - 支持用户提问核心意图抽取
    - 支持基于intent知识库进行短需求智能扩写与场景判断
    """

    def __init__(self, llm: Any = None):
        """
        :param llm: 可选，传入LLM实例。默认自动用ChatTongyi实例。
        """
        if llm is None:
            if _DEFAULT_LLM is None:
                raise ValueError("IntentAnalysisTool 初始化失败：未能自动实例化默认LLM（如 ChatTongyi），请手动传入llm实例。")
            self.llm = _DEFAULT_LLM
        else:
            self.llm = llm  # 复用LLM实例（如 ChatTongyi 等）
        self.max_history_length = 3  # 最多参考的历史对话条数

    def _generate_intent_prompt(self, user_input: str, history: Optional[List[BaseMessage]] = None) -> str:
        """生成意图分析提示词"""
        history_context = ""
        if history:
            recent_history = history[-self.max_history_length:] if len(history) > self.max_history_length else history
            history_context = "\n".join([
                f"{'用户' if isinstance(msg, HumanMessage) else 'AI'}：{getattr(msg, 'content', str(msg))[:50]}..."
                for msg in recent_history
            ])

        # 综合 knowledge/docs/intent.txt 内容作为背景模板，要求LLM补全和分析
        return f"""
你是AI智能助手，以下是为AI意图识别与Agent分派工具提供的典型扩充示例和操作规范：

{INTENT_KNOWLEDGE}

现在请你根据这些知识，对下方用户输入进行分析：
用户当前输入：{user_input}
{"对话历史参考：" + history_context if history_context else ""}

请严格遵循如下步骤输出：
1. 判断该输入属于哪类意图或需求场景；
2. 若发现用户句子为短句、关键词或省略表达，请补全为“用户想要xxx，需要yyy”等完整陈述，根据案例风格进行智能扩写；
3. 指出是否需要联网或本地知识库支持；
4. 总结为一句不超过50字的完整、简明的需求扩写或意图分析。

直接输出扩写结果，不需解释。
"""

    def expand_intent(self, user_input: str, history: Optional[List[BaseMessage]] = None) -> Optional[str]:
        """
        基于intent知识库与LLM，自动扩写用户的短需求为完整需求描述

        Args:
            user_input: 用户当前输入内容
            history: 对话历史消息列表

        Returns:
            需求扩写字符串，失败时返回None
        """
        if not user_input or not user_input.strip():
            logger.warning("用户输入为空，无法扩写需求")
            return None

        try:
            prompt = self._generate_intent_prompt(user_input, history)
            response = self.llm.invoke(prompt)
            if isinstance(response, str):
                expand_summary = response.strip()
            elif hasattr(response, "content"):
                expand_summary = getattr(response, "content", "")
                if expand_summary:
                    expand_summary = expand_summary.strip()
                else:
                    expand_summary = ""
            else:
                logger.error(f"需求扩写返回不可识别的类型: {type(response)}，内容: {response}")
                return None

            if not expand_summary:
                logger.warning("LLM返回空需求扩写结果")
                return None

            logger.debug(f"用户输入扩写结果: {expand_summary}")
            return expand_summary
        except Exception as e:
            logger.error(f"需求扩写工具（意图扩写）调用失败: {str(e)}")
            return None

    def analyze_intent(
            self,
            user_input: str,
            history: Optional[List[BaseMessage]] = None
    ) -> Optional[str]:
        """
        分析用户输入的意图（输出短总结）

        Args:
            user_input: 用户当前输入内容
            history: 对话历史消息列表

        Returns:
            意图总结字符串，失败时返回None
        """
        # 用 expand_intent 也可以进行短需求扩写，可以灵活切换
        return self.expand_intent(user_input, history)