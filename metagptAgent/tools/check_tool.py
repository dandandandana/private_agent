"""
check_tool.py

本模块定义 CheckTool，用于判断用户输入需要调用哪种 agent（意图分析、知识库、RAG、merge_search、网页总结、对话、prompt 等）。
新版：结合 @knowledge/docs/check.txt（新版知识库，含prompt agent类型）中的 agent 类型定义和优先顺序进行判断。
若用户未明确命中，则默认采用 merge_search 和 summary 进行联网搜索及内容总结。
"""

import re
import os
import json
from typing import List, Optional, Dict, Any
from config import config
import logging

logger = logging.getLogger(__name__)

def _load_check_knowledge():
    """
    读取本地知识库文件 check.txt，获取 agent_types 及 priority_order
    """
    try:
        # 路径依赖知识库目录
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        knowledge_path = os.path.join(base_dir, "knowledge", "docs", "check.txt")
        with open(knowledge_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        agent_types = data.get("agent_types", [])
        priority_order = data.get("priority_order", [])
        # 构建关键词表（新版增加prompt相关关键词）
        agent_keywords = {}
        for agent in agent_types:
            name = agent.get("name")
            desc = agent.get("desc", "")
            kw = []
            if name == "intent":
                kw += ["意图", "需求", "目的", "识别", "分析"]
            elif name == "check":
                kw += ["判别", "判断agent", "需要哪些agent", "类型检测"]
            elif name == "knowledge":
                kw += ["本地知识", "知识库", "资料库", "本地文档", "查找资料", "上传文档"]
            elif name == "rag":
                kw += ["rag", "语义检索", "向量检索", "相似文档", "向量库", "嵌入检索"]
            elif name == "merge_search":
                kw += ["搜索", "查找", "查询", "外部信息", "联网", "百度", "google", "必应", "抓取"]
            elif name == "view_web":
                kw += ["http", "https", "网页", "链接", "url"]
            elif name == "summary":
                kw += ["总结", "梳理", "归纳", "精炼", "整理", "概括"]
            elif name == "chat":
                kw += ["对话", "聊天"]
            elif name == "prompt":
                kw += ["prompt", "提示词", "三段式", "生成提示", "模板"]
            # 结合描述里的高频词（有些desc里增加prompt等描述，自动提取）
            kw += [x for x in desc.replace("、", ",").replace("，", ",").split(",") if x.strip()]
            agent_keywords[name] = list(set(kw))
        return agent_types, priority_order, agent_keywords
    except Exception as e:
        logger.error(f"CheckTool知识库加载失败: {e}")
        # 兜底返回标准版本：新增prompt, check, chat等类型（新版默认类型表）
        return [], [
            "view_web", "intent", "knowledge", "rag", "merge_search", "summary", "prompt"
        ], {}

# 初始化加载Agent类型及优先级和关键词
_AGENT_TYPES, _AGENT_PRIORITY, _AGENT_KEYWORDS = _load_check_knowledge()

class CheckTool:
    """
    检查工具，根据最新知识库的 agent_types 定义和顺序，智能判断使用哪些Agent。
    支持新版prompt、check Agent，并兼容chat类型占位但永远不激活。
    """
    def __init__(self):
        self.web_pattern = re.compile(r'(https?://|www\.)')
        self.agent_priority = _AGENT_PRIORITY or [
            "view_web", "intent", "knowledge", "rag", "merge_search", "summary", "prompt"
        ]
        self.agent_keywords = _AGENT_KEYWORDS
        self.agent_types = {ag['name']: ag for ag in _AGENT_TYPES} if _AGENT_TYPES else {}

    def _agent_from_intent(self, expand_summary: str) -> List[str]:
        """
        基于意图分析Agent扩写，结合知识库启发推断agent类型。
        修复：确保意图分析文本不落空、优先级生效、关键词合理落判。
        """
        res = []
        s = expand_summary.strip() if expand_summary else ""
        if not s:
            return []
        s_lower = s.lower()
        for agent in self.agent_priority:
            if agent == "chat" or agent == "check":
                continue  # 永不实际激活chat, check
            keywords = self.agent_keywords.get(agent, [])
            if agent == "view_web":
                # 网址模式特殊处理
                if self.web_pattern.search(s):
                    res.append("view_web")
            if any(word.lower() in s_lower for word in keywords if word.strip()):
                res.append(agent)
        # 按优先序列去重
        out = []
        seen = set()
        for ag in self.agent_priority:
            if ag in res and ag not in seen:
                out.append(ag)
                seen.add(ag)
        return out

    def check(self, *args, **kwargs) -> Dict[str, bool]:
        """
        判断应选用哪些Agent（新版支持prompt, check, chat类型），按知识库表驱动。
        返回如 {"intent": True, "knowledge": False, ...}
        若全未命中，则兜底merge_search + summary。
        修复：不能全部为False时直接导致主流程失效。
        """
        # 自动适配主流程入参
        user_input = kwargs.get("user_input")
        history = kwargs.get("history")
        intent_summary = kwargs.get("intent_summary")
        if user_input is None and args:
            user_input = args[0]
        if history is None and len(args) > 1:
            history = args[1]
        if intent_summary is None and len(args) > 2:
            intent_summary = args[2]

        s = (user_input or "").strip().lower()
        # 为全部agent类型生成开关dict
        result = {ag: False for ag in self.agent_priority}
        # 确保chat、check占位但不激活
        result["chat"] = False
        if "check" not in result and "check" in self.agent_keywords:
            result["check"] = False
        elif "check" in result:
            result["check"] = False

        # 1. url/网页触发 view_web
        if self.web_pattern.search(s):
            result["view_web"] = True

        agent_guess = []
        # 2. 优先采用intent agent的summary文本——这里是主要判定来源
        if intent_summary is not None and isinstance(intent_summary, str) and intent_summary.strip():
            agent_guess = self._agent_from_intent(intent_summary)
        if agent_guess:
            for ag in agent_guess:
                if ag in result:
                    result[ag] = True
            return result

        # 3. 关键词启发（新版支持prompt与check agent的检测）
        for agent in self.agent_priority:
            if agent in ("view_web", "chat", "check"):
                continue
            keywords = self.agent_keywords.get(agent, [])
            if any(k.lower() in s for k in keywords if k.strip()):
                result[agent] = True

        # prompt agent显式启发
        if self.agent_keywords.get("prompt") and any(k.lower() in s for k in self.agent_keywords["prompt"]):
            result["prompt"] = True

        # merge_search 兜底：关键改动，只有全部都没触发时兜底
        # other_agents_triggered不包含merge_search, summary, prompt
        other_agents_triggered = any(
            result[ag] for ag in self.agent_priority if ag not in ("merge_search", "summary", "prompt")
        )
        if not other_agents_triggered:
            result["merge_search"] = True
            if "summary" in result:
                result["summary"] = True
        else:
            # 若输入命中merge_search明示关键词，则merge_search也可再启
            if self.agent_keywords.get("merge_search") and any(k.lower() in s for k in self.agent_keywords["merge_search"]):
                result["merge_search"] = True

        # 禁用chat, check
        result["chat"] = False
        if "check" in result:
            result["check"] = False

        # 修复点：若所有都为False而且优先级列表不含merge_search, summary，兜底至少启merge_search
        if not any(result[ag] for ag in result if ag not in ("chat", "check")):
            result["merge_search"] = True
            if "summary" in result:
                result["summary"] = True

        return result

    def choose_agents(self, *args, **kwargs) -> List[str]:
        """
        顺序返回应调用的agent类型（新版含prompt, check等）。
        若全未命中，则默认merge_search/summary。
        """
        judge = self.check(*args, **kwargs)
        agents = [key for key in self.agent_priority if judge.get(key, False)]
        if not agents:
            # 修复点：确保存至少有一个返回，否则主流程报错
            if getattr(config, "LLM_ENABLE_SEARCH", False):
                return ["merge_search", "summary"]
            else:
                return ["merge_search"]
        return agents

    def choose_agent(self, *args, **kwargs) -> str:
        """
        返回优先级最高且命中的单agent。无则merge_search为兜底。
        """
        agents = self.choose_agents(*args, **kwargs)
        return agents[0] if agents else "merge_search"

# 工具实例化
check_tool = CheckTool()
