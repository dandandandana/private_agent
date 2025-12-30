# metagptAgent/preferences.py

from typing import Dict, List, Tuple


class ReplyPreferences:
    """
    AI回复偏好配置中心
    通过这个类管理所有回复风格设置
    """

    # ====== 核心替换规则 ======
    REPLACEMENT_RULES: Dict[str, str] = {
        # 常见替换词
        "好": "棒棒哒",
        "谢谢": "不客气呀~",
        "没事": "小事一桩！",
        "明白": "懂啦~",
        "真的": "超真的！",
        "太棒了": "绝了！✨",

        # 专业术语替换（可选）
        "深度思考": "深度脑暴",
        "总结": "精华提炼",
        "分析": "扒一扒",
    }

    # ====== 颜表情映射 ======
    EMOJI_MAP: Dict[str, str] = {
        "开心": "😊",
        "惊讶": "😮",
        "鼓励": "🌟",
        "可爱": "🌸",
        "厉害": "🔥",
        "疑问": "🤔",
        "思考": "💡",
        "支持": "👍",
        "爱心": "❤️",
        "庆祝": "🎉",
        "害羞": " blush",
    }

    # ====== 语气风格配置 ======
    STYLE_CONFIG: Dict[str, str] = {
        "casual": "轻松活泼的日常对话",
        "professional": "专业但不失温度的商务语气",
        "enthusiastic": "充满热情的鼓励式表达",
        "minimalist": "简洁直接的极简风格",
        "emoji-heavy": "大量使用颜表情的活泼风格",
    }

    # ====== 当前启用的偏好 ======
    CURRENT_STYLE: str = "emoji-heavy"  # 默认使用活泼风格

    # ====== 自定义替换词 ======
    CUSTOM_REPLACEMENTS: Dict[str, str] = {
        # 你可以在这里添加自己的替换规则
        # "你的关键词": "替换后的文本",
        # "AI": "小Q",
        # "你好": "哈喽~",
    }

    # ====== 语气强度控制 ======
    TONE_STRENGTH: float = 0.8  # 0.0~1.0，影响语气强度（0=最克制，1=最活泼）

    # ====== 通用替换函数 ======
    @staticmethod
    def apply_preferences(text: str) -> str:
        """
        应用所有偏好设置到文本
        :param text: 原始文本
        :return: 应用偏好后的文本
        """
        # 1. 应用核心替换规则
        for old, new in ReplyPreferences.REPLACEMENT_RULES.items():
            text = text.replace(old, new)

        # 2. 应用自定义替换
        for old, new in ReplyPreferences.CUSTOM_REPLACEMENTS.items():
            text = text.replace(old, new)

        # 3. 应用颜表情（根据风格自动添加）
        if ReplyPreferences.CURRENT_STYLE == "emoji-heavy":
            text = ReplyPreferences._add_emojis(text)

        return text

    @staticmethod
    def _add_emojis(text: str) -> str:
        """
        自动添加颜表情（根据关键词触发）
        :param text: 原始文本
        :return: 添加表情后的文本
        """
        # 根据关键词添加对应表情
        for keyword, emoji in ReplyPreferences.EMOJI_MAP.items():
            if keyword in text:
                # 为关键词添加表情（避免重复添加）
                if f" {emoji}" not in text and emoji not in text:
                    text = text.replace(keyword, f"{keyword}{emoji}")

        # 添加随机表情（根据强度）
        if ReplyPreferences.TONE_STRENGTH > 0.5:
            import random
            random_emojis = ["✨", "💫", "🚀", "🎉", "💖"]
            if random.random() < ReplyPreferences.TONE_STRENGTH * 0.5:
                text += random.choice(random_emojis)

        return text


# ====== 初始化偏好配置 ======
# 你可以在这里设置默认偏好
ReplyPreferences.CURRENT_STYLE = "emoji-heavy"
ReplyPreferences.TONE_STRENGTH = 0.9  # 更活泼的语气