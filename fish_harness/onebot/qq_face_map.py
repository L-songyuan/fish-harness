"""Clean-room mapping for common classic QQ system face IDs.

Provides concise Chinese descriptions for widely used classic QQ face codes and
gracefully falls back to ``[QQ表情#{face_id}]`` for any unmapped or newer ID.
"""

from __future__ import annotations

from typing import Optional


QQ_FACE_DESCRIPTIONS: dict[str, str] = {
    "0": "惊讶",
    "1": "撇嘴",
    "2": "色",
    "3": "发呆",
    "4": "得意",
    "5": "流泪",
    "6": "害羞",
    "7": "闭嘴",
    "8": "睡",
    "9": "大哭",
    "10": "尴尬",
    "11": "发怒",
    "12": "调皮",
    "13": "呲牙",
    "14": "微笑",
    "15": "难过",
    "16": "酷",
    "18": "抓狂",
    "19": "吐",
    "20": "偷笑",
    "21": "可爱",
    "22": "白眼",
    "23": "傲慢",
    "24": "饥饿",
    "25": "困",
    "26": "惊恐",
    "27": "流汗",
    "28": "憨笑",
    "29": "悠闲",
    "30": "奋斗",
    "31": "咒骂",
    "32": "疑问",
    "33": "嘘",
    "34": "晕",
    "36": "衰",
    "37": "骷髅",
    "38": "敲打",
    "39": "再见",
    "49": "拥抱",
    "53": "蛋糕",
    "63": "玫瑰",
    "66": "爱心",
    "74": "太阳",
    "75": "月亮",
    "76": "赞",
    "77": "踩",
    "78": "握手",
    "79": "胜利",
    "89": "西瓜",
    "96": "冷汗",
    "97": "擦汗",
    "98": "抠鼻",
    "99": "鼓掌",
    "101": "坏笑",
    "106": "委屈",
    "107": "快哭了",
    "109": "亲亲",
    "111": "可怜",
    "175": "静静看",
    "176": "小纠结",
    "178": "斜眼笑",
    "179": "doge",
    "181": "戳一戳",
    "182": "笑哭",
    "277": "汪汪",
    "285": "摸鱼",
    "297": "拜谢",
    "319": "比心",
}

_NAME_TO_ID: dict[str, str] = {
    label.lower(): face_id for face_id, label in QQ_FACE_DESCRIPTIONS.items()
}


def describe_qq_face(face_id: int | str) -> str:
    """Return a concise readable label for a QQ system face ID.

    Unmapped IDs fall back gracefully to ``[QQ表情#{face_id}]``.
    """
    key = str(face_id).strip()
    if not key:
        return "[QQ表情]"
    label = QQ_FACE_DESCRIPTIONS.get(key)
    if label:
        return f"[QQ表情:{label}]"
    return f"[QQ表情#{key}]"


def find_qq_face_id_by_name(name: str) -> Optional[str]:
    """Resolve a classic QQ face name (e.g. ``微笑`` or ``doge``) back to its numeric ID."""
    cleaned = str(name or "").strip().lstrip("/").lower()
    if not cleaned:
        return None
    return _NAME_TO_ID.get(cleaned)


__all__ = [
    "QQ_FACE_DESCRIPTIONS",
    "describe_qq_face",
    "find_qq_face_id_by_name",
]
