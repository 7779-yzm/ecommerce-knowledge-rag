"""中文文本处理：归一化、领域词典分词、句子切分。不依赖 jieba，保证零外部词典文件也能跑。

分词策略（用于 BM25 与哈希向量）：
1. 英文/数字：整体保留为 token；
2. 中文：优先用领域词典做最大匹配，切出「七天无理由」「运费险」这类业务术语；
3. 中文：再补相邻二字组合（bigram），保证未登录词也有召回能力。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

CJK_RUN = re.compile(r"[0-9\u4e00-\u9fff]+")
LATIN = re.compile(r"[a-zA-Z][a-zA-Z0-9._%+\-]*")
SENT_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n+")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")

STOPWORDS = {
    "的", "了", "吗", "呢", "吧", "啊", "呀", "是", "有", "在", "和", "与", "或", "及", "我", "你", "他", "她", "它",
    "我们", "你们", "他们", "请问", "一下", "怎么", "如何", "什么", "哪些", "哪个", "多少", "可以", "能否", "是否",
    "需要", "这个", "那个", "这", "那", "就是", "还有", "以及", "但是", "因为", "所以", "如果", "现在", "麻烦",
    "告诉", "帮我", "想问", "想了解", "的话", "一个", "一些", "进行", "时候", "情况", "问题", "相关", "具体",
}

# 虚词字符：由两个虚词组成的 bigram（如「能不」「还能」「多少」）对检索只有噪声
FUNCTION_CHARS = set("的了是在有和与或及我你他她它吗呢吧啊呀怎么哪些多少几能可会要就都也很更最不没别让给对从向为以而且但如若则其这那样个们哦嘛么什")


def _cn_number_to_arabic(text: str) -> str:
    """把常见中文数字（0-99）转成阿拉伯数字，便于「七天」与「7日」对齐。"""
    mapping = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

    def repl(match: re.Match) -> str:
        token = match.group(0)
        if "十" in token:
            head, _, tail = token.partition("十")
            tens = mapping.get(head, 1) if head else 1
            ones = mapping.get(tail, 0) if tail else 0
            return str(tens * 10 + ones)
        return str(mapping.get(token, token))

    return re.sub(r"[零一二两三四五六七八九十]{1,3}", repl, text)


def normalize(text: str) -> str:
    """全角转半角、统一大小写、压缩空白。"""
    if not text:
        return ""
    chars = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            chars.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            chars.append(chr(code - 0xFEE0))
        else:
            chars.append(ch)
    normalized = "".join(chars).replace("\u200b", "").lower()
    return re.sub(r"[ \t]+", " ", normalized)


def load_lexicon(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    terms: set[str] = set()
    if isinstance(payload, list):
        terms.update(str(item) for item in payload)
    elif isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, list):
                terms.update(str(item) for item in value)
            elif isinstance(value, dict):
                terms.update(str(key) for key in value)
                terms.update(str(item) for item in value.keys())
    return {normalize(term) for term in terms if len(normalize(term)) >= 2}


@lru_cache(maxsize=8)
def lexicon_for(path_str: str) -> set[str]:
    return load_lexicon(Path(path_str))


def _max_match(run: str, lexicon: set[str]) -> list[str]:
    """正向最大匹配，词典最长 8 字。"""
    if not lexicon:
        return []
    terms: list[str] = []
    index = 0
    max_len = 8
    while index < len(run):
        matched = False
        for size in range(min(max_len, len(run) - index), 1, -1):
            candidate = run[index:index + size]
            if candidate in lexicon:
                terms.append(candidate)
                index += size
                matched = True
                break
        if not matched:
            index += 1
    return terms


def normalize_for_match(text: str) -> str:
    """检索匹配用的归一化：中文数字转阿拉伯数字，并统一「天/日」等时间单位。"""
    if not text:
        return ""
    normalized = _cn_number_to_arabic(normalize(text))
    return re.sub(r"(\d)\s*天", r"\1日", normalized)


def tokenize(text: str, lexicon: set[str] | None = None, drop_stopwords: bool = True) -> list[str]:
    """返回用于检索的 token 列表（保留重复，供 BM25 统计词频）。"""
    if not text:
        return []
    normalized = normalize_for_match(text)
    tokens: list[str] = []

    for latin in LATIN.findall(normalized):
        token = latin.strip(".-_")
        if token:
            tokens.append(token)

    for run in CJK_RUN.findall(normalized):
        tokens.extend(_max_match(run, lexicon or set()))
        if len(run) == 1:
            tokens.append(run)
        else:
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if bigram[0] in FUNCTION_CHARS and bigram[1] in FUNCTION_CHARS:
                    continue
                tokens.append(bigram)

    if drop_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """按中文标点切句；表格行整体保留，避免行列关系被切断。"""
    sentences: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if TABLE_ROW.match(stripped):
            sentences.append(stripped)
            continue
        if stripped.startswith("#"):
            continue
        for piece in SENT_SPLIT.split(stripped):
            piece = (piece or "").strip()
            if len(piece) >= 4:
                sentences.append(piece)
    return sentences


def is_table_block(block: str) -> bool:
    rows = [line for line in block.splitlines() if line.strip()]
    if len(rows) < 2:
        return False
    return all(TABLE_ROW.match(row) for row in rows)


def table_to_records(block: str) -> tuple[list[str], list[list[str]]]:
    """把 Markdown 表格拆成表头 + 数据行，供「表格结构化」入库使用。"""
    rows = [line.strip().strip("|").split("|") for line in block.splitlines() if line.strip()]
    if not rows:
        return [], []
    header = [cell.strip() for cell in rows[0]]
    records: list[list[str]] = []
    for row in rows[1:]:
        cells = [cell.strip() for cell in row]
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue
        records.append(cells)
    return header, records


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


# 领域同义扩展：只用于「打分覆盖度」，不改变 BM25 的精确匹配语义
SYNONYMS: dict[str, list[str]] = {
    "拆开": ["打开", "拆封"],
    "打开": ["拆开", "拆封"],
    "拆封": ["拆开", "打开"],
    "退款": ["返还", "价款", "退回"],
    "返还": ["退款", "价款"],
    "赔付": ["赔偿", "补偿"],
    "赔偿": ["赔付", "补偿"],
    "发货": ["发出", "揽收"],
    "催单": ["发货", "物流"],
    "运费": ["快递费", "邮费"],
    "发票": ["开票", "票据"],
    "价保": ["价格保护", "差价"],
    "积分": ["成长值"],
    "定金": ["订金", "预付款"],
    "有效期": ["期限", "时效"],
    "多久": ["时效", "期限", "时间"],
    "几天": ["时效", "期限"],
    "激活": ["已激活", "开机"],
    "生鲜": ["鲜活易腐", "水果"],
    "假货": ["假冒", "非正品"],
    "定制": ["定作", "定做"],
    "定作": ["定制", "定做"],
    "举证": ["证据", "凭证", "材料"],
}


def expand_tokens(tokens: list[str]) -> list[str]:
    """在检索打分时补充同义 token，提升「拆开/打开」这类表述差异的召回。"""
    expanded = list(tokens)
    seen = set(tokens)
    for token in tokens:
        for synonym in SYNONYMS.get(token, []):
            if synonym not in seen:
                expanded.append(synonym)
                seen.add(synonym)
    return expanded
