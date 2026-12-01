import re
import unicodedata


_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)
_STOP_WORDS = frozenset(
    "toi minh bot em ban ho chung cua co khong biet nhu the nao lam sao "
    "can muon khi neu thi da bi la va hay voi nay do kia mot nhung tu lai roi ve "
    "anh chi cho o duoc se gi vay nha hien den bao nhiu trong tren app momo".split()
)
_CHAT_REPLACEMENTS = {
    "ko": "khong", "k": "khong", "khum": "khong", "hong": "khong",
    "dc": "duoc", "dk": "duoc", "tk": "tai khoan", "gd": "giao dich",
    "ck": "chuyen khoan", "nh": "ngan hang", "tt": "thanh toan",
    "auto": "tu dong", "cashback": "cashback hoan tien uu dai",
}
_LEXICAL_ALIASES = (
    (" tu tru ", " tu dong tru "),
    (" yeu cau ho tro ", " yeu cau tro giup "),
    (" tra tien ve ", " hoan tien ve "),
)


def folded(text: str) -> str:
    lowered = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    return "".join(char for char in lowered if not unicodedata.combining(char))


def lexemes(text: str) -> list[str]:
    tokens = _WORD.findall(folded(text))
    return [expanded for token in tokens for expanded in _CHAT_REPLACEMENTS.get(token, token).split()]


def keywords(text: str) -> list[str]:
    normalized = " " + " ".join(lexemes(text)) + " "
    for alias, expansion in _LEXICAL_ALIASES:
        normalized = normalized.replace(alias, expansion)
    return [word for word in normalized.split() if len(word) > 1 and word not in _STOP_WORDS]
