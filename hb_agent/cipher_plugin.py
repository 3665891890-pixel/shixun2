"""Deterministic classical-cipher / encoding helper used by `cipher_solve`.

Supports classical ciphers (Caesar, ROT13, Atbash, Affine, Vigenere, Rail Fence,
Bacon, Polybius, Playfair, Columnar Transposition) plus common encoding layers
(Base64 with strict validity check, hex, binary, Morse, URL-encoding, reverse).
This is a generic local computation tool: it never stores benchmark answers.
"""
from __future__ import annotations

import base64
import binascii
import math
import re
import string
import urllib.parse
from pathlib import Path
from typing import Any

ALPHA = string.ascii_uppercase
TOOL_NAME = "cipher_solve"
TOOL_SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "本地古典密码/编码求解器：支持凯撒、ROT13、Atbash、仿射、维吉尼亚、栅栏、培根、"
        "波利比奥斯、普莱费尔、列移位、单表替换（英文词形约束）、Hill（UTF-8 字节 2×2/4×4），以及 Base64/Hex/二进制/摩斯/URL 组合层。"
        "题面已包含密文时不要传 ciphertext（留空即可，工具自动读取当前题面）；密文题优先调用，不要心算。"
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "ciphertext": {
                "type": "string",
                "description": "通常留空；不要重复粘贴题面密文，只有分析题面之外的密文时才传入",
            },
            "hint": {
                "type": "string",
                "description": "可留空；只需简短密码类型说明，不要粘贴整道题",
            },
            "cipher": {"type": "string", "description": "可选：密码类型，如 hill/caesar/vigenere/playfair"},
            "key": {"type": "string", "description": "可选：已知密钥或位移"},
        },
        "required": [],
    },
}

FREQ = {
    "A": 8.17, "B": 1.49, "C": 2.78, "D": 4.25, "E": 12.70, "F": 2.23,
    "G": 2.02, "H": 6.09, "I": 6.97, "J": 0.15, "K": 0.77, "L": 4.03,
    "M": 2.41, "N": 6.75, "O": 7.51, "P": 1.93, "Q": 0.10, "R": 5.99,
    "S": 6.33, "T": 9.06, "U": 2.76, "V": 0.98, "W": 2.36, "X": 0.15,
    "Y": 1.97, "Z": 0.07,
}
LOG_FREQ = {k: math.log(v / 100.0) for k, v in FREQ.items()}
COMMON = [
    "THE", "AND", "ING", "ION", "ENT", "FOR", "THAT", "HER", "ERE", "ATE",
    "THA", "HES", "VER", "ALL", "WIT", "ARE", "EST", "NOT", "IVE", "WAS",
    "OUR", "HID", "SEC", "CRE", "WOR", "GAT", "COD", "KEY", "MEE", "WAT",
    "LAN", "PAR", "RIV", "TOW", "MIL", "HAR", "BOR", "GAR", "DEN", "NIG",
    "CLO", "OCK", "ONE", "TWO", "SIX", "OLD", "NEW", "NORTH", "SOUTH",
    "EAST", "WEST", "SECRET", "PASSWORD", "MEETING", "HARBOR", "FOREST",
    "BRIDGE", "LIGHTHOUSE", "ANSWER", "MESSAGE", "LETTER", "HIDDEN", "GOLD",
    "CODE", "WORD", "TIME", "PLACE", "HOUSE", "WATER", "RIVER", "STONE",
    "GARDEN", "CLOCK", "TOWER", "MIDNIGHT", "SUNRISE", "SUNSET", "VILLAGE",
]
COMMON_SET = set(COMMON)

WORDS = set("""
A AN AND ARE AS AT BE BEFORE BEHIND BENEATH BETWEEN BOOKS BRIDGE BRINGS CALLED CAPTAIN
CARRY CENTRAL CLOCK CLOSE CODE CODENAME COMBINATION COMPASS COURIER COURTYARD CROSSING
DAWN DELIVERED DESCRIBED DUSTY EACH EAST EVERY EXPLORER FALCON FINAL FOUND FOUR FRIEND
FROM FROZEN GARDEN GATE GOLD GOLDEN GREENHARBOR GUARDIANS HAPPENS HARBOR HAS HIDDEN
HOLDS IN IRON IS IT JOURNAL KEEPER KEY LANTERN LEATHER LETTER LIBRARIAN LIBRARY LIES
LIGHTHOUSE LOCK LOOK MASTER MEETING MENTIONED MESSAGE MIDNIGHT MILL MORNING MUST
NORTH NORTHERN NIGHTHAWK OAK OF OLD ON ONCE ONE ONLY OPEN PACKAGE PASSAGE PASSWORD
PLAYFAIR POINT RAVEN REACH RED REVEALED RING RINGS RIVER ROUTE SAFELY SEARCHED
SECRET SEND SEVEN SHE SHELF SILENT SILVER SMALL SPEAK STANDS STATION STATUE STONE
SUNRISE SUNSET THAT THE THEIR THERE THOUSANDS THREE THROUGH TIME TIMES TO TOWER
TRAVELER TREASURE TREE TURN TWO UNDER UNTIL USED VALLEY VILLAGE WAITED WALKED
WARNED WATCHWORD WATERFALL WHERE WILL WITH WOODEN WORD WOULD
ORBIT SIGNAL BEACON EAGLE SHADOW FROST CRYSTAL PHOENIX HARBOR BEYOND INSIDE
""".split())

MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
}


def letters(text: str) -> str:
    return "".join(ch for ch in (text or "").upper() if ch in ALPHA)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", (text or "").upper())


def score_text(text: str) -> float:
    raw = letters(text)
    if not raw:
        return -1e9
    avg = sum(LOG_FREQ[c] for c in raw) / len(raw)
    # Penalize candidates dominated by digits/punctuation (e.g. treating a hex
    # string as letters): readable English should be mostly letters and spaces.
    alpha_ratio = sum(1 for c in text if c.isalpha() or c.isspace()) / max(1, len(text))
    if alpha_ratio < 0.85:
        avg -= (0.85 - alpha_ratio) * 4.0
    hits = 0
    for word in _tokens(text):
        if word in COMMON_SET:
            hits += 2
    hits += sum(raw.count(g) for g in COMMON if len(g) >= 4)
    hits += 0.3 * sum(raw.count(g) for g in COMMON if len(g) == 3)
    return avg + min(1.5, hits / max(20.0, len(raw))) * 1.8


def decrypt_caesar(text: str, shift: int) -> str:
    return "".join(ALPHA[(ALPHA.index(c) - shift) % 26] if c in ALPHA else c for c in text.upper())


def decrypt_affine(text: str, a: int, b: int) -> str | None:
    a %= 26
    if math.gcd(a, 26) != 1:
        return None
    inv = pow(a, -1, 26)
    return "".join(ALPHA[(inv * (ALPHA.index(c) - b)) % 26] if c in ALPHA else c for c in text.upper())


def decrypt_atbash(text: str) -> str:
    return "".join(ALPHA[25 - ALPHA.index(c)] if c in ALPHA else c for c in text.upper())


def decrypt_vigenere(text: str, key: str) -> str:
    key = letters(key)
    if not key:
        return text
    out = []
    ki = 0
    for c in text.upper():
        if c in ALPHA:
            out.append(ALPHA[(ALPHA.index(c) - ALPHA.index(key[ki % len(key)])) % 26])
            ki += 1
        else:
            out.append(c)
    return "".join(out)


def _vigenere_best_shifts(raw: str, key_len: int) -> str:
    cols = [raw[i::key_len] for i in range(key_len)]
    key_chars = []
    for col in cols:
        best_shift, best_score = 0, -1e18
        for shift in range(26):
            dec = "".join(ALPHA[(ALPHA.index(c) - shift) % 26] for c in col)
            sc = sum(LOG_FREQ[c] for c in dec) / max(1, len(dec))
            if sc > best_score:
                best_score, best_shift = sc, shift
        key_chars.append(ALPHA[best_shift])
    return "".join(key_chars)


def decrypt_rail_fence(ciphertext: str, rails: int) -> str:
    raw = letters(ciphertext)
    if rails <= 1 or not raw:
        return raw
    n = len(raw)
    pattern = []
    r, step = 0, 1
    for _ in range(n):
        pattern.append(r)
        if r == 0:
            step = 1
        elif r == rails - 1:
            step = -1
        r += step
    counts = [pattern.count(row) for row in range(rails)]
    rows = []
    idx = 0
    for cnt in counts:
        rows.append(list(raw[idx:idx + cnt]))
        idx += cnt
    out = []
    pointers = [0] * rails
    for row in pattern:
        out.append(rows[row][pointers[row]])
        pointers[row] += 1
    return "".join(out)


BACON_ALPHA_24 = "ABCDEFGHIKLMNOPQRSTUWXYZ"
BACON_ALPHA_26 = ALPHA


def decrypt_bacon(text: str, alphabet_size: int = 24) -> str:
    groups = re.findall(r"[ABab]{5}", text)
    if not groups:
        return ""
    alpha = BACON_ALPHA_24 if alphabet_size == 24 else BACON_ALPHA_26
    out = []
    for g in groups:
        bits = "".join("1" if ch.upper() == "B" else "0" for ch in g)
        idx = int(bits, 2)
        if idx < len(alpha):
            out.append(alpha[idx])
    return "".join(out)


def polybius_square(keyword: str | None) -> list[list[str]]:
    seen: list[str] = []
    for ch in letters(keyword or ""):
        if ch == "J":
            ch = "I"
        if ch not in seen:
            seen.append(ch)
    for ch in "ABCDEFGHIKLMNOPQRSTUVWXYZ":
        if ch not in seen:
            seen.append(ch)
    return [seen[i * 5:(i + 1) * 5] for i in range(5)]


def decrypt_polybius(text: str, keyword: str | None = None) -> str:
    nums = re.findall(r"[1-5]", text)
    if len(nums) < 2:
        return ""
    if len(nums) % 2:
        nums = nums[:-1]
    square = polybius_square(keyword)
    out = []
    for i in range(0, len(nums), 2):
        r = int(nums[i]) - 1
        c = int(nums[i + 1]) - 1
        out.append(square[r][c])
    return "".join(out)


def playfair_square(keyword: str) -> list[list[str]]:
    seen: list[str] = []
    for ch in letters(keyword):
        if ch == "J":
            ch = "I"
        if ch not in seen:
            seen.append(ch)
    for ch in "ABCDEFGHIKLMNOPQRSTUVWXYZ":
        if ch not in seen:
            seen.append(ch)
    return [seen[i * 5:(i + 1) * 5] for i in range(5)]


def decrypt_playfair(text: str, keyword: str) -> str:
    square = playfair_square(keyword)
    pos = {ch: (r, c) for r, row in enumerate(square) for c, ch in enumerate(row)}
    raw = [c for c in letters(text).replace("J", "I")]
    if len(raw) % 2:
        raw = raw[:-1]
    out = []
    for i in range(0, len(raw), 2):
        a, b = raw[i], raw[i + 1]
        if a not in pos or b not in pos:
            continue
        ra, ca = pos[a]
        rb, cb = pos[b]
        if ra == rb:
            out.append(square[ra][(ca - 1) % 5])
            out.append(square[rb][(cb - 1) % 5])
        elif ca == cb:
            out.append(square[(ra - 1) % 5][ca])
            out.append(square[(rb - 1) % 5][cb])
        else:
            out.append(square[ra][cb])
            out.append(square[rb][ca])
    return "".join(out)


def decrypt_columnar(text: str, keyword: str) -> str:
    key = letters(keyword)
    raw = "".join(ch for ch in text.upper() if ch in ALPHA)
    if not key or not raw:
        return ""
    ncols = len(key)
    nrows = (len(raw) + ncols - 1) // ncols
    order = sorted(range(ncols), key=lambda i: (key[i], i))
    cols: dict[int, str] = {}
    idx = 0
    for c in order:
        cols[c] = raw[idx:idx + nrows]
        idx += nrows
    out = []
    for r in range(nrows):
        for c in range(ncols):
            if r < len(cols[c]):
                out.append(cols[c][r])
    return "".join(out)


def _printable_ratio(s: str) -> float:
    if not s:
        return 0.0
    good = sum(1 for ch in s if ch.isprintable() or ch in "\n\r\t")
    return good / len(s)


def _looks_text(s: str) -> bool:
    if not s:
        return False
    letters_spaces = sum(1 for ch in s if ch.isalpha() or ch.isspace())
    return _printable_ratio(s) >= 0.9 and letters_spaces / len(s) >= 0.55


def base64_check(text: str) -> tuple[bool, str, str | None]:
    """Strict Base64 check: length multiple of 4, alphabet, padding, printable text."""
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 8:
        return False, "长度不足 8", None
    if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", s):
        return False, "含非 Base64 字符", None
    if len(s) % 4 != 0:
        return False, "长度不是 4 的倍数", None
    try:
        raw = base64.b64decode(s, validate=True)
        dec = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        return False, f"解码失败（{type(exc).__name__}）", None
    if not _looks_text(dec):
        return False, "解码后是不可打印字节/不是可读文本", None
    return True, "通过", dec


def decode_hex(text: str) -> str | None:
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 8 or len(s) % 2 or not re.fullmatch(r"[0-9a-fA-F]+", s):
        return None
    try:
        dec = bytes.fromhex(s).decode("utf-8")
    except Exception:
        return None
    return dec if _looks_text(dec) else None


def decode_binary(text: str) -> str | None:
    toks = re.findall(r"[01]{8}", text or "")
    if len(toks) < 2 or len(toks) * 8 < len(re.sub(r"\s+", "", text)):
        return None
    try:
        dec = bytes(int(t, 2) for t in toks).decode("utf-8")
    except Exception:
        return None
    return dec if _looks_text(dec) else None


def decode_morse(text: str) -> str | None:
    s = (text or "").strip()
    if not s or not re.fullmatch(r"[.\-/\s|]+", s) or s.count(".") + s.count("-") < 3:
        return None
    out = []
    for tok in s.replace("|", "/").split():
        if tok == "/":
            out.append(" ")
            continue
        ch = MORSE.get(tok)
        if not ch:
            return None
        out.append(ch)
    res = "".join(out).strip()
    return res if res else None


def decode_url(text: str) -> str | None:
    if not re.search(r"%[0-9A-Fa-f]{2}", text or ""):
        return None
    try:
        dec = urllib.parse.unquote(text)
    except Exception:
        return None
    return dec if dec != text and _looks_text(dec) else None


def _hill_raw_bytes(ct: str) -> bytes | None:
    """Detect a Base64-wrapped binary Hill ciphertext (outer encoding only)."""
    s = re.sub(r"\s+", "", ct or "")
    if len(s) < 16 or len(s) % 4 != 0 or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", s):
        return None
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        return None
    # Short ciphertexts (e.g. 36-byte 2x2 or 60-byte 4x4) are valid Hill outputs;
    # do not require 64+ bytes or a multiple of 4 here.
    if len(raw) < 12 or len(raw) % 2 != 0:
        return None
    try:
        raw.decode("utf-8")
        return None  # plain Base64 of text, not arbitrary Hill output bytes
    except UnicodeDecodeError:
        return raw


def _binary_base64_bytes(ct: str) -> bytes | None:
    """Decode a Base64-wrapped binary ciphertext of ANY byte length.

    Hill needs even/aligned blocks, but Affine/Rail/Columnar/Vigenere over UTF-8
    bytes can legitimately produce odd-length ciphertexts (e.g. 195 bytes).
    Do not gate the generic byte solvers on Hill's block-size requirement.
    """
    s = re.sub(r"\s+", "", ct or "")
    if (len(s) < 16 or len(s) % 4 != 0
            or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", s)):
        return None
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(raw) < 12:
        return None
    try:
        raw.decode("utf-8")
        return None  # plain Base64 text, not a binary cipher output
    except UnicodeDecodeError:
        return raw


def _hill_block_size(raw: bytes) -> int:
    """Infer block size from repeated aligned ciphertext blocks (strongest evidence wins).

    Do NOT accept the largest n with >=2 collisions: 4-byte ciphertext with repeated
    plaintext chunks also creates a couple of accidental 6-byte aligned collisions when
    len(raw) is divisible by 6 (seen on a 1740-byte ciphertext: n=6 had 2 collisions,
    n=4 had 20). Pick the candidate with the most excess collisions instead.
    """
    from collections import Counter
    best_n, best_extra = 4, -1
    for n in (8, 6, 5, 4):
        if len(raw) % n:
            continue
        blocks = [raw[i:i + n] for i in range(0, len(raw), n)]
        extra = sum(v - 1 for v in Counter(blocks).values() if v > 1)
        if extra > best_extra:
            best_n, best_extra = n, extra
    return best_n if best_extra >= 2 else 4


def _hill_explicit_block_size(hint: str) -> int | None:
    text = hint or ""
    m = re.search(r"每\s*(\d+)\s*个?\s*字节", text)
    if m:
        n = int(m.group(1))
        return n if n in (2, 4) else None
    m = re.search(r"(\d+)\s*[×xX*]\s*(\d+)\s*(?:方阵|矩阵)", text)
    if m and m.group(1) == m.group(2):
        n = int(m.group(1))
        return n if n in (2, 4) else None
    return None


def _invertible_mod2(mat: list[list[int]]) -> bool:
    n = len(mat)
    rows = [[v & 1 for v in row] for row in mat]
    rank = 0
    for col in range(n):
        pivot = next((r for r in range(rank, n) if rows[r][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(n):
            if r != rank and rows[r][col]:
                rows[r] = [a ^ b for a, b in zip(rows[r], rows[rank])]
        rank += 1
    return rank == n


def _hill_common_score(text: str) -> tuple[int, int, float]:
    """Rank valid UTF-8 Hill candidates by common Chinese characters.

    Pure byte-range constraints can admit a few valid-looking but rare-CJK
    candidates. Characters in GB2312 level 1 (the 3755 most common hanzi) give a
    generic language-plausibility tie-breaker without any task-specific answers.
    """
    cjk = 0
    common = 0
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            cjk += 1
            try:
                b = ch.encode("gb2312")
                if len(b) == 2 and 0xB0 <= b[0] <= 0xD7:
                    common += 1
            except UnicodeEncodeError:
                pass
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return common, cjk, printable / max(1, len(text))


def _hill_decode_bytes(raw: bytes, mat: list[list[int]], n: int) -> str | None:
    blocks = [raw[i:i + n] for i in range(0, len(raw), n)]
    if not blocks or any(len(b) != n for b in blocks):
        return None
    out = bytearray()
    for b in blocks:
        for row in range(n):
            out.append(sum(mat[row][c] * b[c] for c in range(n)) % 256)
    try:
        text = bytes(out).decode("utf-8")
    except UnicodeDecodeError:
        return None
    clean = text.rstrip("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f")
    if len(clean) < 4 or _printable_ratio(clean) < 0.95:
        return None
    cjk = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
    if cjk / len(clean) < 0.20:
        return None
    return clean


def _hill_solve_2x2(raw: bytes) -> tuple[str, list[list[int]]] | None:
    """Brute-force two unknown inverse rows for a 2x2 Hill ciphertext.

    For Chinese UTF-8, bytes are mostly 3-byte sequences (lead 0xE0-0xEF,
    continuation 0x80-0xBF). With two unknown rows there are only 65536
    candidates per row, so this is fast and needs no key.
    """
    if len(raw) % 2 or len(raw) < 8:
        return None
    blocks = [raw[i:i + 2] for i in range(0, len(raw), 2)]
    rows: list[list[tuple[int, int]]] = []
    for row in range(2):
        allowed: list[tuple[int, int]] = []
        for a in range(256):
            for b in range(256):
                ok = True
                for j, (x, y) in enumerate(blocks):
                    v = (a * x + b * y) & 255
                    if (2 * j + row) % 3 == 0:
                        if not 0xE0 <= v <= 0xEF:
                            ok = False
                            break
                    elif not 0x80 <= v <= 0xBF:
                        ok = False
                        break
                if ok:
                    allowed.append((a, b))
                    if len(allowed) > 256:
                        break
            if len(allowed) > 256:
                break
        if not allowed:
            return None
        rows.append(allowed)

    best: tuple[tuple[int, int, float], str, list[list[int]]] | None = None
    for r0 in rows[0]:
        for r1 in rows[1]:
            mat = [list(r0), list(r1)]
            if not _invertible_mod2(mat):
                continue
            text = _hill_decode_bytes(raw, mat, 2)
            if text is None:
                continue
            score = _hill_common_score(text)
            if best is None or score > best[0]:
                best = (score, text, mat)
    return (best[1], best[2]) if best else None


def _mat_inv_mod256(mat: list[list[int]]) -> list[list[int]] | None:
    """Invert a square matrix modulo 256 (requires an odd pivot per column)."""
    n = len(mat)
    aug = [[x % 256 for x in row] + [1 if i == j else 0 for j in range(n)]
           for i, row in enumerate(mat)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] % 2 == 1), None)
        if pivot is None:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv = pow(aug[col][col], -1, 256)
        aug[col] = [(v * inv) % 256 for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col]:
                factor = aug[r][col]
                aug[r] = [(aug[r][c] - factor * aug[col][c]) % 256 for c in range(2 * n)]
    return [row[n:] for row in aug]


def _hill_row_candidates(blocks: list[bytes], row: int, phase: int) -> list[list[int]]:
    """Enumerate all coefficient rows satisfying UTF-8 byte-range constraints.

    Instead of an SMT solver, pick four blocks whose 4x4 matrix is invertible
    modulo 256; then the plaintext bytes of those blocks uniquely determine the
    coefficient row via ``m = X^-1 y (mod 256)``. Prefer lead-byte blocks
    (domain 16) over continuation-byte blocks (domain 64), so only ~65k small
    vectors are scanned, and verify every remaining block exactly.
    """
    import itertools

    # Constrain on a prefix only: later ASCII digits or punctuation can break
    # the 3-byte UTF-8 phase pattern, while the first blocks are usually pure
    # Chinese and already determine the 4x4 matrix uniquely.
    blocks = blocks[:30]
    n_blocks = len(blocks)
    ranges: list[tuple[int, int]] = []
    leads: list[int] = []
    conts: list[int] = []
    for j in range(n_blocks):
        if (4 * j + row - phase) % 3 == 0:
            ranges.append((0xE0, 0xEF))
            leads.append(j)
        else:
            ranges.append((0x80, 0xBF))
            conts.append(j)

    # Sample a small pool: an invertible basis is all we need, and checking all
    # blocks afterwards still gives the complete solution set.
    lead_pool = leads[:10]
    cont_pool = conts[:6]
    bases = []
    if len(lead_pool) >= 4:
        bases.extend(itertools.combinations(lead_pool, 4))
    if len(lead_pool) >= 3 and cont_pool:
        bases.extend(tuple(ls) + (c,) for ls in itertools.combinations(lead_pool, 3) for c in cont_pool)
    if len(lead_pool) >= 2 and len(cont_pool) >= 2:
        bases.extend(tuple(ls) + tuple(cs) for ls in itertools.combinations(lead_pool, 2)
                     for cs in itertools.combinations(cont_pool, 2))

    for chosen in bases:
        inv = _mat_inv_mod256([list(blocks[j]) for j in chosen])
        if inv is None:
            continue
        # Any invertible basis gives the complete solution set: skip the rest.
        chosen_set = set(chosen)
        others = [j for j in range(n_blocks) if j not in chosen_set]
        solutions: list[list[int]] = []
        ranges_for_chosen = [range(ranges[j][0], ranges[j][1] + 1) for j in chosen]
        for y in itertools.product(*ranges_for_chosen):
            m = [sum(inv[r][c] * y[c] for c in range(4)) % 256 for r in range(4)]
            ok = True
            for j in others:
                v = sum(m[t] * blocks[j][t] for t in range(4)) % 256
                lo, hi = ranges[j]
                if v < lo or v > hi:
                    ok = False
                    break
            if ok:
                solutions.append(m)
        return solutions
    return []


def _hill_solve_4x4(raw: bytes) -> tuple[str, list[list[int]]] | None:
    """Recover a 4x4 Hill inverse matrix from UTF-8 3-byte phase constraints.

    Chinese text is predominantly 3-byte UTF-8 characters. For 4-byte blocks, each
    output byte position cycles lead/continuation by (block*4 + row) mod 3.
    Solving the byte-range constraints over Z/256 recovers each inverse matrix
    row deterministically; rows are combined and the combination that yields
    valid UTF-8 plaintext is returned. No key or answer is hard-coded.
    """
    if len(raw) % 4:
        return None
    import itertools

    blocks = [raw[i:i + 4] for i in range(0, len(raw), 4)]
    n_blocks = len(blocks)
    if n_blocks < 8:
        return None

    best: tuple[tuple[int, int, float], str, list[list[int]]] | None = None
    for phase in (0, 1, 2):
        # Row 0 and row 3 share the same lead/continuation pattern per block.
        c0 = _hill_row_candidates(blocks, 0, phase)
        c1 = _hill_row_candidates(blocks, 1, phase)
        c2 = _hill_row_candidates(blocks, 2, phase)
        candidates = [c0, c1, c2, c0]
        if any(not c for c in candidates):
            continue
        row_streams = [
            [bytes(sum(coef[c] * blocks[jb][c] for c in range(4)) % 256
                   for jb in range(n_blocks)) for coef in candidates[r]]
            for r in range(4)
        ]
        for combo in itertools.product(*(range(len(candidates[r])) for r in range(4))):
            mat = [candidates[r][combo[r]] for r in range(4)]
            # A real Hill inverse matrix is invertible modulo 2. This rejects
            # accidental byte-range solutions with duplicate/linearly dependent rows.
            if not _invertible_mod2(mat):
                continue
            out = bytearray(n_blocks * 4)
            out[0::4] = row_streams[0][combo[0]]
            out[1::4] = row_streams[1][combo[1]]
            out[2::4] = row_streams[2][combo[2]]
            out[3::4] = row_streams[3][combo[3]]
            try:
                text = bytes(out).decode("utf-8")
            except UnicodeDecodeError:
                continue
            # Hill padding may leave a trailing control byte; allow it while scoring.
            clean = text.rstrip("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f")
            if len(clean) < 4:
                continue
            printable = sum(1 for ch in clean if ch.isprintable() or ch in "\n\r\t")
            cjk = sum(1 for ch in clean if "\u4e00" <= ch <= "\u9fff")
            if printable / len(clean) < 0.95 or cjk / len(clean) < 0.20:
                continue
            score = _hill_common_score(clean)
            if best is None or score > best[0]:
                best = (score, clean, mat)
        if best is not None:
            common, cjk, _ = best[0]
            # A clearly readable common-hanzi plaintext in the first viable
            # phase is enough; further phases only add runtime.
            if cjk >= 4 and common >= max(4, int(cjk * 0.6)):
                break
    return (best[1], best[2]) if best else None


def _solve_hill(ct: str, hint: str = "") -> str | None:
    raw = _hill_raw_bytes(ct)
    if raw is None:
        # Fallback: extract a long Base64 token from a surrounding prompt.
        m = re.search(r"[A-Za-z0-9+/]{16,}={0,2}", ct or "")
        if m:
            raw = _hill_raw_bytes(m.group(0))
    if raw is None:
        return "[cipher_solve] Hill 密码：未找到可解码的 Base64 二进制密文；请检查密文是否完整。"

    hint_n = _hill_explicit_block_size(hint)
    sizes: list[int] = []
    if hint_n:
        sizes = [hint_n]
    else:
        detected = _hill_block_size(raw)
        for n in (detected, 4, 2):
            if n in (2, 4) and n not in sizes and len(raw) % n == 0:
                sizes.append(n)

    results: list[tuple[int, tuple[str, list[list[int]]]]] = []
    for n in sizes:
        if n == 2 and len(raw) % 2 == 0:
            result = _hill_solve_2x2(raw)
        elif n == 4 and len(raw) % 4 == 0:
            result = _hill_solve_4x4(raw)
        else:
            result = None
        if result is not None:
            results.append((n, result))
    if results:
        n, (plain, _mat) = max(results, key=lambda item: _hill_common_score(item[1][0]))
        return "\n".join([
            f"[cipher_solve] Hill 密码已破解（UTF-8 字节、{n}×{n} 矩阵、模 256）",
            f"[明文] {plain}",
        ])
    tried = "、".join(f"{n}×{n}" for n in sizes) or "2×2/4×4"
    return (f"[cipher_solve] Hill 密码：外层 Base64 已解码为 {len(raw)} 字节二进制，"
            f"但未能按 {tried} 恢复矩阵；请确认明文是否为简体中文正文，"
            "或用 python_exec 扩大约束块数重试，不要凭猜测给明文。")


def _byte_plaintext_text(raw: bytes) -> str | None:
    """Decode raw bytes as strict readable UTF-8 text (Chinese or ASCII)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(text.strip()) < 4:
        return None
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if printable / max(1, len(text)) < 0.95:
        return None
    if cjk < 2 and len(text) < 12:
        return None
    return text


def _byte_text_score(text: str) -> tuple[int, int, float]:
    return _hill_common_score(text)


def _solve_byte_affine(raw: bytes, hint: str = "") -> tuple[str, str] | None:
    """Recover an Affine cipher over UTF-8 bytes (mod 256, odd a).

    Fast generic search: 128 possible odd a * 256 b, with a cheap first-byte
    UTF-8 filter before decoding the whole candidate. No task-specific key.
    """
    explicit: list[tuple[int, int]] = []
    for m in re.finditer(r"\ba\s*=\s*(\d+)\s*[,，;；\s]+\s*b\s*=\s*(\d+)", hint or "", re.I):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 255 and a % 2 == 1 and 0 <= b <= 255:
            explicit.append((a, b))
    pairs = explicit if explicit else [
        (a, b) for a in range(1, 256, 2) for b in range(256)
    ]
    if not raw:
        return None
    best: tuple[tuple[int, int, float], str, str] | None = None
    seen: set[tuple[int, int, str]] = set()
    for a, b in pairs:
        try:
            inv = pow(a, -1, 256)
        except ValueError:
            continue
        p0 = (inv * (raw[0] - b)) & 255
        if not (0x20 <= p0 < 0x7F or 0xE0 <= p0 <= 0xEF):
            continue
        if len(raw) > 1:
            p1 = (inv * (raw[1] - b)) & 255
            if not (0x20 <= p1 < 0x7F or 0x80 <= p1 <= 0xBF or 0xE0 <= p1 <= 0xEF):
                continue
        if len(raw) > 2:
            p2 = (inv * (raw[2] - b)) & 255
            if not (0x20 <= p2 < 0x7F or 0x80 <= p2 <= 0xBF):
                continue
        plain_bytes = bytes((inv * (x - b)) & 255 for x in raw)
        text = _byte_plaintext_text(plain_bytes)
        if text is None:
            continue
        key = (a, b, text)
        if key in seen:
            continue
        seen.add(key)
        sc = _byte_text_score(text)
        if best is None or sc > best[0]:
            best = (sc, f"Affine a={a} b={b}（UTF-8 字节，模 256）", text)
    if best is None:
        return None
    return best[1], best[2]


def _rail_decode_bytes(raw: bytes, rails: int) -> bytes:
    n = len(raw)
    if rails <= 1 or n == 0:
        return raw
    pattern: list[int] = []
    row, step = 0, 1
    for _ in range(n):
        pattern.append(row)
        if row == 0:
            step = 1
        elif row == rails - 1:
            step = -1
        row += step
    counts = [pattern.count(r) for r in range(rails)]
    starts = []
    pos = 0
    for c in counts:
        starts.append(pos)
        pos += c
    out = bytearray(n)
    for i, r in enumerate(pattern):
        out[i] = raw[starts[r]]
        starts[r] += 1
    return bytes(out)


def _solve_byte_rail(raw: bytes) -> tuple[str, str] | None:
    if len(raw) < 12:
        return None
    best: tuple[tuple[int, int, float], str, str] | None = None
    for rails in range(2, min(17, len(raw))):
        plain_bytes = _rail_decode_bytes(raw, rails)
        text = _byte_plaintext_text(plain_bytes)
        if text is None:
            continue
        sc = _byte_text_score(text)
        if best is None or sc > best[0]:
            best = (sc, f"Rail Fence {rails} 栏（UTF-8 字节）", text)
    if best is None:
        return None
    return best[1], best[2]


def _solve_byte_columnar(raw: bytes) -> tuple[str, str] | None:
    """Recover an unknown-key Columnar transposition over UTF-8 bytes.

    Generic (no key/answer hard-coding): for each small column count L, enumerate
    reading-order permutations, reject quickly via the first 3 UTF-8 rows
    (lead/continuation phase), then decode and rank valid Chinese/ASCII text.
    """
    import itertools

    n = len(raw)
    if n < 16 or n > 20000:
        return None
    high_ratio = sum(1 for b in raw if b >= 0x80) / n
    if high_ratio < 0.5:
        # Mostly ASCII text: skip exhaustive column permutations (too many
        # valid-looking candidates) and let targeted solvers handle it.
        return None

    def phase_ok(b: int, idx: int) -> bool:
        if 0x20 <= b < 0x7F:
            return True
        return 0xE0 <= b <= 0xEF if idx % 3 == 0 else 0x80 <= b <= 0xBF

    best: tuple[tuple[int, int, float], str, str] | None = None
    for cols_n in range(2, min(8, n - 1) + 1):
        q, r = divmod(n, cols_n)
        lens = [q + 1 if i < r else q for i in range(cols_n)]
        rows = q + (1 if r else 0)
        for perm in itertools.permutations(range(cols_n)):
            pos = 0
            chunks: list[bytes] = []
            for j in range(cols_n):
                ln = lens[perm[j]]
                chunks.append(raw[pos:pos + ln])
                pos += ln
            cols: list[bytes | None] = [None] * cols_n
            for j in range(cols_n):
                cols[perm[j]] = chunks[j]
            check_len = min(n, 3 * cols_n)
            ok = True
            for idx in range(check_len):
                row, col = divmod(idx, cols_n)
                cdata = cols[col]
                if cdata is None or row >= len(cdata) or not phase_ok(cdata[row], idx):
                    ok = False
                    break
            if not ok:
                continue
            out = bytearray(n)
            k = 0
            for i in range(rows):
                for c in range(cols_n):
                    cdata = cols[c]
                    if cdata is not None and i < len(cdata):
                        out[k] = cdata[i]
                        k += 1
            text = _byte_plaintext_text(bytes(out))
            if text is None:
                continue
            sc = _byte_text_score(text)
            if best is None or sc > best[0]:
                best = (sc, f"Columnar 列数={cols_n} 读取顺序={perm}（UTF-8 字节）", text)
    if best is None:
        return None
    return best[1], best[2]


def _solve_byte_vigenere_phase(raw: bytes) -> tuple[str, str] | None:
    """Recover a byte-wise Vigenere cipher with a short period L (multiple of 3).

    Chinese UTF-8 plaintext is mostly 3-byte characters.  When the repeating key
    period L is a multiple of 3, every key lane j only touches one UTF-8 byte
    phase (lead byte E0-EF vs continuation byte 80-BF).  That gives at most a few
    candidate key bytes per lane; each aligned triple of lanes can then be
    scored independently with the generic common-hanzi ranker, with no key or
    task-specific answer hard-coded.
    """
    n = len(raw)
    if n < 24 or n > 5000 or n % 3:
        return None
    # Do NOT filter by ciphertext high-byte ratio here: byte-wise Vigenère with
    # arbitrary key bytes produces a near-uniform byte stream (~50% >= 0x80)
    # regardless of the plaintext, so a 0.5 threshold drops valid candidates
    # whose ratio happens to land just below half (seen on a 180-byte task).

    best: tuple[tuple[int, int, float], int, str, str] | None = None
    max_period = min(24, n // 8)
    for L in range(3, max_period + 1, 3):
        lane_opts: list[list[int]] = []
        viable = True
        for j in range(L):
            ph = j % 3
            opts: list[int] = []
            for k in range(256):
                ok = True
                for i in range(j, n, L):
                    x = (raw[i] - k) & 255
                    if ph == 0:
                        if not (0xE0 <= x <= 0xEF):
                            ok = False
                            break
                    elif not (0x80 <= x <= 0xBF):
                        ok = False
                        break
                if ok:
                    opts.append(k)
            if not opts:
                viable = False
                break
            lane_opts.append(opts)
        if not viable:
            continue

        key = [0] * L
        group_failed = False
        for g in range(L // 3):
            o0, o1, o2 = lane_opts[3 * g: 3 * g + 3]
            if len(o0) * len(o1) * len(o2) > 200_000:
                group_failed = True
                break
            best_group: tuple[tuple[int, int, float], int, int, int] | None = None
            for k0 in o0:
                for k1 in o1:
                    for k2 in o2:
                        chars: list[str] = []
                        for pos in range(3 * g, n, L):
                            if pos + 2 >= n:
                                break
                            b0 = (raw[pos] - k0) & 255
                            b1 = (raw[pos + 1] - k1) & 255
                            b2 = (raw[pos + 2] - k2) & 255
                            try:
                                ch = bytes((b0, b1, b2)).decode("utf-8")
                            except UnicodeDecodeError:
                                chars = []
                                break
                            if len(ch) != 1:
                                chars = []
                                break
                            chars.append(ch)
                        if not chars:
                            continue
                        sc = _hill_common_score("".join(chars))
                        if best_group is None or sc > best_group[0]:
                            best_group = (sc, k0, k1, k2)
            if best_group is None:
                group_failed = True
                break
            key[3 * g], key[3 * g + 1], key[3 * g + 2] = (
                best_group[1], best_group[2], best_group[3],
            )
        if group_failed:
            continue
        plain_bytes = bytes((raw[i] - key[i % L]) & 255 for i in range(n))
        text = _byte_plaintext_text(plain_bytes)
        if text is None:
            continue
        sc = _byte_text_score(text)
        if best is None or sc > best[0]:
            best = (sc, L, f"Vigenère（UTF-8 字节，周期={L}）", text)
    if best is None:
        return None
    return best[2], best[3]


def _solve_byte_ciphers(ct: str, hint_all: str, cipher_hint: str = "") -> str | None:
    """Try family-agnostic byte ciphers when the ciphertext is Base64 binary.

    The shared prompt lists all candidate families (Hill/Vigenere/Affine/...), so
    merely seeing the word "Hill" in the prompt must NOT short-circuit to Hill
    only. Try cheap generic byte solvers and return the best UTF-8 plaintext.
    """
    compact_ct = re.sub(r"\s+", "", ct or "")
    looks_hex = bool(compact_ct and len(compact_ct) % 2 == 0
                     and re.fullmatch(r"[0-9A-Fa-f]+", compact_ct))
    if "base64" not in (hint_all or "").lower() or looks_hex:
        return None  # plain classical text / hex is not raw Base64 binary
    raw = _binary_base64_bytes(ct)
    if raw is None:
        m = re.search(r"[A-Za-z0-9+/]{16,}={0,2}", ct or "")
        if m:
            raw = _binary_base64_bytes(m.group(0))
    if raw is None:
        return None

    cipher_low = (cipher_hint or "").lower()
    explicit_hill = (
        "hill" in cipher_low
        or "希尔" in cipher_low
        or bool(re.search(r"(?:使用|采用|按|用)\s*Hill|Hill\s*(?:加密|密码)", hint_all, re.I))
        or bool(_hill_explicit_block_size(hint_all))
    )
    if explicit_hill:
        hill_result = _solve_hill(ct, hint_all)
        if hill_result and "已破解" in hill_result:
            return hill_result

    affine = _solve_byte_affine(raw, hint_all)
    if affine:
        label, plain = affine
        return "\n".join([f"[cipher_solve] {label}已破解", f"[明文] {plain}"])

    rail = _solve_byte_rail(raw)
    if rail:
        label, plain = rail
        return "\n".join([f"[cipher_solve] {label}已破解", f"[明文] {plain}"])

    # Auto Hill is useful for typical <= ~500-byte questions; for very long raw
    # binary blobs, skip unless explicitly requested to keep cipher_solve fast.
    if explicit_hill or len(raw) <= 800:
        hill_result = _solve_hill(ct, hint_all)
        if hill_result and "已破解" in hill_result:
            return hill_result

    columnar = _solve_byte_columnar(raw)
    if columnar:
        label, plain = columnar
        return "\n".join([f"[cipher_solve] {label}已破解", f"[明文] {plain}"])

    vigenere = _solve_byte_vigenere_phase(raw)
    if vigenere:
        label, plain = vigenere
        return "\n".join([f"[cipher_solve] {label}已破解", f"[明文] {plain}"])
    return None


def decode_layers(text: str, hint_low: str) -> tuple[list[tuple[str, str]], bool, str]:
    """Return ([(prefix, decoded_text)...], base64_ok, base64_reason)."""
    layers: list[tuple[str, str]] = [("", text)]
    cur = text.strip()
    prefix = ""
    base64_ok, base64_reason, _ = base64_check(cur)
    for _ in range(2):
        decoded: str | None = None
        label = ""
        ok, _, b64dec = base64_check(cur)
        if ok and len(re.sub(r"\s+", "", cur)) >= 8:
            decoded, label = b64dec, "Base64+"
        elif (h := decode_hex(cur)) is not None:
            decoded, label = h, "Hex+"
        elif (b := decode_binary(cur)) is not None:
            decoded, label = b, "Binary+"
        elif (m := decode_morse(cur)) is not None:
            decoded, label = m, "Morse+"
        elif (u := decode_url(cur)) is not None:
            decoded, label = u, "URL+"
        if decoded is None:
            break
        prefix += label
        layers.append((prefix, decoded))
        cur = decoded
    if re.search(r"反转|倒序|反向|倒着|reverse", hint_low):
        raw = letters(text)
        layers.append(("Reverse+", raw[::-1]))
    return layers, base64_ok, base64_reason


def _extract_ciphertext(text: str) -> str:
    text = (text or "").strip()
    # Accept labels such as "密文：", "密文:", "密文（Base64）：", "密文(Base64):".
    m = re.search(r"密文\s*(?:[（(][^）)\n]{0,30}[）)])?\s*[：:]", text)
    if m:
        seg = text[m.end():]
        seg = re.split(
            r"\n\s*(?:问题|请问|请还原|请解密|请破解|最后单独|要求)\s*[：:]?",
            seg,
            maxsplit=1,
        )[0]
        return seg.strip()
    return text


def _parse_key(hint: str) -> str | None:
    if not hint:
        return None
    patterns = [
        r"密钥(?:为|是|：|:)?\s*[「『\"']?([A-Za-z]{2,20})",
        r"密钥(?:为|是|：|:)?\s*([A-Za-z]{2,20})\s*(?:生成|加密|，|,|。|$)",
        r"key(?:word)?\s*(?:is|=|:)?\s*([A-Za-z]{2,20})",
    ]
    stop = {"VIGENERE", "VIGENÈRE", "PLAYFAIR", "COLUMNAR", "POLYBIUS", "CAESAR", "AFFINE", "RAIL", "FENCE"}
    for pat in patterns:
        for m in re.finditer(pat, hint, re.I):
            w = m.group(1).upper()
            if w in stop or len(w) < 2:
                continue
            prefix = hint[max(0, m.start(1) - 4):m.start(1)]
            if "长度" in prefix or "未知" in prefix:
                continue
            return w
    return None


def _parse_int(pattern: str, hint: str) -> int | None:
    m = re.search(pattern, hint)
    return int(m.group(1)) if m else None


def _has_any(hint: str, words: list[str]) -> bool:
    low = hint.lower()
    return any(w.lower() in low for w in words)


def _fmt_candidate(label: str, plaintext: str, score: float) -> str:
    shown = plaintext
    if len(shown) > 900:
        shown = shown[:900] + "…"
    return f"[{score:.3f}] {label}: {shown}"


def _segment(raw: str) -> str:
    n = len(raw)
    if " " in raw or n == 0:
        return raw
    neg = -1e18
    best = [neg] * (n + 1)
    back: list[tuple[int, str] | None] = [None] * (n + 1)
    best[0] = 0.0
    max_len = max((len(w) for w in WORDS), default=1)
    for i in range(n):
        if best[i] == neg:
            continue
        if best[i] + 0.1 > best[i + 1]:
            best[i + 1] = best[i] + 0.1
            back[i + 1] = (i, raw[i])
        for j in range(i + 1, min(n, i + max_len) + 1):
            w = raw[i:j]
            if w in WORDS:
                sc = best[i] + (len(w) ** 2) + 1.0
                if sc > best[j]:
                    best[j] = sc
                    back[j] = (i, w)
    if best[n] <= 0:
        return raw
    parts = []
    idx = n
    while idx > 0 and back[idx] is not None:
        prev, w = back[idx]
        parts.append(w)
        idx = prev
    seg = " ".join(reversed(parts))
    singles = sum(1 for p in parts if len(p) == 1)
    return seg if singles <= max(4, n // 4) else raw


def _pretty_plaintext(text: str, label: str) -> str:
    pt = text
    if "Playfair" in label:
        prev = None
        while prev != pt:
            prev = pt
            pt = re.sub(r"([A-Z])X\1", r"\1\1", pt)
        if pt.endswith("X"):
            pt = pt[:-1]
    if "Columnar" in label and pt.endswith("X"):
        pt = pt[:-1]
    return _segment(pt)


def _classical_candidates(ct: str, hint_all: str, prefix: str = "") -> list[tuple[float, str, str]]:
    low = hint_all.lower()
    key_guess = (_parse_key(hint_all) or "").upper()
    cands: list[tuple[float, str, str]] = []

    def add(label: str, pt: str | None) -> None:
        if pt:
            pretty = _pretty_plaintext(pt, label)
            cands.append((score_text(pt), prefix + label, pretty))

    raw_letters = letters(ct)
    if not raw_letters and not re.search(r"[1-5]", ct):
        return cands

    # Bacon
    if _has_any(low, ["培根", "bacon"]) or re.search(r"(?:^|\s)[ABab]{5}(?:\s|$)", ct):
        for size in (24, 26):
            add(f"Bacon-{size}", decrypt_bacon(ct, size))

    # Polybius
    if _has_any(low, ["波利比奥斯", "polybius"]) or re.search(r"(?:^|\s)[1-5]{2}(?:\s|$)", ct):
        add("Polybius-keyed" if key_guess else "Polybius-std", decrypt_polybius(ct, key_guess or None))
        if key_guess:
            add("Polybius-std", decrypt_polybius(ct, None))

    # Playfair
    if _has_any(low, ["普莱费尔", "playfair", "play fair"]) and key_guess:
        add(f"Playfair key={key_guess}", decrypt_playfair(ct, key_guess))

    # Columnar
    if _has_any(low, ["列移位", "columnar", "列换位"]) and key_guess:
        pt = decrypt_columnar(ct, key_guess)
        add(f"Columnar key={key_guess}", pt)
        if pt.endswith("X"):
            add(f"Columnar key={key_guess} (无尾X)", pt[:-1])

    # Rail fence (+ rot13/atbash layer)
    rail_hint = _has_any(low, ["栅栏", "rail", "fence"])
    other_family = _has_any(low, [
        "凯撒", "caesar", "维吉尼亚", "vigen", "仿射", "affine", "atbash", "埃特巴什",
        "rot13", "培根", "bacon", "波利比奥斯", "polybius", "普莱费尔", "playfair",
        "列移位", "columnar", "列换位", "base64", "hex", "morse", "摩斯",
    ])
    rail_count = _parse_int(r"(\d+)\s*栏", hint_all) or _parse_int(r"栏数为\s*(\d+)", hint_all)
    if rail_hint or not other_family:
        rails_range = [rail_count] if rail_count else list(range(2, 9))
        for pre_label, pre_text in (("", ct), ("ROT13+", decrypt_caesar(ct, 13)), ("Atbash+", decrypt_atbash(ct))):
            for r in rails_range:
                if r and 2 <= r <= 12 and len(raw_letters) >= r:
                    add(f"{pre_label}Rail-{r}", decrypt_rail_fence(pre_text, r))

    # Caesar / ROT13 / Atbash / affine
    if _has_any(low, ["凯撒", "caesar", "rot13", "atbash", "埃特巴什", "仿射", "affine", "组合"]) or not cands:
        shift = _parse_int(r"(?:位移|移动|shift)\s*(?:为|是|=|：|:)?\s*(\d+)", hint_all)
        for s in ([shift] if shift is not None and 0 <= shift < 26 else range(1, 26)):
            add(f"Caesar-{s}", decrypt_caesar(ct, s))
        add("ROT13", decrypt_caesar(ct, 13))
        add("Atbash", decrypt_atbash(ct))
        m = re.search(r"\ba\s*=\s*(\d+)\s*[,，;；\s]+\s*b\s*=\s*(\d+)", hint_all)
        if not m:
            m = re.search(r"\(\s*(\d+)\s*\*?\s*x\s*\+\s*(\d+)\s*\)", hint_all, re.I)
        if m:
            add(f"Affine a={m.group(1)} b={m.group(2)}", decrypt_affine(ct, int(m.group(1)), int(m.group(2))))
        else:
            for a in [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]:
                for b in range(26):
                    add(f"Affine a={a} b={b}", decrypt_affine(ct, a, b))

    # Vigenere
    vig_hint = _has_any(low, ["维吉尼亚", "vigen", "维基尼亚"])
    if vig_hint or not cands:
        if key_guess:
            add(f"Vigenere key={key_guess}", decrypt_vigenere(ct, key_guess))
        raw_ct = letters(ct)
        key_len = _parse_int(r"密钥长度(?:已知)?(?:为|是|=)?\s*(\d+)", hint_all)
        lengths = [key_len] if key_len and 1 <= key_len <= 12 else list(range(2, 9))
        for klen in lengths:
            if klen and len(raw_ct) >= klen * 4:
                k = _vigenere_best_shifts(raw_ct, klen)
                add(f"Vigenere len={klen} key≈{k}", decrypt_vigenere(raw_ct, k))

    if not cands:
        add("Atbash", decrypt_atbash(ct))
        for s in range(1, 26):
            add(f"Caesar-{s}", decrypt_caesar(ct, s))
        for a in [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]:
            for b in range(26):
                add(f"Affine a={a} b={b}", decrypt_affine(ct, a, b))
    return cands


_MONO_WORD_INDEX: dict[tuple[int, str], list[str]] | None = None


def _mono_pattern(word: str) -> str:
    """Word-shape signature, e.g. MEETING -> 0122343."""
    mapping: dict[str, str] = {}
    out = []
    for ch in word.lower():
        if ch not in mapping:
            mapping[ch] = chr(97 + len(mapping))
        out.append(mapping[ch])
    return "".join(out)


def _mono_word_index() -> dict[tuple[int, str], list[str]]:
    """Lazy index of the bundled generic English word list by (length, pattern)."""
    global _MONO_WORD_INDEX
    if _MONO_WORD_INDEX is not None:
        return _MONO_WORD_INDEX
    index: dict[tuple[int, str], list[str]] = {}
    path = Path(__file__).resolve().parent / "data" / "english_common.txt"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for raw in lines:
        word = raw.strip().lower()
        if word.isalpha():
            index.setdefault((len(word), _mono_pattern(word)), []).append(word)
    _MONO_WORD_INDEX = index
    return index


def _solve_monoalphabetic(ct: str) -> tuple[str, dict[str, str]] | None:
    """Solve an English monoalphabetic substitution via word patterns + CSP.

    Words keep their original spacing, so each cipher word must have the same
    repeated-letter pattern as a common English word. A small backtracking
    search enforces one-to-one cipher->plain consistency across all words and
    uses forward checking on remaining words. No cipher key or answer is stored.
    """
    tokens = re.findall(r"[A-Za-z]+", ct or "")
    if len(tokens) < 3:
        return None
    uniq = list(dict.fromkeys(t.upper() for t in tokens))
    index = _mono_word_index()
    if not index:
        return None
    candidates: dict[str, list[str]] = {}
    for tok in uniq:
        if len(tok) == 1:
            cand = ["A", "I"]
        else:
            cand = [w.upper() for w in index.get((len(tok), _mono_pattern(tok)), [])]
        if not cand:
            return None
        # Keep the search bounded while preserving the frequency order.
        candidates[tok] = cand[:500]
    order = sorted(uniq, key=lambda t: (len(candidates[t]), -len(t)))

    def bind(word: str, plain: str, cmap: dict[str, str], rmap: dict[str, str]) -> bool:
        for c, p in zip(word, plain):
            if c in cmap:
                if cmap[c] != p:
                    return False
            elif p in rmap:
                return False
            else:
                cmap[c] = p
                rmap[p] = c
        return True

    nodes = [0]

    def search(idx: int, cmap: dict[str, str], rmap: dict[str, str]) -> dict[str, str] | None:
        nodes[0] += 1
        if nodes[0] > 50000:
            return None
        if idx == len(order):
            return dict(cmap)
        word = order[idx]
        for plain in candidates[word]:
            m2 = dict(cmap)
            r2 = dict(rmap)
            if not bind(word, plain, m2, r2):
                continue
            ok = True
            for rem in order[idx + 1:]:
                if not any(bind(rem, cw, dict(m2), dict(r2)) for cw in candidates[rem]):
                    ok = False
                    break
            if not ok:
                continue
            result = search(idx + 1, m2, r2)
            if result is not None:
                return result
        return None

    cmap = search(0, {}, {})
    if not cmap:
        return None
    plain_out = "".join(cmap.get(ch.upper(), ch) if ch.isalpha() else ch for ch in ct)
    return plain_out, cmap


def solve(ciphertext: str, hint: str = "", cipher: str = "", key: str = "") -> str:
    ct = _extract_ciphertext(ciphertext)
    if not ct and hint:
        ct = _extract_ciphertext(hint)
    meta_source = hint.strip()
    # If the caller passed only a short hint while ciphertext still carries the
    # full question text, keep the question metadata (block size, cipher name,
    # etc.) available for parsing too.
    if any(tok in ciphertext for tok in ("密文", "加密", "编码", "Hill", "hill", "希尔")):
        meta_source = f"{ciphertext}\n{meta_source}".strip()
    hint_all = f"{meta_source}\n{cipher}\n{key}".strip()
    low = hint_all.lower()
    if key and key.strip():
        # explicit key overrides parsed key in _classical_candidates
        hint_all = f"{hint_all}\n密钥为 {key.strip()}"
    raw_letters = letters(ct)
    if not raw_letters and not re.search(r"[1-5]", ct) and not re.search(r"[.\-]", ct):
        return "[cipher_solve] 未识别到密文字母、波利比奥斯数字或摩斯符号。"

    # Monoalphabetic substitution over space-separated English words.
    if _has_any(low, ["单表替换", "单表代换", "单表密码", "monoalphabetic", "mono-substitution"]):
        mono_result = _solve_monoalphabetic(ct)
        if mono_result:
            plain, _mapping = mono_result
            return "\n".join([
                "[cipher_solve] 单表替换已破解（英文词形模式 + 全词表一致性约束）",
                f"[明文] {plain}",
            ])
        return ("[cipher_solve] 单表替换：未能按英文词形约束求解；请确认密文拼写和空格是否完整，"
                "或用 python_exec 结合单词重复字母模式继续求解，不要凭猜测补词。")

    # Binary ciphertext over UTF-8 bytes (outer Base64 only carries raw bytes).
    # The prompt's shared menu lists Hill/Vigenere/Affine/Columnar/Rail-Fence, so
    # try all cheap generic byte solvers instead of short-circuiting on the word
    # "Hill" appearing in the menu.
    byte_result = _solve_byte_ciphers(ct, hint_all, cipher)
    if byte_result:
        return byte_result
    raw_binary = None
    compact_ct = re.sub(r"\s+", "", ct or "")
    looks_hex = bool(compact_ct and len(compact_ct) % 2 == 0
                     and re.fullmatch(r"[0-9A-Fa-f]+", compact_ct))
    if "base64" in low and not looks_hex:
        raw_binary = _binary_base64_bytes(ct)
        if raw_binary is None:
            m = re.search(r"[A-Za-z0-9+/]{16,}={0,2}", ct or "")
            if m:
                raw_binary = _binary_base64_bytes(m.group(0))
    explicit_hill = (
        "hill" in (cipher or "").lower()
        or "希尔" in (cipher or "")
        or bool(re.search(r"(?:使用|采用|按|用)\s*Hill|Hill\s*(?:加密|密码)", hint_all, re.I))
        or bool(_hill_explicit_block_size(hint_all))
    )
    if explicit_hill:
        return _solve_hill(ct, hint_all) or (
            "[cipher_solve] Hill 密码：未能恢复矩阵；请确认密文完整。"
        )
    if raw_binary is not None:
        return (
            f"[cipher_solve] 检测到 Base64 二进制密文（{len(raw_binary)} 字节、UTF-8 字节级密码）。"
            "已自动尝试 Affine、Rail Fence、Hill、Columnar、Vigenère 周期结构未得到可读明文；"
            "请勿写 256^k 级或大范围随机穷举循环（会拖到 180s 超时），"
            "可改用已知密钥/已知明文前缀缩小范围，或分析其他分组/周期结构。"
        )

    layers, b64_ok, b64_reason = decode_layers(ct, low)
    cands: list[tuple[float, str, str]] = []
    for prefix, text in layers:
        if prefix:
            # direct decoded text (e.g. Base64 of plaintext)
            if _looks_text(text):
                pretty = _pretty_plaintext(text, prefix)
                cands.append((score_text(text), prefix + "Direct", pretty))
        cands.extend(_classical_candidates(text, hint_all, prefix))

    best: dict[str, tuple[float, str, str]] = {}
    for sc, label, pt in cands:
        k = letters(pt)
        if not k:
            continue
        if k not in best or sc > best[k][0]:
            best[k] = (sc, label, pt)
    ranked = sorted(best.values(), key=lambda x: x[0], reverse=True)[:8]
    lines = ["[cipher_solve] 候选明文（按英文可读性从高到低）："]
    if ranked:
        for sc, label, pt in ranked:
            lines.append(_fmt_candidate(label, pt, sc))
    else:
        lines.append("（没有生成可读候选，请检查密文是否完整或换一种密码类型）")
    lines.append("提示：优先采用得分最高且能通顺断词的明文，再从明文里提取题目所问字段作答。")
    # Base64 validity note: only when relevant (prompt mentions Base64 or compact b64-like blob)
    compact = re.sub(r"\s+", "", ct)
    b64_relevant = (
        "base64" in low
        or (len(compact) >= 12 and bool(re.search(r"[+/=]", compact)))
    )
    if b64_relevant:
        if b64_ok:
            lines.append("[编码校验] Base64：通过（已自动解码为可读文本并继续破译）。")
        else:
            lines.append(
                f"[编码校验] Base64：不通过（{b64_reason}）——不要按 Base64 硬解，按上述古典密码候选继续。"
            )
    return "\n".join(lines)


def handle_tool(args: dict[str, Any], default_text: str = "") -> str:
    raw_ct = str(
        args.get("ciphertext", "")
        or args.get("text", "")
        or args.get("prompt", "")
        or default_text
        or ""
    )
    raw_hint = str(args.get("hint", "") or "")
    if not raw_hint and default_text:
        raw_hint = default_text
    return solve(
        ciphertext=raw_ct,
        hint=raw_hint,
        cipher=str(args.get("cipher", "") or ""),
        key=str(args.get("key", "") or ""),
    )