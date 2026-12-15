"""Markdown + inline LaTeX parser converting readable solution notes into renderer AST."""

from __future__ import annotations

import re
from typing import Any

from renderer import Expr, Frac, LineBlock, Seq, Space, Sqrt, Sub, SubSup, Sup, Text, Token


LATEX_CMD_MAP: dict[str, str] = {
    "approx": "≈",
    "therefore": "∴",
    "Omega": "Ω",
    "omega": "ω",
    "times": "×",
    "cdot": "·",
    "pm": "±",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "pi": "π",
    "varphi": "φ",
    "phi": "φ",
    "Delta": "Δ",
    "infty": "∞",
    "sim": "~",
    "rightarrow": "→",
    "to": "→",
    "forall": "∀",
    "exists": "∃",
    "%": "%",
    "|": "|",
}

MULTI_TOKENS_DESC = ["max", "min"]


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _read_braced(s: str, i: int) -> tuple[str, int]:
    """Read `{...}` balancing nested braces, or a single char/command if unbraced."""
    i = _skip_ws(s, i)
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth = 1
        start = i + 1
        i += 1
        while i < len(s) and depth > 0:
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        return s[start : i - 1], i
    if s[i] == "\\":
        j = i + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        if j == i + 1 and j < len(s):
            j += 1
        return s[i:j], j
    return s[i], i + 1


def _token_for_word(word: str, bank_keys: set[str]) -> Expr:
    if word in bank_keys:
        return Token(word)
    items: list[Expr] = []
    i = 0
    while i < len(word):
        matched = False
        for kw in MULTI_TOKENS_DESC:
            if word.startswith(kw, i) and kw in bank_keys:
                items.append(Token(kw, scale=1.18))
                i += len(kw)
                matched = True
                break
        if matched:
            continue
        items.append(Token(word[i]))
        i += 1
    return items[0] if len(items) == 1 else Seq(items)


def parse_math(math_str: str, bank_keys: set[str]) -> Expr:
    """Parse LaTeX math string into Expr AST."""
    items, _ = _parse_math_seq(math_str, 0, bank_keys)
    if not items:
        return Space(0.0)
    return items[0] if len(items) == 1 else Seq(items)


def _parse_atom(s: str, i: int, bank_keys: set[str]) -> tuple[Expr | None, int]:
    if i >= len(s):
        return None, i
    ch = s[i]

    if ch == "{":
        inner, nxt = _read_braced(s, i)
        return parse_math(inner, bank_keys), nxt

    if ch == "\\":
        j = i + 1
        if j < len(s) and not s[j].isalpha():
            cmd = s[j]
            nxt = j + 1
            if cmd in (",", ";", ":"):
                return Space(2.5), nxt
            if cmd == " ":
                return Space(4.0), nxt
            mapped = LATEX_CMD_MAP.get(cmd, cmd)
            return Token(mapped), nxt
        while j < len(s) and s[j].isalpha():
            j += 1
        cmd = s[i + 1 : j]
        nxt = j

        if cmd in ("frac", "dfrac", "tfrac"):
            num_s, nxt = _read_braced(s, nxt)
            den_s, nxt = _read_braced(s, nxt)
            return Frac(parse_math(num_s, bank_keys), parse_math(den_s, bank_keys)), nxt

        if cmd == "sqrt":
            inner_s, nxt = _read_braced(s, nxt)
            return Sqrt(parse_math(inner_s, bank_keys)), nxt

        if cmd in ("text", "mathrm", "mathbf", "operatorname"):
            inner_s, nxt = _read_braced(s, nxt)
            return _token_for_word(inner_s, bank_keys), nxt

        if cmd in ("left", "right"):
            nxt = _skip_ws(s, nxt)
            if nxt < len(s):
                delim = s[nxt]
                if delim == ".":
                    return Space(0.0), nxt + 1
                if delim == "\\" and nxt + 1 < len(s):
                    return Token(s[nxt + 1]), nxt + 2
                return Token(delim), nxt + 1
            return Space(0.0), nxt

        if cmd in ("quad", "qquad"):
            return Space(8.0 if cmd == "quad" else 14.0), nxt

        if cmd in LATEX_CMD_MAP:
            return Token(LATEX_CMD_MAP[cmd]), nxt

        return _token_for_word(cmd, bank_keys), nxt

    if ch.isalpha():
        j = i
        while j < len(s) and s[j].isalpha():
            j += 1
        word = s[i:j]
        # Inside math mode, e.g. `I_O` -> word before `_` is usually a single variable,
        # unless it's a known subscript word like `max` or `min` or `BE` or `CES`
        if word in MULTI_TOKENS_DESC or word in ("mA", "kV", "Hz", "dB"):
            return _token_for_word(word, bank_keys), j
        # Keep adjacent multi-letter words if longer than 1 char only if no '_' or '^' immediately splits last char,
        # otherwise emit letter-by-letter so `R_1` / `I_O` / `max` all behave cleanly
        if j < len(s) and s[j] in ("_", "^") and len(word) > 1:
            return _token_for_word(word[:-1], bank_keys), j - 1
        return _token_for_word(word, bank_keys), j

    if ch.isdigit() or ch == ".":
        j = i
        while j < len(s) and (s[j].isdigit() or s[j] == "."):
            j += 1
        num_str = s[i:j]
        # Render multi-digit numbers cleanly char-by-char (preserves natural dot placement)
        return Text(num_str), j

    return Token(ch), i + 1


def _parse_math_seq(s: str, i: int, bank_keys: set[str]) -> tuple[list[Expr], int]:
    items: list[Expr] = []
    n = len(s)
    while i < n:
        if s[i].isspace():
            i += 1
            continue
        atom, i = _parse_atom(s, i, bank_keys)
        if atom is None:
            break

        # Attach any trailing _sub and/or ^sup in either order
        sub_expr: Expr | None = None
        sup_expr: Expr | None = None
        while i < n:
            k = _skip_ws(s, i)
            if k < n and s[k] == "_" and sub_expr is None:
                sub_s, i = _read_braced(s, k + 1)
                sub_expr = parse_math(sub_s, bank_keys)
            elif k < n and s[k] == "^" and sup_expr is None:
                sup_s, i = _read_braced(s, k + 1)
                sup_expr = parse_math(sup_s, bank_keys)
            else:
                break

        if sub_expr is not None and sup_expr is not None:
            items.append(SubSup(atom, sub_expr, sup_expr))
        elif sub_expr is not None:
            items.append(Sub(atom, sub_expr))
        elif sup_expr is not None:
            items.append(Sup(atom, sup_expr))
        else:
            items.append(atom)

    return items, i


INLINE_SPLIT_RE = re.compile(r"(\$[^$]+\$)")


def parse_line_content(line: str, bank_keys: set[str]) -> Expr:
    """Parse a prose + inline-$LaTeX$ line into an Expr."""
    parts = INLINE_SPLIT_RE.split(line)
    exprs: list[Expr] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) >= 2:
            exprs.append(parse_math(part[1:-1], bank_keys))
        else:
            # Handle literal standalone spaces cleanly
            i = 0
            while i < len(part):
                if part[i] == " ":
                    j = i
                    while j < len(part) and part[j] == " ":
                        j += 1
                    exprs.append(Space(4.2 * (j - i)))
                    i = j
                else:
                    j = i
                    while j < len(part) and part[j] != " ":
                        j += 1
                    seg = part[i:j]
                    # Keep literal text segments with glyph-by-glyph matching
                    for ch in seg:
                        exprs.append(Token(ch))
                    i = j
    if not exprs:
        return Space(0.0)
    return exprs[0] if len(exprs) == 1 else Seq(exprs)


def parse_document(source: str, bank: dict[str, Any]) -> list[LineBlock]:
    """Parse Markdown + inline LaTeX document text into LineBlock list."""
    bank_keys = set(bank.keys())
    blocks: list[LineBlock] = []

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            blocks.append(LineBlock(kind="blank"))
            continue

        if stripped in ("---pagebreak---", "\\newpage", "===pagebreak==="):
            blocks.append(LineBlock(kind="pagebreak"))
            continue

        heading_m = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading_m:
            level = len(heading_m.group(1))
            content = heading_m.group(2).strip()
            blocks.append(LineBlock(kind="heading", level=level, expr=parse_line_content(content, bank_keys)))
            continue

        leading_spaces = len(raw_line) - len(raw_line.lstrip(" "))
        blocks.append(
            LineBlock(
                kind="line",
                indent_spaces=leading_spaces,
                expr=parse_line_content(raw_line.lstrip(" "), bank_keys),
            )
        )

    return blocks
