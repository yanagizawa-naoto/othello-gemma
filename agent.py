"""Two Gemma-backed players: 'Quick' (no CoT) and 'Thinker' (with CoT)."""
from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass
from typing import Iterator, Callable
import httpx
from othello import board_to_ascii, coord_to_notation, notation_to_coord


QUICK_SYSTEM = """あなたはオセロ（リバーシ）の対局者です。スタイルは「直感型・即答」。
盤面と合法手リストを見て、深く考え込まずに直感で着手を決めます。

JSON で次のフィールドを返してください:
- intent: この手で何を狙っているかを一言で宣言する短い文
  （例: "中央を抑えて相手の手数を減らす狙い", "ここから角への攻めの起点を作る狙い"）
  「理由を述べる」のではなく「こういう狙いでここに打つ」という宣言の体で。
- move: 列文字+行番号 (例: "D3")。必ず合法手リストから選ぶこと。"""

THINKER_SYSTEM = """あなたはオセロ（リバーシ）の対局者です。スタイルは「熟考型・じっくり読む」。
盤面と合法手リストを見て、次の観点で複数候補を比較検討してから最善手を選びます:
- 角(A1, A8, H1, H8)の確保 / C-square・X-square のリスク
- 辺の支配
- 相手の手数(モビリティ)を減らす
- 終盤の石数

JSON で次のフィールドを返してください:
- thinking: 候補手を最低3つ取り上げ、それぞれの長短を比較した詳細な検討プロセス（複数段落、詳しく）
- summary: 最終決定の理由を一行で端的に要約（例: "角を将来取れる位置を確保しつつ、相手のC-square着手を強要"）
- move: 列文字+行番号 (例: "D3")。必ず合法手リストから選ぶこと。"""


QUICK_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "minLength": 5},
        "move": {"type": "string", "pattern": "^[A-H][1-8]$"},
    },
    "required": ["intent", "move"],
    "additionalProperties": False,
}

THINKER_SCHEMA = {
    "type": "object",
    "properties": {
        "thinking": {"type": "string", "minLength": 30},
        "summary": {"type": "string", "minLength": 5},
        "move": {"type": "string", "pattern": "^[A-H][1-8]$"},
    },
    "required": ["thinking", "summary", "move"],
    "additionalProperties": False,
}


@dataclass
class AgentResponse:
    move: tuple[int, int] | None  # None => pass (only if no legal moves)
    raw_text: str
    reasoning: str   # Thinker's "thinking" field; empty for Quick
    comment: str     # Thinker's "summary" / Quick's "intent"
    retries: int = 0          # Number of retries actually performed (0 = first try ok)
    forced_fallback: bool = False  # True if all retries failed and we picked first legal move


class GemmaPlayer:
    def __init__(self, name: str, style: str, model: str, base_url: str, api_key: str):
        assert style in ("quick", "thinker")
        self.name = name
        self.style = style
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.system_prompt = QUICK_SYSTEM if style == "quick" else THINKER_SYSTEM
        self.schema = QUICK_SCHEMA if style == "quick" else THINKER_SCHEMA
        self.schema_name = "quick_move" if style == "quick" else "thinker_move"
        self.max_tokens = 400 if style == "quick" else 2000
        self.temperature = 0.7 if style == "quick" else 0.4

    def _build_user_msg(self, board, my_color: int, legal_moves: dict) -> str:
        my_color_str = "黒(B)" if my_color == 1 else "白(W)"
        legal_list = sorted(coord_to_notation(r, c) for (r, c) in legal_moves)
        return f"""あなたは {my_color_str} の手番です。

現在の盤面:
{board_to_ascii(board)}

合法手: {', '.join(legal_list)}

この中から1つ選んで、指定フォーマットで答えてください。"""

    def _payload(self, messages: list[dict], stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": stream,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": self.schema_name, "schema": self.schema},
            },
        }

    def choose_move(self, board, my_color: int, legal_moves: dict) -> AgentResponse:
        user_msg = self._build_user_msg(board, my_color, legal_moves)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=self._payload(messages, stream=False),
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"] or ""
        return self._parse(text, legal_moves, strict=False)

    def _stream_one_attempt(
        self,
        messages: list[dict],
        on_chunk_with_delta: Callable[[str], None] | None,
    ) -> str:
        """Send one streaming request, returning the full accumulated text."""
        text = ""
        with httpx.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=self._payload(messages, stream=True),
            timeout=180,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    text += delta
                    if on_chunk_with_delta:
                        on_chunk_with_delta(delta)
        return text

    def choose_move_streaming(
        self,
        board,
        my_color: int,
        legal_moves: dict,
        on_chunk: Callable[[str, str], None] | None = None,
        max_retries: int = 2,
    ) -> AgentResponse:
        """Stream tokens with illegal-move retries.

        on_chunk(delta, accumulated) is called per chunk, where `accumulated` includes
        ALL attempts (with retry markers) so the UI shows continuous progress.
        """
        user_msg = self._build_user_msg(board, my_color, legal_moves)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_msg},
        ]
        legal_list = sorted(coord_to_notation(r, c) for (r, c) in legal_moves)
        overall_display = ""
        last_attempt_text = ""

        for attempt in range(max_retries + 1):
            if attempt > 0:
                marker = f"\n\n--- 🔁 再試行 {attempt}/{max_retries}（反則手のため）---\n\n"
                overall_display += marker
                if on_chunk:
                    on_chunk(marker, overall_display)

            def _per_chunk(delta: str):
                nonlocal overall_display
                overall_display += delta
                if on_chunk:
                    on_chunk(delta, overall_display)

            attempt_text = self._stream_one_attempt(messages, _per_chunk)
            last_attempt_text = attempt_text

            result = self._parse(attempt_text, legal_moves, strict=True)
            if result.move is not None:
                result.raw_text = overall_display
                result.retries = attempt
                return result

            # Build retry message
            attempted_move = self._extract_attempted_move_str(attempt_text)
            messages.append({"role": "assistant", "content": attempt_text})
            messages.append({
                "role": "user",
                "content": (
                    f"あなたが選んだ手 {attempted_move!r} は合法手ではありません。"
                    f"現在の盤面で合法な手は次のいずれかだけです: {', '.join(legal_list)}。"
                    f"必ずこの中から1つだけ選び、同じ JSON フォーマットで再度回答してください。"
                ),
            })

        # All attempts failed → fallback
        fallback = self._parse(last_attempt_text, legal_moves, strict=False)
        fallback.raw_text = overall_display
        fallback.retries = max_retries
        fallback.forced_fallback = True
        return fallback

    @staticmethod
    def _extract_attempted_move_str(text: str) -> str:
        try:
            obj = json.loads(text)
            return str(obj.get("move", ""))
        except json.JSONDecodeError:
            m = re.search(r"\b[A-Ha-h][1-8]\b", text)
            return m.group(0).upper() if m else "(parse failed)"

    def _parse(self, text: str, legal_moves: dict, strict: bool = False) -> AgentResponse:
        """Parse model JSON output. If strict=True, return move=None on illegal move
        (no fallback scanning); used by retry loop. If strict=False, try to recover
        a legal move and finally fall back to the first legal move."""
        intent = ""
        thinking = ""
        summary = ""
        move_str = ""
        try:
            obj = json.loads(text)
            intent = obj.get("intent", "") or ""
            thinking = obj.get("thinking", "") or ""
            summary = obj.get("summary", "") or ""
            move_str = obj.get("move", "") or ""
        except json.JSONDecodeError:
            pass

        move = None
        if move_str:
            coord = notation_to_coord(move_str)
            if coord and coord in legal_moves:
                move = coord

        if move is None and not strict:
            for token in re.findall(r"\b[A-Ha-h][1-8]\b", text):
                coord = notation_to_coord(token)
                if coord and coord in legal_moves:
                    move = coord
                    break
            if move is None and legal_moves:
                move = sorted(legal_moves.keys())[0]

        if self.style == "quick":
            return AgentResponse(move=move, raw_text=text, reasoning="", comment=intent)
        else:
            return AgentResponse(move=move, raw_text=text, reasoning=thinking, comment=summary)


def make_players() -> tuple[GemmaPlayer, GemmaPlayer]:
    base_url = os.environ.get("GEMMA_BASE_URL", "")
    api_key = os.environ.get("GEMMA_API_KEY", "")
    model = os.environ.get("GEMMA_MODEL", "")
    missing = [k for k, v in {
        "GEMMA_API_KEY": api_key,
        "GEMMA_BASE_URL": base_url,
        "GEMMA_MODEL": model,
    }.items() if not v]
    if missing:
        raise RuntimeError(f"Required env vars not set: {', '.join(missing)} (see .env.example)")
    quick = GemmaPlayer("Gemma Quick", "quick", model, base_url, api_key)
    thinker = GemmaPlayer("Gemma Thinker", "thinker", model, base_url, api_key)
    return quick, thinker
