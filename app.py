"""Streamlit UI for Gemma Quick vs Gemma Thinker Othello match.

Minimal LINE-style UI: board on left, growing stack of green chat bubbles on right.
"""
from __future__ import annotations
import html
import time
import streamlit as st
from dotenv import load_dotenv

from othello import (
    GameState, BLACK, WHITE, count_stones,
)
from agent import make_players

load_dotenv()
st.set_page_config(page_title="Gemma vs Gemma — Othello", layout="wide")


def init_state():
    if "game" not in st.session_state:
        st.session_state.game = GameState()
    if "players" not in st.session_state:
        quick, thinker = make_players()
        st.session_state.players = {BLACK: quick, WHITE: thinker}
    if "running" not in st.session_state:
        st.session_state.running = False
    if "error" not in st.session_state:
        st.session_state.error = None


GLOBAL_CSS = """
<style>
.othello-board { border-collapse: collapse; margin: 0; }
.othello-board td { width: 44px; height: 44px; background: #2e7d32;
    border: 1px solid #1b4d20; text-align: center; vertical-align: middle;
    font-size: 26px; font-weight: bold; color: white; }
.othello-board td.legal { background: #4caf50; }
.othello-board td.last { box-shadow: inset 0 0 0 3px #ffd54f; }
.othello-board th { width: 22px; height: 22px; text-align: center;
    font-family: monospace; color: #888; padding: 2px; font-size: 12px; }
.stone-black { color: #111; text-shadow: 0 0 3px #fff; }
.stone-white { color: #fafafa; text-shadow: 0 0 3px #000; }

/* Chat bubble feed */
.bubble-row { display: flex; margin: 8px 0; align-items: flex-end; }
.bubble-row.left  { justify-content: flex-start; }
.bubble-row.right { justify-content: flex-end; }

.bubble-avatar {
    width: 32px; height: 32px; border-radius: 50%;
    background: #fff; border: 2px solid #888;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px; flex-shrink: 0; margin: 0 6px;
}
.bubble-avatar.black { background: #111; color: #fff; }
.bubble-avatar.white { background: #fafafa; color: #111; border-color: #111; }

.bubble {
    padding: 9px 13px; border-radius: 18px;
    max-width: 80%; line-height: 1.45;
    box-shadow: 0 1px 2px rgba(0,0,0,0.12);
    font-size: 14px;
}
.bubble.quick   { background: #8de08a; color: #1b3a1a; }
.bubble.thinker { background: #a3d3f5; color: #0e2a44; }
.bubble.thinking.quick   { background: #d6f0d4; font-style: italic; opacity: 0.9; }
.bubble.thinking.thinker { background: #d8ebf8; font-style: italic; opacity: 0.9; }
.bubble .meta {
    font-size: 11px; opacity: 0.7;
    margin-bottom: 3px;
}
.bubble .move-chip {
    display: inline-block;
    color: #fff;
    padding: 1px 8px; border-radius: 10px;
    font-family: monospace; font-weight: bold;
    margin-left: 6px; font-size: 12px;
}
.bubble.quick   .move-chip { background: #2e7d32; }
.bubble.thinker .move-chip { background: #1565c0; }
.bubble .retry-flag {
    display: inline-block; background: #ffb74d; color: #4e2a00;
    padding: 1px 6px; border-radius: 8px; font-size: 10px; margin-left: 4px;
}
.bubble .fb-flag {
    display: inline-block; background: #e57373; color: #fff;
    padding: 1px 6px; border-radius: 8px; font-size: 10px; margin-left: 4px;
}
.bubble-content { white-space: pre-wrap; }
</style>
"""


def render_board_html(board, highlight_moves: dict | None = None,
                      highlight_last: tuple[int, int] | None = None) -> str:
    highlight_moves = highlight_moves or {}
    parts = ['<table class="othello-board">',
             '<tr><th></th>' + ''.join(f'<th>{chr(ord("A") + c)}</th>' for c in range(8)) + '</tr>']
    for r in range(8):
        parts.append(f'<tr><th>{r + 1}</th>')
        for c in range(8):
            cell = board[r][c]
            classes = []
            if (r, c) in highlight_moves:
                classes.append('legal')
            if highlight_last == (r, c):
                classes.append('last')
            content = ''
            if cell == BLACK:
                content = '<span class="stone-black">●</span>'
            elif cell == WHITE:
                content = '<span class="stone-white">●</span>'
            elif (r, c) in highlight_moves:
                content = '<span style="color:#fff;opacity:0.4;font-size:14px">·</span>'
            cls = f' class="{" ".join(classes)}"' if classes else ''
            parts.append(f'<td{cls}>{content}</td>')
        parts.append('</tr>')
    parts.append('</table>')
    return '\n'.join(parts)


def parse_move_to_coord(notation: str) -> tuple[int, int] | None:
    if notation == "PASS" or len(notation) != 2:
        return None
    col = ord(notation[0]) - ord('A')
    row = int(notation[1]) - 1
    return (row, col)


def bubble_html(h: dict) -> str:
    is_quick = h["player"] == BLACK
    side = "left" if is_quick else "right"
    avatar_cls = "black" if is_quick else "white"
    avatar_glyph = "●" if is_quick else "○"
    name = "Quick" if is_quick else "Thinker"
    move = h["move"]
    summary = h.get("comment") or "(出力なし)"
    summary_safe = html.escape(summary)
    retries = h.get("retries", 0)
    forced = h.get("forced_fallback", False)
    flag = ""
    if retries > 0:
        if forced:
            flag = f'<span class="fb-flag">⚠ FB</span>'
        else:
            flag = f'<span class="retry-flag">🔁{retries}</span>'

    bubble_kind = "quick" if is_quick else "thinker"
    bubble_inner = (
        f'<div class="meta">{name}</div>'
        f'<div class="bubble-content">{summary_safe}</div>'
        f'<div style="margin-top:4px"><span class="move-chip">{move}</span>{flag}</div>'
    )
    avatar = f'<div class="bubble-avatar {avatar_cls}">{avatar_glyph}</div>'
    bubble = f'<div class="bubble {bubble_kind}">{bubble_inner}</div>'
    if side == "left":
        return f'<div class="bubble-row left">{avatar}{bubble}</div>'
    else:
        return f'<div class="bubble-row right">{bubble}{avatar}</div>'


def thinking_bubble_html(player: int) -> str:
    is_quick = player == BLACK
    side = "left" if is_quick else "right"
    avatar_cls = "black" if is_quick else "white"
    avatar_glyph = "●" if is_quick else "○"
    name = "Quick" if is_quick else "Thinker"
    bubble_kind = "quick" if is_quick else "thinker"
    bubble = f'<div class="bubble thinking {bubble_kind}"><div class="meta">{name}</div>考え中…</div>'
    avatar = f'<div class="bubble-avatar {avatar_cls}">{avatar_glyph}</div>'
    if side == "left":
        return f'<div class="bubble-row left">{avatar}{bubble}</div>'
    return f'<div class="bubble-row right">{bubble}{avatar}</div>'


def render_feed(game: GameState, thinking_player: int | None = None) -> str:
    """Newest first: thinking indicator at top, then history reversed."""
    parts = []
    if thinking_player is not None:
        parts.append(thinking_bubble_html(thinking_player))
    for h in reversed(game.history):
        parts.append(bubble_html(h))
    return "\n".join(parts)


def step_one_move(feed_placeholder, game: GameState):
    if game.is_over:
        st.session_state.running = False
        return
    legal = game.current_valid_moves()
    if not legal:
        game.pass_turn(reasoning="(合法手なしのためパス)", comment="PASS")
        return

    player = st.session_state.players[game.turn]
    current_color = game.turn

    # Show "thinking" bubble immediately
    feed_placeholder.markdown(render_feed(game, thinking_player=current_color), unsafe_allow_html=True)

    def on_chunk(_delta: str, _acc: str):
        # Keep the thinking bubble visible during streaming; don't dump raw JSON.
        pass

    try:
        resp = player.choose_move_streaming(game.board, current_color, legal, on_chunk=on_chunk)
    except Exception as e:
        st.session_state.error = f"{player.name} エラー: {e}"
        st.session_state.running = False
        return

    if resp.move is None:
        game.pass_turn(
            reasoning=resp.reasoning or resp.comment or "(モデルが手を出せず)",
            raw_text=resp.raw_text, comment=resp.comment,
            retries=resp.retries, forced_fallback=resp.forced_fallback,
        )
    else:
        r, c = resp.move
        game.play(
            r, c,
            reasoning=resp.reasoning, raw_text=resp.raw_text, comment=resp.comment,
            retries=resp.retries, forced_fallback=resp.forced_fallback,
        )


def main():
    init_state()
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    game: GameState = st.session_state.game
    b, w = count_stones(game.board)

    col_left, col_right = st.columns([1, 1])

    with col_left:
        # Compact header
        if game.is_over:
            winner = game.winner()
            if winner == BLACK:
                st.markdown(f"### 🏆 ● Quick 勝ち  `{b} - {w}`")
            elif winner == WHITE:
                st.markdown(f"### 🏆 ○ Thinker 勝ち  `{w} - {b}`")
            else:
                st.markdown(f"### 🤝 引き分け  `{b} - {w}`")
        else:
            turn = "● Quick" if game.turn == BLACK else "○ Thinker"
            st.markdown(f"### `● {b}` : `○ {w}`   →  次: **{turn}**")

        last_coord = parse_move_to_coord(game.history[-1]["move"]) if game.history else None
        legal = game.current_valid_moves() if not game.is_over else {}
        st.markdown(
            render_board_html(game.board, highlight_moves=legal, highlight_last=last_coord),
            unsafe_allow_html=True,
        )

        bcol1, bcol2, bcol3, bcol4 = st.columns(4)
        with bcol1:
            if st.button("▶", help="自動再生", disabled=st.session_state.running or game.is_over, use_container_width=True):
                st.session_state.running = True
                st.rerun()
        with bcol2:
            if st.button("⏸", help="停止", disabled=not st.session_state.running, use_container_width=True):
                st.session_state.running = False
                st.rerun()
        with bcol3:
            if st.button("⏭", help="1手進める", disabled=st.session_state.running or game.is_over, use_container_width=True):
                st.session_state._do_step_once = True
                st.rerun()
        with bcol4:
            if st.button("🔄", help="リセット", use_container_width=True):
                st.session_state.game = GameState()
                st.session_state.running = False
                st.session_state.error = None
                st.session_state.pop("_do_step_once", None)
                st.rerun()

        if st.session_state.error:
            st.error(st.session_state.error)

    with col_right:
        feed_placeholder = st.empty()
        feed_placeholder.markdown(render_feed(game), unsafe_allow_html=True)

        do_step_once = st.session_state.pop("_do_step_once", False)
        do_autoplay_step = st.session_state.running and not game.is_over

        if do_autoplay_step or do_step_once:
            if do_autoplay_step and game.history:
                time.sleep(1.5)
            step_one_move(feed_placeholder, game)
            st.rerun()


if __name__ == "__main__":
    main()
