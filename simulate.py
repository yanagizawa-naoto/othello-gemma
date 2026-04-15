"""Run N parallel Quick vs Thinker matches and tally winners.

Usage: uv run python simulate.py [N]   (default N=100)
"""
from __future__ import annotations
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
import httpx
from dotenv import load_dotenv

from othello import (
    GameState, BLACK, WHITE, coord_to_notation, notation_to_coord, board_to_ascii,
)
from agent import (
    QUICK_SYSTEM, THINKER_SYSTEM, QUICK_SCHEMA, THINKER_SCHEMA,
)

load_dotenv()

BASE_URL = os.environ["GEMMA_BASE_URL"].rstrip("/")
API_KEY = os.environ["GEMMA_API_KEY"]
MODEL = os.environ["GEMMA_MODEL"]

CFG = {
    "quick": {
        "system": QUICK_SYSTEM, "schema": QUICK_SCHEMA, "schema_name": "quick_move",
        "max_tokens": 400, "temperature": 0.7,
    },
    "thinker": {
        "system": THINKER_SYSTEM, "schema": THINKER_SCHEMA, "schema_name": "thinker_move",
        "max_tokens": 2000, "temperature": 0.4,
    },
}


def build_user_msg(board, my_color, legal_moves):
    color_str = "黒(B)" if my_color == BLACK else "白(W)"
    legal_list = sorted(coord_to_notation(r, c) for (r, c) in legal_moves)
    return (
        f"あなたは {color_str} の手番です。\n\n"
        f"現在の盤面:\n{board_to_ascii(board)}\n\n"
        f"合法手: {', '.join(legal_list)}\n\n"
        f"この中から1つ選んで、指定 JSON フォーマットで答えてください。"
    )


def extract_attempted(text: str) -> str:
    try:
        return str(json.loads(text).get("move", ""))
    except json.JSONDecodeError:
        m = re.search(r"\b[A-Ha-h][1-8]\b", text)
        return m.group(0).upper() if m else "(parse-failed)"


async def call_model(client, style, board, my_color, legal_moves, stats, max_retries=2):
    cfg = CFG[style]
    user_msg = build_user_msg(board, my_color, legal_moves)
    messages = [
        {"role": "system", "content": cfg["system"]},
        {"role": "user", "content": user_msg},
    ]
    legal_list = sorted(coord_to_notation(r, c) for (r, c) in legal_moves)

    last_text = ""
    for attempt in range(max_retries + 1):
        payload = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": cfg["max_tokens"],
            "temperature": cfg["temperature"],
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": cfg["schema_name"], "schema": cfg["schema"]},
            },
        }
        t0 = time.monotonic()
        resp = await client.post(f"{BASE_URL}/chat/completions", json=payload)
        latency = time.monotonic() - t0
        stats["latency_sum"] += latency
        stats["latency_count"] += 1
        if resp.status_code != 200:
            stats["http_errors"] += 1
            stats[f"http_{resp.status_code}"] = stats.get(f"http_{resp.status_code}", 0) + 1
            raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
        text = resp.json()["choices"][0]["message"]["content"] or ""
        last_text = text
        stats["calls"] += 1

        try:
            obj = json.loads(text)
            move_str = obj.get("move", "")
        except json.JSONDecodeError:
            move_str = ""
        coord = notation_to_coord(move_str) if move_str else None
        if coord and coord in legal_moves:
            if attempt > 0:
                stats["retries"] += attempt
            return coord, attempt, False

        attempted = extract_attempted(text)
        messages.append({"role": "assistant", "content": text})
        messages.append({
            "role": "user",
            "content": (
                f"あなたが選んだ手 {attempted!r} は合法手ではありません。"
                f"合法な手は次のいずれかだけです: {', '.join(legal_list)}。"
                f"必ずこの中から1つだけ選び、同じ JSON フォーマットで再度回答してください。"
            ),
        })

    # All retries failed → fallback to first legal
    stats["fallbacks"] += 1
    stats["retries"] += max_retries
    return sorted(legal_moves.keys())[0], max_retries, True


async def play_game(game_id, client, stats, results):
    g = GameState()
    move_count = 0
    try:
        while not g.is_over and move_count < 80:  # safety cap
            legal = g.current_valid_moves()
            if not legal:
                g.pass_turn()
                move_count += 1
                continue
            style = "quick" if g.turn == BLACK else "thinker"
            coord, retries, fb = await call_model(client, style, g.board, g.turn, legal, stats)
            g.play(*coord)
            move_count += 1
        winner = g.winner()
        results[game_id] = {"winner": winner, "moves": move_count, "error": None}
    except Exception as e:
        stats["game_errors"] += 1
        results[game_id] = {"winner": None, "moves": move_count, "error": f"{type(e).__name__}: {e}"}


async def monitor(stats, results, n_games, start_t):
    """Print progress every 10 seconds until all games done."""
    while True:
        await asyncio.sleep(10)
        done = sum(1 for v in results.values() if v is not None)
        elapsed = time.time() - start_t
        avg_latency = stats["latency_sum"] / stats["latency_count"] if stats["latency_count"] else 0
        rate = stats["calls"] / elapsed if elapsed > 0 else 0
        winners = Counter(v["winner"] for v in results.values() if v is not None)
        print(
            f"[{elapsed:5.0f}s] games={done}/{n_games} | "
            f"calls={stats['calls']} ({rate:.1f}/s, avg={avg_latency:.1f}s) | "
            f"retries={stats['retries']} fb={stats['fallbacks']} | "
            f"http_err={stats['http_errors']} game_err={stats['game_errors']} | "
            f"current: Q={winners.get(BLACK,0)} T={winners.get(WHITE,0)} D={winners.get(0,0)}",
            flush=True,
        )
        if done >= n_games:
            return


async def main(n_games: int = 100):
    timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=300.0)
    limits = httpx.Limits(max_connections=n_games + 20, max_keepalive_connections=n_games + 20)
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    stats = {
        "calls": 0, "retries": 0, "fallbacks": 0,
        "http_errors": 0, "game_errors": 0,
        "latency_sum": 0.0, "latency_count": 0,
    }
    results: dict[int, dict | None] = {i: None for i in range(n_games)}

    print(f"=== Starting {n_games} parallel games ===", flush=True)
    print(f"Endpoint: {BASE_URL}", flush=True)
    print(f"Model: {MODEL}", flush=True)
    start_t = time.time()

    async with httpx.AsyncClient(timeout=timeout, limits=limits, headers=headers, http2=False) as client:
        game_tasks = [asyncio.create_task(play_game(i, client, stats, results)) for i in range(n_games)]
        mon_task = asyncio.create_task(monitor(stats, results, n_games, start_t))
        await asyncio.gather(*game_tasks)
        mon_task.cancel()

    elapsed = time.time() - start_t
    winners = Counter()
    moves_by_winner = {BLACK: [], WHITE: [], 0: []}
    errors = []
    for r in results.values():
        if r["error"]:
            errors.append(r["error"])
            winners["error"] += 1
        else:
            w = r["winner"]
            winners[w] += 1
            if w in moves_by_winner:
                moves_by_winner[w].append(r["moves"])

    print()
    print("=" * 60)
    print(f"=== FINAL RESULTS ({n_games} games, {elapsed:.0f}s) ===")
    print("=" * 60)
    print(f"  ● Quick    wins: {winners.get(BLACK, 0)}")
    print(f"  ○ Thinker  wins: {winners.get(WHITE, 0)}")
    print(f"  🤝 Draws        : {winners.get(0, 0)}")
    print(f"  ⚠️ Errors       : {winners.get('error', 0)}")
    print()
    print(f"Total API calls : {stats['calls']}")
    print(f"Avg latency     : {stats['latency_sum']/max(stats['latency_count'],1):.2f}s")
    print(f"Throughput      : {stats['calls']/elapsed:.1f} calls/s")
    print(f"Retries         : {stats['retries']}")
    print(f"Fallbacks       : {stats['fallbacks']}")
    print(f"HTTP errors     : {stats['http_errors']}")
    print(f"Game errors     : {stats['game_errors']}")
    if errors:
        print()
        print("Sample errors:")
        for e in errors[:5]:
            print(f"  - {e}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    asyncio.run(main(n))
