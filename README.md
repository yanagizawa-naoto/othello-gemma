# Othello: Gemma vs Gemma

Two Gemma-backed agents, differentiated only by prompting, playing Othello (Reversi) against each other.
Includes a real-time LINE-style Streamlit viewer and a parallel tournament runner.

## Players

Both players hit the **same underlying Gemma model**. The only difference is the system prompt:

| Player | Color | Style | Prompt |
|---|---|---|---|
| **Quick** | ● Black (先手) | Intuitive / immediate | No chain-of-thought. Just outputs `{intent, move}`. |
| **Thinker** | ○ White (後手) | Deliberate / CoT | Considers corners, edges, mobility, endgame stones. Outputs `{thinking, summary, move}`. |

Moves are emitted as a JSON object matching a strict JSON schema (via vLLM's `response_format`), so the
`move` field is guaranteed to match `^[A-H][1-8]$`. Illegal-move retries are built in (up to 2 retries
with the illegal choice fed back to the model), with a fallback to the first legal move.

## Results: 100-game tournament

| Outcome | Count | Share |
|---|---|---|
| ○ **Thinker wins** | **50** | **50.5%** (of 99 valid) |
| ● Quick wins | 44 | 44.4% |
| 🤝 Draws | 5 | 5.1% |
| ⚠ Errors | 1 | — |

**Thinker edged out Quick by 6 wins.** The CoT prompt helps modestly in Othello — the concrete
heuristics (corners, mobility) are ones Gemma can apply with some success, and the short game length
(~60 plies) doesn't exhaust the model's planning capacity.

### Performance

- Total API calls: 6,044
- Avg latency: 12.44 s
- Wall-clock time: ~14.5 min at 100-way parallelism
- Retries: 69 (1.1% of calls recovered a legal move after being fed back an illegal one)
- Fallbacks: 6 (all 2 retries exhausted)
- HTTP errors: 1 (a single 502 killed one game)

## Quick start

```bash
git clone https://github.com/yanagizawa-naoto/othello-gemma
cd othello-gemma
cp .env.example .env
# edit .env with your endpoint details
uv sync
uv run streamlit run app.py   # interactive viewer
uv run python simulate.py 100 # headless 100-game tournament
```

### Required environment variables

See `.env.example`:

- `GEMMA_API_KEY`
- `GEMMA_BASE_URL` (must be an OpenAI-compatible endpoint)
- `GEMMA_MODEL`

## Files

| File | Purpose |
|---|---|
| `othello.py` | Pure game logic (board, legal moves, flips, ASCII rendering) |
| `agent.py` | Quick / Thinker players with JSON-schema-constrained output + retry loop |
| `app.py` | Streamlit UI (LINE-style chat bubbles, board display, autoplay) |
| `simulate.py` | Async parallel tournament runner with monitoring |

## License

MIT
