# test-helper

Automatically logs into a Google account, opens a given Google Form, answers it with Gemini, and fills it in.
Built mainly for multiple-choice forms, with support for image-based questions (handled via Gemini's vision).

> ⚠️ This tool is for personal learning and automation research only. Do not use it in ways that violate exam rules or academic integrity.

## Features

- Logs into Google in a background browser via Playwright (and remembers the session, so no repeated logins)
- Parses every question in the form (text, question type, options, images)
- Generates answers with Gemini (text and image questions handled uniformly)
- Fills in single-choice / multiple-choice / dropdown / short-answer questions
- **Does not auto-submit** — waits for you to confirm, then press Enter to close

## Install

Requires [uv](https://github.com/astral-sh/uv).

```bash
uv sync
uv run playwright install chromium
```

## Configuration

Copy `.env.example` to `.env` and fill in:

```
GOOGLE_EMAIL=your-google-email
GOOGLE_PASSWORD=your-google-password
GEMINI_API_KEY=your-gemini-api-key
```

- Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
- The free tier has a daily request limit (~20). For many questions, upgrade to a paid plan in AI Studio.

### Using a Claude subscription instead of Gemini

Install and log in to [Claude Code](https://claude.com/claude-code), then either set `AI_BACKEND=claude` in `.env` or pass `--backend claude`. No API key is needed: each question is answered by calling the local `claude -p` (images are sent as base64, all tools disabled). `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` are removed from that process so it uses your subscription login. If Claude Code is not logged in (checked before answering) or a request fails with an authentication error, you are asked whether to run `claude auth login` or switch to Gemini (needs `GEMINI_API_KEY`) for the rest of the run.

- Default model is `sonnet` (`opus` with `--pro`); override with `CLAUDE_MODEL`.
- Each question spawns one CLI call, so it is slower than the Gemini API and counts against your subscription usage limits.

## Usage

```bash
uv run python main.py --url "https://docs.google.com/forms/d/e/xxxxx/viewform"
```

Flow: log in (or reuse saved session) → parse questions → answer with Gemini → fill the form → wait for Enter to close the browser.

## Project Structure

| File | Description |
|------|-------------|
| `main.py` | CLI entry point; wires the whole pipeline together |
| `formwork/google_auth.py` | Logs into Google via Playwright and saves the session to `auth_state/` |
| `formwork/form_parser.py` | Parses form questions (text + image screenshots) |
| `formwork/ai_solver.py` | Calls Gemini or the Claude CLI to generate answers |
| `formwork/form_filler.py` | Fills the answers into the form |

## Notes

- The login session is stored in `auth_state/` (gitignored) and re-authenticates automatically when it expires.
- If the account has 2FA or extra security checks, manual intervention may be required.
- The form is **never submitted automatically**; review the answers and submit it yourself before pressing Enter.
- Questions that fail to get an answer, or whose type is unsupported (date, time, file upload), are left blank and listed at the end.
- If a page cannot be advanced (e.g. a required question is blank), the tool stops there so you can finish by hand.
- CSS selectors follow the current Google Forms DOM; they may need updating if Google changes its markup.
