from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time

from google import genai
from google.genai.errors import APIError

from .form_parser import Question

logger = logging.getLogger(__name__)

MODELS_DEFAULT = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
MODELS_PRO = ["gemini-3.1-pro-preview", "gemini-3.8-flash"]


CLAUDE_MODEL_DEFAULT = "sonnet"
CLAUDE_MODEL_PRO = "opus"
CLAUDE_TIMEOUT = 180
CLAUDE_BATCH_TIMEOUT = 300
BATCH_SIZE = 10  # 一次請求最多帶幾題
PENDING = object()  # 尚未作答的占位值
CLAUDE_SYSTEM_PROMPT = "あなたはクイズの解答者です。指示された形式で解答のみを出力してください。"
CLAUDE_AUTH_ERROR_HINTS = (
    "/login",
    "not logged in",
    "invalid api key",
    "oauth token",
    "authentication_error",
    "authentication failed",
)


class ClaudeAuthError(Exception):
    """claude 因未登入或登入失效而無法作答"""


class SolveError(Exception):
    """作答請求失敗，kind 表示原因，供呼叫端決定怎麼處理"""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}" if detail else kind)
        self.kind = kind


# 失敗原因
UNAVAILABLE = "unavailable"  # 後端無法使用（例如找不到 claude 指令）
QUOTA = "quota"  # 速率限制，重試後仍失敗；過一陣子可能恢復
EXHAUSTED = "exhausted"  # 每日額度或訂閱用量用完，短時間內不會恢復
TIMEOUT = "timeout"
TOO_LARGE = "too_large"  # 請求太大
BLOCKED = "blocked"  # 被安全過濾擋下
OTHER = "other"

BACKEND_DOWN = (UNAVAILABLE, QUOTA, EXHAUSTED)  # 後端整個不能用，本頁剩下的題目直接留空
LASTING_DOWN = (UNAVAILABLE, EXHAUSTED)  # 短時間內不會恢復，後面幾頁也不再請求
MAX_FAILURE_STREAK = 2  # 單題連續逾時／其他錯誤達此次數視為後端出問題
MAX_TIMEOUT_STREAK = 3  # 含批次在內連續逾時達此次數視為後端卡住


def solve_questions(
    questions: list[Question],
    gemini_key: str | None = None,
    *,
    pro: bool = False,
    backend: str = "gemini",
    claude_model: str | None = None,
    stopped: str | None = None,
) -> tuple[list[str | None], str, str | None]:
    """依序作答；作答失敗的題目回傳 None，由填寫端略過。

    回傳 (答案, 最後使用的後端, 後端停用原因)；Claude 登入失效時可能由使用者改選 Gemini。
    stopped 傳入前幾頁回傳的停用原因時，這一頁不再送出請求，直接全部留空。
    """
    claude_model = claude_model or (CLAUDE_MODEL_PRO if pro else CLAUDE_MODEL_DEFAULT)
    gemini_models = MODELS_PRO if pro else MODELS_DEFAULT
    client: genai.Client | None = None
    logger.info(
        "使用後端: %s, 模型: %s",
        backend,
        claude_model if backend == "claude" else gemini_models[0],
    )
    answers: list[str | None] = []
    pending: list[Question] = []

    for q in questions:
        if q.auto_answer:
            answers.append(q.auto_answer)
            logger.info(
                "題目 %d: %s... → %s (自動填入)",
                q.number,
                q.text[:40],
                q.auto_answer,
            )
        elif q.question_type == "unsupported":
            logger.warning("題目 %d: %s... 題型不支援，請手動填寫", q.number, q.text[:40])
            answers.append(None)
        else:
            answers.append(PENDING)
            pending.append(q)

    def ask(prompt: str, images: list[str], timeout: int = CLAUDE_TIMEOUT) -> str:
        """依目前後端送出一次請求；失敗時拋出 SolveError，Claude 登入失效時改選後端後重試"""
        nonlocal backend, client
        while True:
            if backend == "claude":
                try:
                    return _solve_claude(prompt, images, claude_model, timeout)
                except ClaudeAuthError:
                    backend = choose_claude_or_gemini(gemini_key)
            else:
                if client is None:
                    client = genai.Client(api_key=gemini_key)
                return _solve(client, prompt, images, gemini_models)

    # 格子題各列共用題號，批次回覆無法對應，直接單題作答
    counts: dict[int, int] = {}
    for q in pending:
        counts[q.number] = counts.get(q.number, 0) + 1
    batchable = [q for q in pending if counts[q.number] == 1]
    groups = [batchable[i : i + BATCH_SIZE] for i in range(0, len(batchable), BATCH_SIZE)]
    groups += [[q] for q in pending if counts[q.number] > 1]

    results: dict[int, str | None] = {}
    # 後端無法使用的原因；設定後剩下的題目都留空
    if stopped:
        logger.error("後端無法作答（%s），本頁題目留空", stopped)
    failure_streak = 0
    timeout_streak = 0  # 批次逾時會拆小重問，不算進 failure_streak，另外計數避免一直拆下去

    def record(q: Question, answer: str | None) -> None:
        results[id(q)] = answer
        logger.info(
            "題目 %d: %s... → %s\n----------",
            q.number,
            q.text[:40],
            answer[:60] if answer else "（無法作答）",
        )

    def note_failure(kind: str, batch: bool = False) -> None:
        """記錄失敗；後端不能用或連續失敗太多次就停止作答"""
        nonlocal stopped, failure_streak, timeout_streak
        if kind == TIMEOUT:
            timeout_streak += 1
            if timeout_streak >= MAX_TIMEOUT_STREAK:
                stopped = kind
        if kind in BACKEND_DOWN:
            stopped = kind
        elif kind == OTHER or (kind == TIMEOUT and not batch):
            # 批次逾時多半是一次帶太多題，拆小重問即可，只算進 timeout_streak
            failure_streak += 1
            if failure_streak >= MAX_FAILURE_STREAK:
                stopped = kind
        if stopped:
            logger.error("後端無法作答（%s），剩下的題目留空", stopped)

    def succeeded() -> None:
        nonlocal failure_streak, timeout_streak
        failure_streak = 0
        timeout_streak = 0

    def solve_single(q: Question) -> None:
        if stopped:
            record(q, None)
            return
        try:
            answer = ask(_build_prompt(q), [q.image_base64] if q.image_base64 else [])
        except SolveError as e:
            note_failure(e.kind)
            record(q, None)
            return
        succeeded()
        record(q, answer)

    def solve_group(qs: list[Question]) -> None:
        if stopped:
            for q in qs:
                record(q, None)
            return
        if len(qs) == 1:
            solve_single(qs[0])
            return
        prompt, images = _build_batch_prompt(qs)
        logger.info("一次詢問 %d 題...", len(qs))
        try:
            reply = ask(prompt, images, CLAUDE_BATCH_TIMEOUT)
        except SolveError as e:
            note_failure(e.kind, batch=True)
            if stopped:
                for q in qs:
                    record(q, None)
            elif e.kind in (TIMEOUT, TOO_LARGE):
                # 可能是一次帶太多題，拆成兩半再問
                logger.warning("批次請求失敗（%s），拆成兩半重問", e.kind)
                half = (len(qs) + 1) // 2
                solve_group(qs[:half])
                solve_group(qs[half:])
            else:
                # 被擋下多半只是其中一題的內容；其他錯誤則單題試試看
                logger.warning("批次請求失敗（%s），改為單題作答", e.kind)
                for q in qs:
                    solve_single(q)
            return
        succeeded()
        parsed = _parse_batch_answers(reply, qs)
        for q in qs:
            if id(q) in parsed:
                record(q, parsed[id(q)])
            else:
                logger.warning("題目 %d 沒有取得批次答案，單題重問", q.number)
                solve_single(q)

    try:
        for group in groups:
            solve_group(group)
    except KeyboardInterrupt:
        logger.warning("使用者中斷，停止作答")
        raise

    answers = [results[id(q)] if a is PENDING else a for q, a in zip(questions, answers)]

    # 只有後端整個不能用的狀態帶到下一頁；連續逾時等可能只是暫時的
    return answers, backend, stopped if stopped in LASTING_DOWN else None


def _solve(
    client: genai.Client, prompt: str, images: list[str], models: list[str]
) -> str:
    """以 Gemini 作答；依序嘗試各模型，全部失敗時拋出最後一個模型的 SolveError"""
    parts: list[dict] = [{"text": prompt}]
    for image in images:
        parts.append({"inline_data": {"mime_type": "image/png", "data": image}})
    contents = [{"parts": parts}]

    error = SolveError(OTHER)
    errors: list[SolveError] = []  # 各模型最後的錯誤
    for model in models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model, contents=contents
                )
                text = (response.text or "").strip()
                if text:
                    return text
                blocked = _gemini_block_reason(response)
                if blocked:
                    logger.error("%s 拒絕作答（%s）", model, blocked)
                    error = SolveError(BLOCKED, blocked)
                else:
                    logger.error("%s 回傳空白內容", model)
                    error = SolveError(OTHER, "空白內容")
                break
            except APIError as e:
                if e.code == 429:
                    if "perday" in str(e).lower():
                        # 每日額度用完，等幾十秒也不會恢復，直接換下一個模型
                        logger.error("%s 今日額度已用完", model)
                        error = SolveError(EXHAUSTED, str(e))
                        break
                    error = SolveError(QUOTA, str(e))
                    if attempt < 2:
                        wait = 35 * (attempt + 1)
                        logger.warning("%s 速率限制，等待 %d 秒後重試...", model, wait)
                        time.sleep(wait)
                        continue
                    logger.error("%s 速率限制，重試後仍失敗", model)
                else:
                    logger.error("%s 失敗: %s", model, e)
                    error = SolveError(_classify_error(e.code, str(e)), str(e))
                break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                logger.error("%s 失敗: %s", model, e)
                error = SolveError(_classify_error(None, str(e)), str(e))
                break
        errors.append(error)
    # 所有模型的每日額度都用完才算短時間內不會恢復
    others = [e for e in errors if e.kind != EXHAUSTED]
    raise others[-1] if others else error


def _gemini_block_reason(response) -> str | None:
    """回應被安全過濾擋下時回傳原因"""
    feedback = getattr(response, "prompt_feedback", None)
    if feedback and getattr(feedback, "block_reason", None):
        return str(feedback.block_reason)
    for candidate in getattr(response, "candidates", None) or []:
        reason = str(getattr(candidate, "finish_reason", "") or "")
        if any(k in reason for k in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII", "RECITATION")):
            return reason
    return None


def _classify_error(code: int | None, message: str) -> str:
    """依狀態碼與錯誤訊息判斷失敗原因"""
    lowered = message.lower()
    if code == 429:
        return QUOTA
    if code == 413 or any(
        k in lowered for k in ("too large", "too long", "exceeds", "payload size")
    ):
        return TOO_LARGE
    if code in (408, 504) or "timed out" in lowered or "timeout" in lowered:
        return TIMEOUT
    return OTHER


def _solve_claude(
    prompt: str, images: list[str], model: str, timeout: int = CLAUDE_TIMEOUT
) -> str:
    """透過本機 Claude Code CLI（使用訂閱登入）作答，圖片以 base64 直接送入。

    失敗時拋出 SolveError；未登入時拋出 ClaudeAuthError。
    """
    exe = shutil.which("claude")
    if not exe:
        logger.error("找不到 claude 指令，請先安裝並登入 Claude Code")
        raise SolveError(UNAVAILABLE, "找不到 claude 指令")

    content: list[dict] = [{"type": "text", "text": prompt}]
    for image in images:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image,
                },
            }
        )
    payload = json.dumps(
        {"type": "user", "message": {"role": "user", "content": content}},
        ensure_ascii=False,
    )
    cmd = [
        exe,
        "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        "--model", model,
        "--tools", "",
        "--system-prompt", CLAUDE_SYSTEM_PROMPT,
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
    ]

    env = _claude_env()

    for attempt in range(3):
        try:
            proc = subprocess.run(
                cmd,
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                cwd=tempfile.gettempdir(),
                env=env,
            )
        except subprocess.TimeoutExpired:
            # 不在這裡重試：由呼叫端決定拆小重問或放棄
            logger.error("claude 逾時 (%d 秒)", timeout)
            raise SolveError(TIMEOUT, f"{timeout} 秒") from None
        except KeyboardInterrupt:
            raise
        except Exception as e:
            logger.error("claude 執行失敗: %s", e)
            raise SolveError(OTHER, str(e)) from None

        # 失敗時錯誤訊息通常也在 stdout 最後的 result 事件裡，先解析再判斷
        result = _parse_claude_result(proc.stdout)
        text = (result.get("result") or "").strip()
        if proc.returncode == 0 and text and not result.get("is_error"):
            return text

        err = (
            text
            or "; ".join(map(str, result.get("errors") or []))
            or proc.stderr.strip()
            or proc.stdout.strip()[-300:]
            or "空白內容"
        )
        logger.error("claude 失敗 (code %d): %s", proc.returncode, err[:300])
        if _is_claude_auth_error(result, err):
            raise ClaudeAuthError(err)
        status = result.get("api_error_status")
        kind = _classify_error(int(status) if str(status).isdigit() else None, err)
        # 「limit」字樣也可能出現在請求太大的錯誤裡，已判斷出其他原因時不當成用量上限
        limited = kind == QUOTA or (
            proc.returncode != 0 and kind == OTHER and "limit" in err.lower()
        )
        if limited:
            if attempt < 2:
                wait = 60 * (attempt + 1)
                logger.warning("可能達到用量上限，等待 %d 秒後重試...", wait)
                time.sleep(wait)
                continue
            # 等了 3 分鐘仍在上限，多半是訂閱用量用完，要幾小時才恢復
            raise SolveError(EXHAUSTED, err)
        raise SolveError(kind, err)
    raise SolveError(EXHAUSTED, "重試後仍達到用量上限")


def _claude_env() -> dict[str, str]:
    """claude 會優先使用環境中的 API 金鑰計費，移除後才會走訂閱登入"""
    return {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
    }


def _claude_logged_in(exe: str) -> bool:
    """以 claude auth status 確認是否已登入，無法判斷時視為未登入"""
    try:
        proc = subprocess.run(
            [exe, "auth", "status", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            env=_claude_env(),
        )
        return bool(json.loads(proc.stdout).get("loggedIn"))
    except (subprocess.TimeoutExpired, json.JSONDecodeError, AttributeError, OSError):
        return False


def _run_claude_login(exe: str) -> bool:
    """執行互動式 claude auth login，回傳之後是否已登入"""
    try:
        subprocess.run([exe, "auth", "login"], env=_claude_env())
    except KeyboardInterrupt:
        raise
    except Exception as e:
        logger.error("claude auth login 執行失敗: %s", e)
        return False
    if _claude_logged_in(exe):
        logger.info("Claude 登入成功")
        return True
    logger.error("Claude 登入失敗")
    return False


def claude_logged_in() -> bool:
    exe = shutil.which("claude")
    return bool(exe) and _claude_logged_in(exe)


def choose_claude_or_gemini(gemini_key: str | None) -> str:
    """Claude 未登入時讓使用者選擇登入 Claude 或改用 Gemini，回傳選定的後端"""
    exe = shutil.which("claude")
    logger.warning("Claude Code 未登入或登入已失效")
    while True:
        print("  1) 登入 Claude（執行 claude auth login）")
        print("  2) 改用 Gemini" + ("" if gemini_key else "（需在 .env 設定 GEMINI_API_KEY）"))
        try:
            choice = input("請選擇 [1/2]：").strip()
        except EOFError:
            logger.error("無法讀取輸入")
            raise KeyboardInterrupt from None
        if choice == "1":
            if exe and _run_claude_login(exe):
                return "claude"
        elif choice == "2":
            if gemini_key:
                logger.info("改用 Gemini 作答")
                return "gemini"
            logger.error("未設定 GEMINI_API_KEY，無法改用 Gemini")


def _is_claude_auth_error(result: dict, err: str) -> bool:
    if str(result.get("api_error_status")) == "401":
        return True
    lowered = err.lower()
    return any(hint in lowered for hint in CLAUDE_AUTH_ERROR_HINTS)


def _parse_claude_result(stdout: str) -> dict:
    """取出 stream-json 輸出中最後一個 result 事件，找不到回傳空 dict"""
    result: dict = {}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            result = event
    return result


def _build_batch_prompt(qs: list[Question]) -> tuple[str, list[str]]:
    """把多題合成一個請求，回傳 (提示文字, 依序附上的圖片)"""
    blocks: list[str] = []
    images: list[str] = []
    image_index: dict[str, int] = {}  # 同段落的題目共用圖片，只附一次
    for q in qs:
        lines = [f"【問題 {q.number}】"]
        if q.context:
            lines.append(f"背景情報：{q.context}")
        if q.question_type == "checkbox":
            lines.append("形式：複数選択（当てはまるものをすべて、半角カンマ（,）で区切る）")
        elif q.question_type in ("radio", "dropdown"):
            lines.append("形式：単一選択（一つだけ）")
        else:
            lines.append("形式：記述（簡潔に解答のみ）")
        lines.append(f"問題：{q.text}")
        if q.question_type in ("radio", "checkbox", "dropdown"):
            lines.append("選択可能なラベル（この中から選ぶこと）：")
            lines.extend(f"  {opt}" for opt in q.options)
        if q.image_base64:
            if q.image_base64 not in image_index:
                images.append(q.image_base64)
                image_index[q.image_base64] = len(images)
            lines.append(f"（この問題の画像は添付画像の {image_index[q.image_base64]} 番目）")
        blocks.append("\n".join(lines))

    prompt = (
        "以下の複数の問題すべてに解答してください。\n"
        "選択問題は必ず「選択可能なラベル」の中から選んでそのまま出力してください。"
        "ラベルが「ア」「A」のような記号で始まる場合はその記号だけを出力し、"
        "記号が付いていない場合はそのテキストを一言一句そのまま出力してください"
        "（絶対に自分で記号を作らないこと）。\n"
        "説明・理由・言い換えは一切出力しないでください。\n"
        "出力は JSON オブジェクトのみ。キーは問題番号の文字列、値は解答の文字列とします。"
        '例：{"1": "A", "2": "ア,ウ", "3": "記述の解答"}\n\n'
        + "\n\n".join(blocks)
        + "\n\nJSON："
    )
    return prompt, images


def _parse_batch_answers(text: str | None, qs: list[Question]) -> dict[int, str]:
    """解析批次回覆，回傳 {id(題目): 答案}；解析不到的題目不在結果內"""
    if not text:
        return {}
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        logger.warning("批次回覆不是 JSON")
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        logger.warning("批次回覆 JSON 解析失敗")
        return {}
    if not isinstance(data, dict):
        return {}
    # 呼叫端只批次送出題號不重複的題目
    parsed: dict[int, str] = {}
    for q in qs:
        value = data.get(str(q.number))
        if isinstance(value, list):
            value = ",".join(str(v) for v in value)
        if value is not None and str(value).strip():
            parsed[id(q)] = str(value).strip()
    return parsed


def _build_prompt(q: Question) -> str:
    context_str = f"背景情報：{q.context}\n\n" if q.context else ""

    if q.question_type in ("radio", "checkbox", "dropdown"):
        options_str = "\n".join(f"  {opt}" for opt in q.options)
        if q.question_type == "checkbox":
            kind = "複数選択"
            pick = "当てはまるものをすべて"
            separator = "複数ある場合は半角カンマ（,）で区切ってください。\n"
        else:
            kind = "単一選択"
            pick = "一つだけ"
            separator = ""
        return (
            f"{context_str}"
            f"これは{kind}問題です。\n"
            f"解答は必ず下の「選択可能なラベル」一覧の中から{pick}そのまま選び出力してください。\n"
            f"一覧内の項目が「ア」「A」のような記号で始まる場合はその記号だけを出力してください。"
            f"記号が付いていない場合は、その項目のテキストを一言一句そのまま出力してください（絶対に自分で記号を作らないこと）。\n"
            f"説明・理由・言い換えは一切出力せず、選んだラベルまたはテキストのみを出力してください。\n"
            f"{separator}\n"
            f"問題：{q.text}\n"
            f"選択可能なラベル（この中から選ぶこと）：\n{options_str}\n\n"
            f"解答ラベル："
        )
    else:
        return (
            f"{context_str}"
            f"これは記述問題です。簡潔に解答だけを出力し、余計な説明は加えないでください。\n\n"
            f"問題：{q.text}\n\n"
            f"解答："
        )
