import argparse
import asyncio
import logging
import os
import shutil
import sys

from dotenv import load_dotenv
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page

logger = logging.getLogger("formwork")

import re

from formwork.ai_solver import choose_claude_or_gemini, claude_logged_in, solve_questions
from formwork.form_filler import check_record_email, fill_form
from formwork.form_parser import parse_form
from formwork.google_auth import STATE_FILE, login_google

NAME_PATTERN = re.compile(
    r"(名前|氏名|姓名|なまえ|(?<![a-z])name(?![a-z]))", re.IGNORECASE
)
# 單獨的「番号」只認整個欄位名稱（例如「番号」「7桁の番号」），避免誤認「電話番号」
NUMBER_PATTERN = re.compile(
    r"(出席番[号號]|[学學]籍番[号號]|[学學]生番[号號]|[学學][号號]"
    r"|student\s*(number|id)|^\s*(\d+\s*[桁位]の?)?番[号號])",
    re.IGNORECASE,
)
# Google 表單「記錄電子郵件」的單一勾選框，題目通常只寫「メール」「Email」
EMAIL_PATTERN = re.compile(
    r"(メール|e-?mail|電子郵件|電子信箱|信箱)", re.IGNORECASE
)
# 姓名/學號欄位通常是短標籤（例如「7桁出席番号」），題目本身較長時
# 即使含有相同關鍵字（例如「...の名前として適切なものを答えなさい」）
# 也不應被誤判為姓名/學號欄位
AUTO_ANSWER_MAX_LEN = 20


def _is_record_email(q) -> bool:
    return (
        q.question_type == "checkbox"
        and q.grid_row is None
        and len(q.options) <= 1
        and len(q.text.strip()) <= AUTO_ANSWER_MAX_LEN
        and EMAIL_PATTERN.search(q.text) is not None
    )

BACKENDS = ("gemini", "claude")
NEXT_LABELS = ("次へ", "Next", "下一頁", "下一步", "繼續")


async def _page_signature(page: Page) -> str:
    """用來判斷是否真的換頁：Google 表單的頁面歷程與各標題文字"""
    return await page.evaluate(
        """() => JSON.stringify([
            document.querySelector('input[name="pageHistory"]')?.value,
            [...document.querySelectorAll('[role="heading"]')].map(h => h.textContent),
        ])"""
    )


async def go_to_next_page(page: Page) -> bool:
    """點擊「下一頁」。沒有下一頁，或點了之後仍停在原頁時回傳 False"""
    for btn in await page.query_selector_all('div[role="button"] span'):
        if (await btn.inner_text()).strip() not in NEXT_LABELS:
            continue
        before = await _page_signature(page)
        parent = await btn.evaluate_handle("el => el.closest('[role=\"button\"]')")
        await parent.click(force=True)
        for _ in range(20):
            await page.wait_for_timeout(500)
            try:
                if await _page_signature(page) != before:
                    await page.wait_for_load_state("networkidle")
                    return True
            except PlaywrightError:
                pass  # 頁面正在跳轉，稍後再檢查
        logger.warning("無法前往下一頁（可能有必填題未填寫），請在瀏覽器中手動處理")
        return False
    return False


async def run(
    form_url: str,
    email: str,
    password: str,
    gemini_key: str | None,
    *,
    pro: bool = False,
    backend: str = "gemini",
    claude_model: str | None = None,
    student_name: str = "",
    student_number: str = "",
):
    p, browser, context = await login_google(email, password)

    try:
        page = await context.new_page()
        page_num = 1
        total_questions = 0
        number_offset = 0
        all_unfilled: list[tuple[int, str]] = []
        stopped: str | None = None  # 後端停用原因，前一頁停用後後面幾頁不再請求

        while True:
            questions = await parse_form(page, form_url if page_num == 1 else None)

            if await check_record_email(page):
                # 方框已直接勾好，不用再交給 AI
                questions = [q for q in questions if not _is_record_email(q)]

            if not questions:
                # 說明頁沒有題目，仍要繼續往下一頁
                logger.warning(
                    "第 %d 頁沒有解析到任何題目%s",
                    page_num,
                    "，請檢查表單 URL" if page_num == 1 else "",
                )
                if not await go_to_next_page(page):
                    break
                page_num += 1
                continue

            for q in questions:
                text = q.text.replace("\n", " ").strip()
                is_short_label = len(text) <= AUTO_ANSWER_MAX_LEN
                if student_number and is_short_label and NUMBER_PATTERN.search(text):
                    # 先比對學號關鍵字，避免「出席番号」被誤判成姓名相關題目
                    q.auto_answer = student_number
                    logger.info("自動填入學號：%s = %s", text, student_number)
                elif student_name and is_short_label and NAME_PATTERN.search(text):
                    q.auto_answer = student_name
                    logger.info("自動填入姓名：%s = %s", text, student_name)

            answers, backend, stopped = solve_questions(
                questions,
                gemini_key,
                pro=pro,
                backend=backend,
                claude_model=claude_model,
                stopped=stopped,
            )
            page_unfilled = await fill_form(page, questions, answers)
            all_unfilled.extend(
                (number_offset + idx, text) for idx, text in page_unfilled
            )
            total_questions += len(questions)
            number_offset += max(q.number for q in questions)

            if not await go_to_next_page(page):
                break
            page_num += 1
            logger.info("前往第 %d 頁", page_num)

        filled_count = total_questions - len(all_unfilled)
        logger.info("作答完成度：%d/%d", filled_count, total_questions)
        if all_unfilled:
            logger.warning("以下題目未成功填寫：")
            for num, text in all_unfilled:
                logger.warning("  題號 %d: %s", num, text)

        input("填寫完成，按 Enter 關閉瀏覽器...")
    finally:
        try:
            await context.storage_state(path=str(STATE_FILE))
        except PlaywrightError as e:
            # 瀏覽器已被關閉時存不了，不能蓋掉原本的錯誤
            logger.warning("登入狀態儲存失敗: %s", e)
        await browser.close()
        await p.stop()


def main():
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)s: %(message)s", datefmt="%H:%M:%S"
        )
    )
    logging.getLogger("formwork").setLevel(logging.INFO)
    logging.getLogger("formwork").addHandler(handler)
    load_dotenv()

    parser = argparse.ArgumentParser(description="Google 表單自動填寫工具")
    parser.add_argument("--url", help="Google 表單 URL")
    parser.add_argument("-p", "--pro", help="使用專業版功能", action="store_true")
    parser.add_argument(
        "-b",
        "--backend",
        choices=BACKENDS,
        help="AI 後端（預設讀取 .env 的 AI_BACKEND，否則為 gemini）",
    )
    args = parser.parse_args()
    if not args.url:
        args.url = input("請輸入 Google 表單 URL：")

    email = os.getenv("GOOGLE_EMAIL")
    password = os.getenv("GOOGLE_PASSWORD")
    gemini_key = os.getenv("GEMINI_API_KEY")
    student_name = os.getenv("STUDENT_NAME", "")
    student_number = os.getenv("STUDENT_NUMBER", "")

    if not email or not password:
        logger.error("請在 .env 中設定 GOOGLE_EMAIL 和 GOOGLE_PASSWORD")
        sys.exit(1)
    backend = (args.backend or os.getenv("AI_BACKEND") or "gemini").strip().lower()
    if backend not in BACKENDS:
        logger.error("AI_BACKEND 只能是 %s，目前為 %r", " 或 ".join(BACKENDS), backend)
        sys.exit(1)
    claude_model = os.getenv("CLAUDE_MODEL") or None
    if backend == "gemini" and not gemini_key:
        logger.error("請在 .env 中設定 GEMINI_API_KEY")
        sys.exit(1)
    if backend == "claude" and not shutil.which("claude"):
        logger.error("找不到 claude 指令，請先安裝並登入 Claude Code")
        sys.exit(1)
    try:
        if backend == "claude" and not claude_logged_in():
            backend = choose_claude_or_gemini(gemini_key)
    except KeyboardInterrupt:
        logger.warning("已中斷，結束程式")
        sys.exit(130)

    try:
        asyncio.run(
            run(
                args.url,
                email,
                password,
                gemini_key,
                pro=args.pro,
                backend=backend,
                claude_model=claude_model,
                student_name=student_name,
                student_number=student_number,
            )
        )
    except KeyboardInterrupt:
        logger.warning("已中斷，結束程式")
        sys.exit(130)


if __name__ == "__main__":
    main()
