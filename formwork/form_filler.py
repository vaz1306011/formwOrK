from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict
from typing import Awaitable, Callable

from playwright.async_api import Page

from .form_parser import Question

logger = logging.getLogger(__name__)


async def fill_form(
    page: Page, questions: list[Question], answers: list[str | None]
) -> list[tuple[int, str]]:
    question_blocks = await page.query_selector_all('[role="listitem"]')
    q_map: dict[int, list[tuple[Question, str | None]]] = defaultdict(list)
    for q, a in zip(questions, answers):
        q_map[q.index].append((q, a))

    unfilled: list[tuple[int, str]] = []
    # 點了之後要確認的 (題目, 答案, 檢查項目)，整頁點完再一起確認
    pending: list[tuple[Question, str, list[Check]]] = []

    for i, block in enumerate(question_blocks):
        if i not in q_map:
            continue

        for q, answer in q_map[i]:
            if answer is None:
                logger.warning("題目 %d 沒有答案，略過不填", q.number)
                unfilled.append((q.number, q.text.strip()))
                continue

            logger.info("開始填寫題目 %d: %s", q.number, answer[:60])

            filled = False
            checks: list[Check] = []
            if q.question_type == "radio":
                if q.grid_row is not None:
                    filled = await _fill_grid_radio(block, q.grid_row, answer, checks)
                else:
                    filled = await _fill_radio(block, answer, checks)
            elif q.question_type == "checkbox":
                if q.grid_row is not None:
                    filled = await _fill_grid_checkbox(block, q.grid_row, answer, checks)
                else:
                    filled = await _fill_checkbox(block, answer, checks)
            elif q.question_type == "dropdown":
                filled = await _fill_dropdown(page, block, answer, checks)
            elif q.question_type in ("short_answer", "paragraph"):
                filled = await _fill_text(block, q.question_type, answer)

            if not filled:
                logger.warning("題目 %d 無法填入答案: %s", q.number, answer[:60])
                unfilled.append((q.number, q.text.strip()))
            elif checks:
                pending.append((q, answer, checks))

    for q, answer in await _confirm_clicks(pending):
        logger.warning("題目 %d 點擊後沒有選中: %s", q.number, answer[:60])
        unfilled.append((q.number, q.text.strip()))
    unfilled.sort(key=lambda item: item[0])
    return unfilled


# (元素, 屬性名稱, 預期是否為 "true")，或回傳是否已選中的 async 函式
Check = tuple | Callable[[], Awaitable[bool]]


async def _confirm_clicks(
    pending: list[tuple[Question, str, list[Check]]],
) -> list[tuple[Question, str]]:
    """確認 force 點擊真的點中，回傳最後仍沒點中的題目。

    視窗最小化時頁面更新屬性可能被拖到約 1 秒一次，逐題等會每題慢 1 秒，
    所以整頁點完後才一起等，最多等 2 秒。
    """
    remaining = pending
    for _ in range(20):
        still = []
        for item in remaining:
            for check in item[2]:
                if callable(check):
                    ok = await check()
                else:
                    el, name, expected = check
                    ok = (await el.get_attribute(name) == "true") == expected
                if not ok:
                    still.append(item)
                    break
        remaining = still
        if not remaining:
            break
        await asyncio.sleep(0.1)
    return [(q, answer) for q, answer, _ in remaining]


_PREFIX_RE = re.compile(
    r"^(?:[(（]\s*([^\s()（）])\s*[)）]|([A-Za-z0-9ァ-ヶぁ-ん])\s*[\.\)．）:：])\s*(.*)$"
)


_SEPARATOR_RE = re.compile(r"[,，、;；\n]+")


def _parse_prefix(text: str) -> re.Match | None:
    text = text.strip()
    # 「3.14」「3:1」這類數值不是「記號 + 內容」
    if re.match(r"\d\s*[\.．:：]\d", text):
        return None
    return _PREFIX_RE.match(text)


def _normalize(text: str) -> str:
    m = _parse_prefix(text)
    rest = m.group(3).strip() if m else ""
    return (rest or text).strip().lower()


def _split_prefix(text: str) -> tuple[str | None, str]:
    """把「A. 第一セクター」或「(ア)」拆成 ("a", "第一セクター") / ("ア", "")，沒有記號前綴則回傳 (None, 原文)"""
    m = _parse_prefix(text)
    if m:
        return (m.group(1) or m.group(2)).lower(), m.group(3).strip().lower()
    return None, text.strip().lower()


def _is_number(text: str) -> bool:
    return re.fullmatch(r"[\d\s.,+\-%]+", text) is not None


def _contains(haystack: str, needle: str) -> bool:
    """子字串比對，但不允許從一串數字中間切開（「110円」不包含「10円」）"""
    pattern = re.escape(needle)
    if needle[0].isdigit():
        pattern = r"(?<![\d.])" + pattern
    if needle[-1].isdigit():
        pattern += r"(?![\d.])"
    return re.search(pattern, haystack) is not None


def _find_option(labels: list[str], answer: str) -> int | None:
    """回傳最符合答案的選項索引。先比對所有選項的精確結果，最後才做模糊比對，
    有多個可能時寧可不選。"""
    raw = answer.strip().lower()
    if not raw:
        return None
    norm = _normalize(answer)

    for i, label in enumerate(labels):
        if label.strip().lower() == raw:
            return i

    texts = [_normalize(label) for label in labels]
    for i, text in enumerate(texts):
        if text in (raw, norm):
            return i

    # AI 只回答記號本身（例如「A」或「A.」），對應選項前綴
    answer_prefix, _ = _split_prefix(answer)
    for i, label in enumerate(labels):
        prefix, _ = _split_prefix(label)
        if prefix and (prefix in (raw, norm) or prefix == answer_prefix):
            return i

    # 單一字元與純數值做子字串比對太容易誤判
    if len(norm) <= 1 or _is_number(norm):
        return None
    usable = [i for i, t in enumerate(texts) if len(t) > 1 and not _is_number(t)]

    # 答案包含選項：「社会主義です」同時含「社会」「社会主義」時取較完整者
    inside = [i for i in usable if _contains(norm, texts[i])]
    inside = [
        i
        for i in inside
        if not any(texts[i] != texts[j] and texts[i] in texts[j] for j in inside)
    ]
    if inside:
        return inside[0] if len(inside) == 1 else None

    # 選項包含答案
    around = [i for i in usable if _contains(texts[i], norm)]
    return around[0] if len(around) == 1 else None


async def _labelled(block, role: str) -> tuple[list, list[str]]:
    elements, labels = [], []
    for el in await block.query_selector_all(f'[role="{role}"]'):
        label = await el.get_attribute("aria-label")
        if label:
            elements.append(el)
            labels.append(label)
    return elements, labels


async def _wait_attr(el, name: str, expected: bool, tries: int = 20) -> bool:
    """等屬性變成預期值（不用 rAF，最小化時也能等）"""
    for _ in range(tries):
        if (await el.get_attribute(name) == "true") == expected:
            return True
        await asyncio.sleep(0.1)
    return False


async def _fill_radio(block, answer: str, checks: list[Check]) -> bool:
    """點選答案；點中與否由 fill_form 整頁一起確認"""
    radios, labels = await _labelled(block, "radio")
    idx = _find_option(labels, answer)
    if idx is None:
        return False
    if await radios[idx].get_attribute("aria-checked") != "true":
        await radios[idx].click(force=True)
        checks.append((radios[idx], "aria-checked", True))
    return True


async def _fill_grid_radio(
    block, row_index: int, answer: str, checks: list[Check]
) -> bool:
    radiogroups = await block.query_selector_all('[role="radiogroup"]')
    if row_index >= len(radiogroups):
        return False
    return await _fill_radio(radiogroups[row_index], answer, checks)


async def _fill_grid_checkbox(
    block, row_index: int, answer: str, checks: list[Check]
) -> bool:
    groups = await block.query_selector_all('[role="group"]')
    if row_index >= len(groups):
        return False
    return await _fill_checkbox(groups[row_index], answer, checks)


def _select_options(labels: list[str], answer: str) -> set[int]:
    """解析複選答案，回傳要勾選的選項索引"""
    wanted: set[int] = set()
    remaining = answer
    # 選項文字本身含分隔符號時，先整段取出，避免被切開
    for i in sorted(range(len(labels)), key=lambda i: len(labels[i]), reverse=True):
        label = labels[i].strip()
        if not _SEPARATOR_RE.search(label):
            continue
        remaining, count = re.subn(
            re.escape(label), "\n", remaining, flags=re.IGNORECASE
        )
        if count:
            wanted.add(i)
    for token in _SEPARATOR_RE.split(remaining):
        idx = _find_option(labels, token)
        if idx is not None:
            wanted.add(idx)
    return wanted


async def _fill_checkbox(block, answer: str, checks: list[Check]) -> bool:
    """勾選答案；點中與否由 fill_form 整頁一起確認"""
    checkboxes, labels = await _labelled(block, "checkbox")
    wanted = _select_options(labels, answer)
    if not wanted:
        return False
    for i, cb in enumerate(checkboxes):
        is_checked = await cb.get_attribute("aria-checked") == "true"
        if (i in wanted) != is_checked:
            await cb.click(force=True)
            checks.append((cb, "aria-checked", i in wanted))
    return True


async def _fill_dropdown(page: Page, block, answer: str, checks: list[Check]) -> bool:
    """選取答案；選中與否由 fill_form 整頁一起確認（最小化時屬性更新會慢約 1 秒）"""
    listbox = await block.query_selector('[role="listbox"]')
    if not listbox:
        return False
    await listbox.click(force=True)
    await page.wait_for_timeout(500)
    # 其他下拉題的選項也在 DOM 裡但不可見，只取目前展開的這組
    options = [
        opt
        for opt in await page.query_selector_all('[role="option"]')
        if await opt.is_visible()
    ]
    texts = [(await opt.inner_text()).strip() for opt in options]
    idx = _find_option(texts, answer)
    if idx is None:
        await page.keyboard.press("Escape")
        await _wait_popup_closed(page, listbox)
        return False
    target = options[idx]
    target_value = await target.get_attribute("data-value")
    await target.click(force=True)
    # 後面的 force 點擊不檢查遮擋，選單沒收合會點到選單裡的選項，一定要等它關掉
    await _wait_popup_closed(page, listbox)
    checks.append(
        lambda: _dropdown_selected(listbox, target, target_value, texts[idx])
    )
    return True


async def _dropdown_selected(listbox, target, target_value: str | None, text: str) -> bool:
    """確認下拉選單目前選中的是目標選項"""
    selected = await listbox.query_selector('[role="option"][aria-selected="true"]')
    if selected:
        value = await selected.get_attribute("data-value")
        if target_value and value is not None:
            if value == target_value:
                return True
        elif (await selected.inner_text()).strip() == text:
            return True
    return await target.get_attribute("aria-selected") == "true"


async def _wait_popup_closed(page: Page, listbox) -> None:
    """等展開的下拉選單收合，最多等 0.5 秒（跟原本固定等待一樣），沒收合就按 Escape 關掉。

    視窗最小化時不會畫面更新，收合動畫可能一直停著，不能無上限地等或多等幾輪。
    """
    if not await _wait_attr(listbox, "aria-expanded", False, tries=5):
        await page.keyboard.press("Escape")


async def _fill_text(block, q_type: str, answer: str) -> bool:
    if q_type == "paragraph":
        inp = await block.query_selector("textarea")
    else:
        inp = await block.query_selector('input[type="text"]')
    if inp:
        await inp.fill(answer)
        return True
    return False


# 「記録する」(ja)、record (en)、記錄/紀錄 (zh)
_RECORD_EMAIL_RE = re.compile(r"(記録|記錄|紀錄|record)", re.IGNORECASE)


async def check_record_email(page: Page) -> bool:
    """勾選 Google 表單「記錄電子郵件地址」的方框。

    這個方框的文字不一定放在 aria-label，所以改從只包含它的外層區塊取文字，
    只要含有 email 地址和「記錄」字樣就視為目標。回傳是否有勾選到。"""
    found = False
    for cb in await page.query_selector_all('[role="checkbox"]'):
        text = await cb.evaluate(
            """el => {
                // 往上找只包含這一個方框的最外層區塊，避免讀到其他題目的文字
                let box = el;
                for (let i = 0; i < 4; i++) {
                    const up = box.parentElement;
                    if (!up || up.querySelectorAll('[role="checkbox"]').length > 1) break;
                    box = up;
                }
                return [el.getAttribute('aria-label'), box.innerText]
                    .filter(Boolean).join(' ');
            }"""
        )
        if "@" not in text or not _RECORD_EMAIL_RE.search(text):
            continue
        found = True
        if await cb.get_attribute("aria-checked") != "true":
            await cb.click(force=True)
        if await _wait_attr(cb, "aria-checked", True):
            logger.info("已勾選記錄電子郵件")
        else:
            logger.warning("記錄電子郵件的方框勾選失敗")
    return found
