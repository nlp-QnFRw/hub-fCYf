"""为网页搜索补全相对时间，并识别可以直接计算的春节倒计时。"""

import re
from datetime import date

from lunardate import LunarDate

_SPRING_FESTIVAL_COUNTDOWN = re.compile(
    r"(?:距离|距|离|到)?(?P<year>下一个|下一次|今年|明年|[0-9]{4}年)?"
    r"(?:春节|过年)(?:还(?:有|剩)(?:多少天|几天|多久)|倒计时)(?:了)?"
)
_RELATIVE_DATE = re.compile(r"最近|还(?:有|剩)(?:多少天|几天|多久)")
_SEARCH_OPERATOR = re.compile(r'(?:^|\s)(?:-\S|(?:site|lang|after|before):)|["“”《》]')


def rewrite_web_query(question: str, today: date) -> tuple[str, date | None]:
    """返回网页搜索词，以及识别到的春节公历日期。"""
    if _SEARCH_OPERATOR.search(question):
        return question, None

    normalized = "".join(question.split()).rstrip("？?。！!")
    countdown = _SPRING_FESTIVAL_COUNTDOWN.fullmatch(normalized)
    if countdown:
        festival = _spring_festival_date(countdown["year"], today)
        if festival is not None:
            return f"{festival.year}年 春节 农历正月初一 公历日期", festival

    query = question.replace("今年", f"{today.year}年").replace("明年", f"{today.year + 1}年")
    if _RELATIVE_DATE.search(query):
        query = f"{query.rstrip()} 截至 {today.isoformat()}"
    return query, None


def _spring_festival_date(year_text: str | None, today: date) -> date | None:
    try:
        if year_text == "今年":
            return LunarDate(today.year, 1, 1).to_solar_date()
        if year_text == "明年":
            return LunarDate(today.year + 1, 1, 1).to_solar_date()
        if year_text is not None and year_text.endswith("年"):
            return LunarDate(int(year_text[:-1]), 1, 1).to_solar_date()

        festival = LunarDate(today.year, 1, 1).to_solar_date()
        if festival < today or (festival == today and year_text is not None):
            festival = LunarDate(today.year + 1, 1, 1).to_solar_date()
        return festival
    except ValueError:
        # 超出农历库的支持范围时，仍可使用网页搜索。
        return None


def spring_festival_answer(festival: date, today: date) -> str:
    days = (festival - today).days
    festival_text = f"{festival.year}年春节是{festival.month}月{festival.day}日"
    if days > 0:
        return f"{festival_text}，距离今天还有 {days} 天。"
    if days < 0:
        return f"{festival_text}，距今天已过去 {-days} 天。"
    return f"{festival_text}，今天就是春节。"
