import json
import unittest

from hb_agent.governor import (
    SearchFetchGovernor,
    date_coverage_gap,
    evidence_dates,
    is_date_range_count_question,
    question_date_range,
    analyze_messages,
)

TOOLS = {"mcp__web__search", "mcp__web__fetch", "mcp__web__browser_fetch"}

QUESTION = (
    "进入华南理工大学计算机科学与工程学院官方网站，统计该学院在 2024 年 8 月 1 日"
    "至 2024 年 9 月 30 日期间，共发布了多少条本科生通知？只答数字。"
)

# 线上栏目实际内容：只剩 2025-04 的条目（2024 年数据已被清理）。
LISTING_2025 = "\n".join(
    f"2025-04-{day:02d} 关于本科生转专业及竞赛报名的通知（第{i}条），"
    "请相关同学按时提交材料并关注学院后续安排。"
    for i, day in enumerate([29, 29, 21, 21, 21, 16, 16, 16], start=1)
)

# 假设抓到了覆盖区间的内容。
LISTING_IN_RANGE = LISTING_2025 + "\n2024-09-12 2024年秋季学期本科生选课通知\n"


def tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        ],
    }


def response_text(content: str) -> dict:
    return {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ]
    }


def base_messages(body: str) -> list[dict]:
    return [
        {"role": "user", "content": QUESTION},
        tool_call("s1", "mcp__web__search", {"query": "华南理工大学 计算机学院 本科生通知"}),
        {
            "role": "tool",
            "tool_call_id": "s1",
            "content": (
                "1. 本科生通知\nURL: https://www2.scut.edu.cn/cs/bkstz/list.htm\n摘要：学院通知列表\n"
                "2. 通知公告\nURL: https://www2.scut.edu.cn/cs/tzgg/list.htm\n摘要：通知公告\n"
            ),
        },
        tool_call("f1", "mcp__web__fetch", {"url": "https://www2.scut.edu.cn/cs/bkstz/list.htm"}),
        {
            "role": "tool",
            "tool_call_id": "f1",
            "content": "URL: https://www2.scut.edu.cn/cs/bkstz/list.htm\n" + body,
        },
    ]


class DateRangeHelpersTest(unittest.TestCase):
    def test_parses_explicit_window(self):
        self.assertEqual(question_date_range(QUESTION), ("2024-08-01", "2024-09-30"))

    def test_ignores_questions_without_window(self):
        self.assertIsNone(question_date_range("知乎大 V「法途萤光」获赞最高的回答涉及什么领域？"))

    def test_count_intent_required(self):
        no_count = "该学院在 2024 年 8 月 1 日至 2024 年 9 月 30 日期间发布了哪些通知？"
        self.assertFalse(is_date_range_count_question(no_count))
        self.assertTrue(is_date_range_count_question(QUESTION))

    def test_evidence_dates_normalizes_separators(self):
        text = "2024-09-12 通知；2024年8月3日 通知；2025/04/21 通知"
        self.assertEqual(
            evidence_dates(text), ["2024-08-03", "2024-09-12", "2025-04-21"]
        )

    def test_gap_detected_when_all_rows_outside_window(self):
        analysis = analyze_messages(base_messages(LISTING_2025))
        gap, detail = date_coverage_gap(analysis)
        self.assertTrue(gap)
        self.assertIn("2025-04-16", detail)

    def test_no_gap_when_row_inside_window(self):
        analysis = analyze_messages(base_messages(LISTING_IN_RANGE))
        gap, _ = date_coverage_gap(analysis)
        self.assertFalse(gap)


class DateRangeGuardTest(unittest.TestCase):
    def test_bare_number_is_redirected_to_another_source(self):
        messages = base_messages(LISTING_2025)
        resp = response_text("0")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(len(notes), 1)
        message = resp["choices"][0]["message"]
        self.assertEqual(message["content"], "")
        self.assertEqual(len(message["tool_calls"]), 1)
        self.assertIn("区间计数题", notes[0])

    def test_exhausted_attempts_disclose_coverage_instead_of_number(self):
        governor = SearchFetchGovernor()
        messages = base_messages(LISTING_2025)
        for _ in range(governor.max_range_overrides):
            resp = response_text("32")
            governor.process_response(messages, resp, available_tool_names=TOOLS)
            message = resp["choices"][0]["message"]
            self.assertTrue(message.get("tool_calls"), "应继续换源")
            # 模拟工具调用被记录后模型再次作答
            chosen = message["tool_calls"][0]
            messages.append(message)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": chosen["id"],
                    "content": "URL: https://www2.scut.edu.cn/cs/bkstz/list2.htm\n" + LISTING_2025,
                }
            )

        final_resp = response_text("32")
        governor.process_response(messages, final_resp, available_tool_names=TOOLS)
        final_message = final_resp["choices"][0]["message"]
        self.assertEqual(final_message["tool_calls"], [])
        content = final_message["content"]
        self.assertIn("2024-08-01", content)
        self.assertIn("2024-09-30", content)
        self.assertIn("只覆盖", content)
        self.assertEqual(governor.forced_abstentions, 1)

    def test_in_range_evidence_passes_through(self):
        messages = base_messages(LISTING_IN_RANGE)
        resp = response_text("1")
        notes = SearchFetchGovernor().process_response(
            messages, resp, available_tool_names=TOOLS
        )
        self.assertEqual(notes, [])
        self.assertEqual(resp["choices"][0]["message"]["content"], "1")


if __name__ == "__main__":
    unittest.main()
