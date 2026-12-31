---
name: dynamic-list-counting
description: JS 通知列表、分页归档、日期区间计数和 XHR 数据抓取
when: 题目要求统计某网站在日期区间内的通知、文章、论文、公告数量，或列表由 JS/接口加载
keywords: 统计, 多少条, 几篇, 通知, 公告, 列表, 分页, list.htm, XHR, JSON, 日期区间
---

# 动态列表与日期计数技能

## 识别数据位置

1. **先找“共 N 条”总数字**：分页控件常有 `每页6记录总共10记录`、`共 32 条`、`共 12 页` 之类文本。若总条数与题目区间一致，直接取这个数，比逐条累加更可靠。这类文本常在页脚，DOM 抽取不到时用 `browser_fetch(ocr=true)` 或 `ocr_image` 从截图读出来。
2. 普通 HTML 列表：检查正文末尾的 `Pagination/archive links`，沿下一页遍历。
3. JS 空壳：使用 `browser_fetch`，检查 `Captured dynamic XHR/fetch data` 中的 JSON、总行数、日期和标题字段。
4. 常见 CMS 分页可尝试 `list2.htm`、`list3.htm`，但不能在连续空页后无限枚举。

## 日期区间

- 支持 `2024年8月1日至9月30日` 这类省略结束年份或结束日的表达。
- 列表通常按日期倒序；页面最早日期早于区间起点后可停止。
- 每页条目要累加并去重，不能只统计首页。
- 自动归档结果中的 `entries_in_range`、`observed_dates` 和 `stop` 是重要校验信息。

## 异常处理

- 若 `entries_in_range=0` 且 `possible_js_shell=true`，改用浏览器或查找接口，不要直接回答 0。
- 若 `entries_in_range=0` 但页面确实只有区间外的日期（例如栏目只剩 2025 年的条目），说明该区间数据可能已被清理：给出**覆盖范围**（最早/最新日期、可见条数）而不是一个裸数字。
- 若归档因 deadline、空页或无下一页停止，答案需说明统计不完整；题目只要求数字且无法补全时，给出保守结论或无法核实。
- 若目标是表格行，按日期邻近标题提取，不要只匹配 `<li>`。

## 图片型内容

`ocr_image(url=...)` 或 `browser_fetch(url, ocr=true)` 可把截图转文字（本地 RapidOCR，1-3 秒）。适用于：公告正文是图片、榜单/表格截图、分页控件只在像素里。
