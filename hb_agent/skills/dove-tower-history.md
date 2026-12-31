---
name: dove-tower-history
description: Dove 教堂钟楼档案、更新日志（updates.php）与 Source 字段核查
when: 题目涉及 Dove 钟楼/教堂塔楼（dove.cccbr.org.uk/tower/...）的变更历史、更新日期或 Source
keywords: dove, cccbr, 钟楼, 教堂, 塔楼, 更新日志, updates.php, source
plugin: dove
---

# Dove 钟楼历史技能

- 先调用 `load_skill("dove-tower-history")` 启用按需插件；之后用通用 `web_fetch(url)` 打开钟楼页面即可。
- 钟楼主页只显示最近 4 条更新；插件会自动抓取 `updates.php?tower=<id>&importance=minor` 的完整公开日志，其中含更早（如 2009 年）记录与 `Source` 字段。
- 完整日志已按 `ISO 日期 | 变更 | 来源` 输出；回答日期统一转 `YYYY-MM-DD`，涉及“哪几口钟/哪条变更”时逐项列出。
- 如果插件路径失败，退回通用网页搜索 + 原文页，不要重复抓同一 URL。
