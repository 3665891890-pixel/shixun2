---
name: youtube-channel-stats
description: YouTube 频道播放量最高视频、频道统计与排行榜检索
when: 题目问某 YouTube 频道「视频」页播放量最高/观看最多/最热门视频属于什么领域
keywords: youtube, 油管, 频道, 播放量最高, 观看次数, 视频页, 热门视频
plugin: youtube
---

# YouTube 频道统计技能

## 直接访问常被拦截

本地直连 `youtube.com/@handle/videos` 常返回 502 或只有 JS 空壳；`socialblade.com`、
`vidiq.com` 直抓也常 read timeout。不要连续重试同一个 URL。

## 可尝试的替代来源

1. DeepSeek Search 查询 `@handle 播放量最高 视频`、`@handle top videos`、
   `site:vidiq.com <频道名>`，检索摘要里常带频道的热门视频标题/统计页链接。
2. 第三方统计页：
   - `https://vidiq.com/youtube-stats/channel/@handle/`（Top/Recent videos 列表）
   - `https://hypeauditor.com/youtube/<channel_id>/`
   - `https://socialcounts.org/youtube-channel-analytics/<channel_id>`
   - `https://playboard.co/en/channel/<channel_id>`（如可访问）
3. 用 DeepSeek Fetch（`web_fetch` 的兜底）抓取上述页面，比直连更可能成功；
   若只返回「最近 48 个上传」而不含历史最高播放视频，换 `hottest`/`top` 页或搜索
   `频道名 + 最高播放视频标题`。

## 答案纪律

- 找到播放量排序/最高视频标题后再判断领域；题目只问「涉及什么领域」时输出简短领域词，
  不要写「无法核实」除非所有来源都无结果。
- 搜索摘要已经明确给出最高播放视频的主题/标题且有合理来源时，可据此作答并在理由里注明来源；
  不要把频道整体定位当成最高播放视频的领域（例如频道是自然地理不代表最高播放是自然类）。