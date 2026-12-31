---
name: image-inspection
description: 图片、截图与附件的视觉内容识别、物体计数和像素/颜色/形状分析（OCR 无文字时的通用读图流程）
when: 题目含图片/截图/附件，要求数出数量、辨认颜色或形状、读取图中信息，或 OCR 未识别到文字时
keywords: 图片, 图像, 截图, 附件, 数出, 数一数, 数量, 计数, 骰子, 点数, 颜色, 像素, 形状, 识别
---

# 图片内容检查技能

## 先选对读图方式

1. 消息已内联图片、或模型能直接看到图片时，先直接观察图片内容作答；OCR 只负责“认字”，不能把物体/圆点数出来。
2. 图中确实有需要读取的文字（报表截图、榜单、发票、公告）才用 `ocr_image(url=...|path=...)`。
3. **问图片某个角落/局部文字**：直接用 `ocr_image(url=..., crop="top-right")`（也支持 top-left / bottom-right / bottom-left / top / bottom / left / right / center，或 `bbox=[x0,y0,x1,y1]`，0-1 比例或像素）；工具会裁剪并放大后再 OCR。整图 OCR 没识别到角落小字时，不要放弃，先用 crop/bbox 重试。
4. 若 `ocr_image` 返回“未识别到文字”，立刻停用 OCR：不要重复 OCR，也不要对图片 URL 调 `browser_fetch`（那是渲染网页的，遇到直接图片会白等到超时）。
5. 需要程序辅助时统一用 `python_exec`：一次脚本完成下载、读取、分析，避免分多轮调试路径；同题共享工作目录，保存相对文件名即可。

## 页面 403 / 图片找不到时

- 网页 403 不要用 `python_exec` 访问 `r.jina.ai` 等第三方 reader（容易再超时/502）；先试已配置的 `browser_fetch`（Playwright）或站点公开接口。
- WordPress 站点可试 `/wp-json/wp/v2/posts?slug=...&_fields=content,link` 和 `/wp-json/wp/v2/media?search=关键词&_fields=id,source_url,title` 找正文图片 URL；拿到 URL 后直接 `ocr_image(url=..., crop="top-right")`。
- 仍拿不到图就用 archive.org 快照或搜索图片标题；不要只凭记忆猜图片角落文字。

## 程序读图流程

- 先打印 `size`、`mode`、主要背景色；用与背景色的差值阈值提取前景。
- 用 `PIL` + `numpy`（环境也有 `cv2`）做连通域/轮廓分割：统计区域数量、面积、中心和包围盒，过滤小噪点。
- 颜色不同的多个物体先按色相/主色聚类，再逐类计数；不要把相邻或重叠物体合成一个区域。
- 对带点数/圆点的物体（如骰子）：先按颜色和轮廓把每个物体分开，再在每个物体内部找亮色圆点连通域，按面积/圆度过滤后计数；记录每个物体的点数并求和。
- 输出前自检：区域数量是否合理、每个区域面积是否接近、点数是否超过单个物体最大点数；可疑时打印各区域的中心/面积帮助复核。

## 结论纪律

- 能下载且可分析时，用脚本结果或直接视觉观察给出数字，不要以“OCR 没文字”为由拒答。
- 只有图片无法访问/分辨率过低/内容被遮挡时才说明限制。
- 不要对同一个图片 URL 反复调用 `ocr_image`、`browser_fetch`、`python_exec` 做同一件事。

## 附件

- 题面中的 Markdown 图片链接可以直接作为 `url` 传给 `ocr_image` 或 `python_exec` 下载。
- 题面只给“附件 N”时，用 `download_attachment(index=N-1)` 取本地文件后再用 `python_exec` 或 `ocr_image(path=...)` 处理。