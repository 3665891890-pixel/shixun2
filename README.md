# Shixun2 — Harness Bench Agent (`dsh.exe`)

一个 Harness Bench 合规的自主 Agent 实现：以 Python 内置循环为默认后端（`HB_BACKEND=builtin`），对外提供 Runner 约定的 CLI 与 `<hb_result>` 输出，并可选接入官方 `deepseek-harness`（`HB_BACKEND=dsh`）。

## 目录结构

```text
shixun2/
├── dsh.exe                     # 原生 Unicode 启动器（源码见 launcher/dsh_launcher.c）
├── dsh.cmd                     # 兼容 shim（仅单行参数；Runner 请用 dsh.exe）
├── launcher/dsh_launcher.c     # 转发多行/中文参数给 python -m hb_agent.cli
├── hb_agent/
│   ├── cli.py                  # 固定 CLI 参数解析与唯一 <hb_result> 输出
│   ├── agent_core.py           # 自主工具循环、上下文提醒、最终答案
│   ├── tools.py                # 工具注册表（MCP / builtin 共用）
│   ├── web_plugins.py          # 多后端搜索与网页抓取
│   ├── browser_plugin.py       # Playwright 动态页渲染/截图
│   ├── ocr_plugin.py           # 本地 OCR（支持裁剪/局部放大）
│   ├── cipher_plugin.py        # 古典密码与字节密码求解
│   ├── table_check.py          # Markdown 表格完整性检查
│   ├── research_ledger.py      # 检索过程与来源失败记录
│   ├── governor.py             # 基于上下文的通用提醒（不强制终止）
│   ├── plugin_registry.py      # 站点插件按需加载
│   ├── plugins/                # 知乎、微博、B 站、抖音、Dove 等站点插件
│   ├── skills/                 # 按需加载的研究/图片/表格/密码技能
│   ├── mcp_web_server.py       # stdio MCP 服务
│   └── config.py / bridge.py / trace.py / prompts.py / ...
├── tests/                      # 单元与端到端测试
└── requirements.txt
```

## 核心能力

- **搜索与抓取**：支持 DeepSeek Search、Firecrawl、Tavily、BoCha、百度、搜狗、360、Bing 等后端；抓取失败时按页面状态自动降级（HTTP → 浏览器渲染 → Firecrawl/Jina/DeepSeek Fetch）。
- **多模态与图片**：提示词中的 Markdown 图片自动下载为 data URL；`ocr_image` 支持区域裁剪与放大 OCR。
- **密码题**：`cipher_solve` 覆盖 Vigenère（含 UTF-8 字节模式）、Affine、Columnar、Rail Fence、Hill 等，并自动尝试常见参数。
- **长表完整性**：`table_check` 检查行列数、空单元格、占位符与重复首列；最终答案自动复查。
- **工具异常可见**：外部失败以工具结果/上下文注入模型，由模型决定换源或继续；不设置整题强制停止或程序化改写最终答案。
- **Trace**：按 Harness Bench 规范写入 `.jsonl` 轨迹，自动脱敏临时凭据与敏感链接。

## 安装

```powershell
cd shixun2
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 可选：浏览器渲染
.venv\Scripts\playwright.exe install chromium
```

`dsh.exe` 是原生启动器；如果你在非 Windows 环境或需要重新编译：

```powershell
gcc -O2 -s -o dsh.exe launcher/dsh_launcher.c
```

启动器优先使用项目 `.venv\Scripts\python.exe`，否则回退系统 `python`。

## 环境变量

所有密钥只从环境变量读取，仓库内不包含任何 API Key：

| 变量 | 说明 |
| --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek 搜索/抓取（也可由 Runner 传入的官方 DeepSeek key 自动复用） |
| `FIRECRAWL_API_KEY` | Firecrawl 搜索/抓取 |
| `TAVILY_API_KEY` | Tavily 搜索 |
| `BOCHA_API_KEY` | 博查搜索 |
| `SERPER_API_KEY` / `BRAVE_API_KEY` | 可选搜索后端 |
| `HB_BACKEND` | `builtin`（默认）或 `dsh` |
| `HB_TRACE_DIR` | 轨迹目录，默认 `<cwd>/.hb_traces` |
| `HB_BROWSER_FETCH` | `auto` / `on` / `off` |

## 运行

```powershell
.\dsh.exe --baseurl "<OpenAI-compatible baseurl>" --key "<临时凭据>" prompt "<完整题面>"
```

Runner 调用示例：

```powershell
harness-bench run --data-id final2025-bench@v1 --rerun -- "D:\Project\shixun2\dsh.exe"
```

> 请用 `dsh.exe` 而不是 `dsh.cmd`，后者在提示词包含换行时可能被 `cmd.exe` 截断。

## 测试

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 设计约束

- 通用机制优先：不按题号或答案硬编码，站点能力通过按需插件/Skill 加载。
- LLM 自主决策：提醒只提供上下文，不强制中断模型或替模型写答案。
- 轨迹与本地状态不入库：`.browser_state/`、`.hb_traces/`、`.venv/`、`.tools/` 已由 `.gitignore` 排除。
