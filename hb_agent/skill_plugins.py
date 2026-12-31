"""Progressive-disclosure skill loader.

Site-specific and task-specific playbooks live as small Markdown files under
``hb_agent/skills/``.  The model first sees only their names/descriptions through
the ``list_skills``/``load_skill`` tools and loads the full body on demand.  This
keeps the base system prompt short and avoids baking every site rule into it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


SKILL_DIR = Path(__file__).resolve().parent / "skills"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    when: str
    keywords: tuple[str, ...]
    body: str
    path: Path
    plugins: tuple[str, ...] = ()

    def summary(self) -> dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "when": self.when,
        }


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    block = text[3:end].strip()
    body = text[end + 4 :].lstrip("\n-")
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta, body.strip()


@lru_cache(maxsize=1)
def load_all_skills() -> tuple[Skill, ...]:
    skills: list[Skill] = []
    if not SKILL_DIR.is_dir():
        return tuple()
    for path in sorted(SKILL_DIR.glob("*.md")):
        raw = path.read_text(encoding="utf-8", errors="replace")
        meta, body = _parse_frontmatter(raw)
        name = meta.get("name") or path.stem
        description = meta.get("description") or ""
        when = meta.get("when") or description
        keywords_raw = meta.get("keywords", "")
        keywords = tuple(
            item.strip().lower()
            for item in re.split(r"[,，;；|]", keywords_raw)
            if item.strip()
        )
        plugins_raw = meta.get("plugin") or meta.get("plugins") or ""
        plugins = tuple(
            item.strip().lower()
            for item in re.split(r"[,，;；|]", plugins_raw)
            if item.strip()
        )
        skills.append(
            Skill(
                name=name,
                description=description,
                when=when,
                keywords=keywords,
                body=body,
                path=path,
                plugins=plugins,
            )
        )
    return tuple(skills)


def list_skills() -> list[dict[str, str]]:
    return [skill.summary() for skill in load_all_skills()]


def _score(skill: Skill, query: str) -> int:
    q = (query or "").lower().strip()
    if not q:
        return 0
    score = 0
    if skill.name.lower() in q:
        score += 10
    for keyword in skill.keywords:
        if keyword and keyword.lower() in q:
            score += 3
    for token in re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", q):
        token_l = token.lower()
        if token_l in skill.description.lower() or token_l in skill.when.lower():
            score += 1
    return score


def resolve_skill(query_or_name: str = "") -> Skill | None:
    """Resolve a skill by exact name, filename, keyword, or task description."""
    skills = load_all_skills()
    if not skills:
        return None
    key = (query_or_name or "").strip()
    if not key:
        return None
    normalized = key.lower().removesuffix(".md")
    for skill in skills:
        if normalized in {skill.name.lower(), skill.path.stem.lower()}:
            return skill
    ranked = sorted(
        ((_score(skill, key), skill) for skill in skills),
        key=lambda item: item[0],
        reverse=True,
    )
    best_score, best = ranked[0]
    return best if best_score > 0 else None


def load_skill(query_or_name: str = "") -> str:
    """Load one skill by exact name, filename, keyword, or task description."""
    skills = load_all_skills()
    if not skills:
        return "No skills are installed."
    key = (query_or_name or "").strip()
    if not key:
        return format_skill_index()
    skill = resolve_skill(key)
    if skill is None:
        names = ", ".join(s.name for s in skills)
        return f"No skill matched '{key[:80]}'. Available skills: {names}."
    return format_skill_body(skill)


def format_skill_index() -> str:
    lines = ["Available skills (call load_skill with a name before using site-specific steps):"]
    for skill in load_all_skills():
        lines.append(f"- {skill.name}: {skill.when or skill.description}")
    return "\n".join(lines)


def format_skill_body(skill: Skill) -> str:
    header = f"# Skill: {skill.name}"
    if skill.when:
        header += f"\n\nWhen to use: {skill.when}"
    body = skill.body
    if skill.plugins:
        body += "\n\n## 按需插件\n\n"
        body += "本技能已按需启用插件: " + ", ".join(skill.plugins) + "。"
        body += "继续使用通用的 web_search / web_fetch / browser_fetch 即可；"
        body += "匹配的站点会走已加载的轻量插件，不匹配时自动回退通用抓取。"
    return f"{header}\n\n{body}"


def skill_names_description() -> str:
    skills = load_all_skills()
    if not skills:
        return "Load a task-specific skill. No skills are currently installed."
    items = "; ".join(f"{s.name} ({s.when or s.description})" for s in skills)
    return (
        "Load a concise playbook for the current scenario. Pass an exact skill name "
        f"or a short task description. Available: {items}"
    )


def list_skills_tool_schema() -> dict[str, Any]:
    return {
        "name": "list_skills",
        "description": "List available on-demand skills and when each should be loaded.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    }


def load_skill_tool_schema() -> dict[str, Any]:
    return {
        "name": "load_skill",
        "description": skill_names_description(),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Skill name, filename, or short description of the current task.",
                }
            },
            "required": ["name"],
        },
    }


def handle_skill_tool(name: str, args: dict[str, Any]) -> str | None:
    """Handle MCP/builtin skill calls; return None for unrelated tool names."""
    if name in {"list_skills", "mcp__web__list_skills"}:
        return format_skill_index()
    if name in {"load_skill", "mcp__web__load_skill"}:
        query = str(args.get("name", ""))
        skill = resolve_skill(query)
        if skill is not None and skill.plugins:
            from . import plugin_registry

            plugin_registry.activate_global(skill.plugins)
        return format_skill_body(skill) if skill is not None else load_skill(query)
    return None
