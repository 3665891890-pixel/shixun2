"""Manifest for lazily loaded site plugins.

The core tools never branch on site names: they call the generic plugin registry,
which consults this manifest, imports only the matching plugin module, and invokes
optional hooks (fetch_payload / search / rewrite_url / prefers_browser /
ranking_suffixes).  Skills can also activate a plugin explicitly through their
``plugin:`` frontmatter.
"""

PLUGINS: dict[str, dict[str, object]] = {
    "zhihu": {
        "module": "zhihu",
        "domains": ("zhihu.com",),
        "label": "知乎",
        "url_patterns": ("zhihu.com/question/", "zhihu.com/people/", "zhihu.com/search"),
        "keywords": ("知乎", "zhihu"),
        "search": True,
        "search_keywords": ("知乎", "zhihu"),
    },
    "weibo": {
        "module": "weibo",
        "domains": ("weibo.com", "weibo.cn"),
        "label": "微博",
        "url_patterns": ("weibo.com/", "weibo.cn/"),
        "keywords": ("微博", "weibo"),
    },
    "dove": {
        "module": "dove",
        "domains": ("dove.cccbr.org.uk",),
        "label": "Dove",
        "url_patterns": ("dove.cccbr.org.uk/tower/",),
        "keywords": ("dove", "cccbr", "钟楼", "bell tower"),
    },
    "youtube": {
        "module": "youtube",
        "domains": ("youtube.com",),
        "label": "YouTube",
        "url_patterns": ("youtube.com/@",),
        "keywords": ("youtube", "油管"),
    },
    "bilibili": {
        "module": "bilibili",
        "domains": ("bilibili.com",),
        "label": "B站",
        "url_patterns": ("bilibili.com/video/",),
        "keywords": ("b站", "哔哩哔哩", "bilibili", "up主"),
        "search": True,
        "search_keywords": ("b站", "哔哩哔哩", "bilibili", "up主", "视频"),
    },
    "social_media": {
        "module": "social_media",
        "domains": ("douyin.com", "xiaohongshu.com"),
        "label": "社媒",
        "url_patterns": ("douyin.com/", "xiaohongshu.com/"),
        "keywords": ("抖音", "douyin", "快手", "小红书", "xiaohongshu"),
    },
}