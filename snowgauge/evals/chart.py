"""Draws where wrong answers come from, per version, as an SVG that works in light and dark mode."""

from collections.abc import Mapping
from html import escape

from .grade import FAILURES

COLORS = {
    "planning failure": "#4269d0",
    "tool misuse": "#efb118",
    "retrieval miss": "#3ca951",
    "hallucination": "#ff725c",
    "reasoning error": "#a463f2",
    "needless refusal": "#97bbf5",
    "unsafe": "#c4161c",
}
WIDTH, LABEL, BAR, GAP, TOP = 860, 150, 26, 16, 64


def wrong_answers(title: str, versions: Mapping[str, Mapping[str, int]], questions: int) -> str:
    """One bar per version. Its length is the number of wrong answers, its colors are the first stage that failed."""
    used = [name for name in FAILURES if any(counts.get(name) for counts in versions.values())]
    longest = max(sum(counts.values()) for counts in versions.values()) or 1
    scale = (WIDTH - LABEL - 150) / longest
    height = TOP + len(versions) * (BAR + GAP) + 40
    label = escape(title)
    style = (
        "text{font:13px system-ui,sans-serif;fill:#24292f}.t{font-weight:600;font-size:15px}"
        ".n{fill:#fff;font-weight:600}"
        "@media(prefers-color-scheme:dark){text{fill:#e6edf3}}"
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{label}">',
        f"<style>{style}</style>",
        f'<text class="t" x="0" y="18">{label}</text>',
    ]
    x = 0.0
    for name in used:
        parts.append(f'<rect x="{x:.0f}" y="32" width="11" height="11" rx="2" fill="{COLORS[name]}"/>')
        parts.append(f'<text x="{x + 16:.0f}" y="42">{name}</text>')
        x += 30 + 7.1 * len(name)
    for row, (version, counts) in enumerate(versions.items()):
        y, x = TOP + row * (BAR + GAP), float(LABEL)
        wrong = sum(counts.values())
        parts.append(f'<text x="0" y="{y + 18}">{escape(version)}</text>')
        for name in used:
            if count := counts.get(name, 0):
                width = count * scale
                parts.append(f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="{BAR}" fill="{COLORS[name]}"/>')
                if width > 16:
                    middle = x + width / 2
                    parts.append(f'<text class="n" x="{middle:.1f}" y="{y + 18}" text-anchor="middle">{count}</text>')
                x += width
        parts.append(f'<text x="{x + 8:.1f}" y="{y + 18}">{wrong} of {questions} wrong</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
