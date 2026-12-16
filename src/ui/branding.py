"""Original typography-led branding & logo assets for CreditGuard AI."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
LOGOS_DIR = ROOT_DIR / "assets" / "logos"
FAVICON_PNG_PATH = LOGOS_DIR / "creditguard_favicon.png"

def _build_wordmark_paths(fg_color: str) -> str:
    return f"""
  <!-- c -->
  <path d="M 32 39 A 11 11 0 1 0 32 53" />
  <!-- r (flowing open curve) -->
  <path d="M 43 57 L 43 44 A 10 10 0 0 1 56 36" />
  <!-- e (continuous horizontal bar into rounded bowl) -->
  <path d="M 62 46 L 82 46 A 10.5 10.5 0 1 0 79 54.5" />
  <!-- d (rounded bowl + tall clean stem) -->
  <path d="M 111 18 L 111 57 M 111 45 A 11 11 0 1 0 111 47" />
  <!-- i (stem + geometric dot) -->
  <path d="M 125 36 L 125 57" />
  <circle cx="125" cy="24" r="2.8" fill="{fg_color}" stroke="none" />
  <!-- t (flowing curved base + crossbar) -->
  <path d="M 141 21 L 141 51 A 6 6 0 0 0 149 56.5 M 135 36 L 149 36" />
  <!-- g (geometric bowl + flowing descender tail) -->
  <path d="M 178 36 L 178 58 A 11 11 0 0 1 160 67.5 M 178 45 A 11 11 0 1 0 178 47" />
  <!-- u -->
  <path d="M 192 36 L 192 48 A 10 10 0 0 0 212 48 L 212 36 L 212 57" />
  <!-- a (rounded loop + terminal stem) -->
  <path d="M 243 36 L 243 57 M 243 45 A 10.5 10.5 0 1 0 243 47" />
  <!-- r -->
  <path d="M 257 57 L 257 44 A 10 10 0 0 1 270 36" />
  <!-- d -->
  <path d="M 297 18 L 297 57 M 297 45 A 11 11 0 1 0 297 47" />
"""


def _build_sparkles(fg_color: str) -> str:
    return f"""
  <path d="M 326 10 Q 327.5 22 339 23.5 Q 327.5 25 326 37 Q 324.5 25 313 23.5 Q 324.5 22 326 10 Z" fill="{fg_color}" stroke="none" />
  <path d="M 346 6 Q 346.8 11.5 352 12.2 Q 346.8 13 346 18.5 Q 345.2 13 340 12.2 Q 345.2 11.5 346 6 Z" fill="{fg_color}" stroke="none" />
"""


_WORDMARK_PATHS = _build_wordmark_paths("#FFFFFF")
_SPARKLES = _build_sparkles("#FFFFFF")


def get_primary_logo_svg(
    with_halftone: bool = False, width: int = 320, fg_color: str = "#FFFFFF"
) -> str:
    """Return the primary horizontal 'creditguard' wordmark SVG with sparkles."""
    height = int(width * 82 / 364)
    effective_fg = "#FFFFFF" if with_halftone else fg_color
    wordmark = _build_wordmark_paths(effective_fg)
    sparkles = _build_sparkles(effective_fg)
    halftone_defs = ""
    halftone_bg = ""
    if with_halftone:
        halftone_defs = """
        <defs>
          <pattern id="cgHalftone" x="0" y="0" width="12" height="12" patternUnits="userSpaceOnUse">
            <circle cx="6" cy="6" r="1.4" fill="#FFFFFF" fill-opacity="0.22" />
          </pattern>
          <radialGradient id="cgHalftoneMaskGrad" cx="50%" cy="50%" r="58%">
            <stop offset="0%" stop-color="#000000" />
            <stop offset="48%" stop-color="#444444" />
            <stop offset="85%" stop-color="#FFFFFF" />
            <stop offset="100%" stop-color="#000000" />
          </radialGradient>
          <mask id="cgHalftoneMask">
            <rect width="364" height="82" fill="url(#cgHalftoneMaskGrad)" />
          </mask>
        </defs>
        """
        halftone_bg = """
        <rect width="364" height="82" rx="14" fill="#090909" />
        <rect width="364" height="82" rx="14" fill="url(#cgHalftone)" mask="url(#cgHalftoneMask)" />
        """

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 364 82" '
        f'width="{width}" height="{height}" role="img" aria-label="creditguard AI logo">'
        f"{halftone_defs}{halftone_bg}"
        f'<g fill="none" stroke="{effective_fg}" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round">'
        f"{wordmark}{sparkles}</g></svg>"
    )


def get_secondary_logo_svg(width: int = 360) -> str:
    """Return secondary horizontal 'creditguard AI' logo with tagline."""
    height = int(width * 96 / 390)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 96" '
        f'width="{width}" height="{height}" role="img" aria-label="creditguard AI — Intelligent Fraud Detection System">'
        f'<g fill="none" stroke="#FFFFFF" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round">'
        f"{_WORDMARK_PATHS}{_SPARKLES}</g>"
        f'<text x="315" y="57" fill="#A1A1AA" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif" '
        f'font-size="18" font-weight="700" letter-spacing="0.12em">AI</text>'
        f'<text x="14" y="86" fill="#71717A" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif" '
        f'font-size="10.5" font-weight="500" letter-spacing="0.09em">INTELLIGENT FRAUD DETECTION SYSTEM</text>'
        f"</svg>"
    )


def get_compact_logo_svg(size: int = 44) -> str:
    """Return compact custom geometric 'cg' monogram + sparkle SVG."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" '
        f'width="{size}" height="{size}" role="img" aria-label="CG compact mark">'
        f'<rect width="64" height="64" rx="14" fill="#090909" stroke="#2A2A2A" stroke-width="1.5"/>'
        f'<g fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round">'
        f'  <path d="M 27 25 A 9.5 9.5 0 1 0 27 40" />'
        f'  <path d="M 46 25 L 46 43 A 9 9 0 0 1 31 50.5 M 46 32.5 A 9.5 9.5 0 1 0 46 34.5" />'
        f"</g>"
        f'<path d="M 48 9 Q 49 16 56 17 Q 49 18 48 25 Q 47 18 40 17 Q 47 16 48 9 Z" fill="#FFFFFF" />'
        f'<path d="M 56 7 Q 56.5 10.5 60 11 Q 56.5 11.5 56 15 Q 55.5 11.5 52 11 Q 55.5 10.5 56 7 Z" fill="#FFFFFF" />'
        f"</svg>"
    )


def get_sidebar_logo_svg(width: int = 178, fg_color: str = "#FFFFFF") -> str:
    """Return crisp sidebar-sized 'creditguard' wordmark SVG with sparkles."""
    return get_primary_logo_svg(with_halftone=False, width=width, fg_color=fg_color)


def get_favicon_svg(size: int = 32) -> str:
    """Return simplified original 4-point intelligence sparkle + CG arc favicon SVG."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" '
        f'width="{size}" height="{size}" role="img" aria-label="creditguard favicon">'
        f'<rect width="48" height="48" rx="11" fill="#090909" />'
        f'<path d="M 23 8 Q 25.5 21.5 39 24 Q 25.5 26.5 23 40 Q 20.5 26.5 7 24 Q 20.5 21.5 23 8 Z" fill="#FFFFFF" />'
        f'<path d="M 36 7 Q 37 12.5 42 13.5 Q 37 14.5 36 20 Q 35 14.5 30 13.5 Q 35 12.5 36 7 Z" fill="#FFFFFF" />'
        f"</svg>"
    )


def ensure_logo_assets() -> dict[str, Path]:
    """Write all 5 SVG logo variations and crisp PNG favicon into assets/logos/."""
    LOGOS_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "primary": LOGOS_DIR / "creditguard_primary.svg",
        "primary_halftone": LOGOS_DIR / "creditguard_primary_halftone.svg",
        "secondary": LOGOS_DIR / "creditguard_secondary.svg",
        "compact": LOGOS_DIR / "creditguard_compact.svg",
        "sidebar": LOGOS_DIR / "creditguard_sidebar.svg",
        "favicon_svg": LOGOS_DIR / "creditguard_favicon.svg",
    }

    files["primary"].write_text(get_primary_logo_svg(with_halftone=False, width=364), encoding="utf-8")
    files["primary_halftone"].write_text(get_primary_logo_svg(with_halftone=True, width=364), encoding="utf-8")
    files["secondary"].write_text(get_secondary_logo_svg(width=390), encoding="utf-8")
    files["compact"].write_text(get_compact_logo_svg(size=64), encoding="utf-8")
    files["sidebar"].write_text(get_sidebar_logo_svg(width=184), encoding="utf-8")
    files["favicon_svg"].write_text(get_favicon_svg(size=48), encoding="utf-8")

    # Render crisp 128x128 PNG favicon (4x supersampled for smooth anti-aliased Bezier curves)
    scale = 4
    size = 128 * scale
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(0, 0), (size - 1, size - 1)], radius=28 * scale, fill=(9, 9, 9, 255))

    def _draw_sparkle(cx: float, cy: float, r_outer: float, r_ctrl: float) -> None:
        # Four quadratic Bezier lobes forming a sharp concave 4-point sparkle
        pts: list[tuple[float, float]] = []
        tips = [
            (cx, cy - r_outer),
            (cx + r_outer, cy),
            (cx, cy + r_outer),
            (cx - r_outer, cy),
        ]
        ctrls = [
            (cx + r_ctrl, cy - r_ctrl),
            (cx + r_ctrl, cy + r_ctrl),
            (cx - r_ctrl, cy + r_ctrl),
            (cx - r_ctrl, cy - r_ctrl),
        ]
        steps = 20
        for idx in range(4):
            p0 = tips[idx]
            p1 = ctrls[idx]
            p2 = tips[(idx + 1) % 4]
            for s in range(steps):
                t = s / steps
                mt = 1.0 - t
                x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
                y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
                pts.append((x, y))
        draw.polygon(pts, fill=(255, 255, 255, 255))

    _draw_sparkle(56 * scale, 70 * scale, 42 * scale, 8.5 * scale)
    _draw_sparkle(96 * scale, 32 * scale, 18 * scale, 3.6 * scale)
    img = img.resize((128, 128), Image.Resampling.LANCZOS)
    img.save(FAVICON_PNG_PATH)
    files["favicon_png"] = FAVICON_PNG_PATH
    return files


if __name__ == "__main__":
    created = ensure_logo_assets()
    for k, p in created.items():
        print(f"Generated {k}: {p}")
