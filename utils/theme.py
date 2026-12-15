"""Look and feel: lagoon theme, header, animated KPI cards, Plotly styling, findings cards."""
import base64
import html as _html
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# --- palette ---------------------------------------------------------------------------------
BG = "#06191C"          # page
SURFACE = "#0C2A2F"     # cards
SURFACE_2 = "#123840"   # raised / hover
LINE = "rgba(94,205,190,0.20)"
TEAL = "#2CC3B0"        # primary accent, visits and volume
AMBER = "#F5B04A"       # highlights, ratings
CORAL = "#FF7A59"       # warnings, low ratings
SKY = "#7FB5FF"
ORCHID = "#C792EA"
LEAF = "#8BD17C"
TEXT = "#F2EBDD"
MUTED = "#8FB3B0"

COLORWAY = [TEAL, AMBER, CORAL, SKY, ORCHID, LEAF, "#F27BAE", "#E8D5A5"]
MODE_COLORS = {"Couples": TEAL, "Family": AMBER, "Friends": SKY, "Solo": ORCHID, "Business": CORAL}
AREA_COLORS = {"Bali": TEAL, "Malang and Bromo": AMBER, "Yogyakarta": CORAL}

COLOR_SCALES = {
    "Lagoon": [[0, "#0C2A2F"], [0.3, "#116466"], [0.6, "#2CC3B0"], [0.85, "#B7F0D8"], [1, "#F2EBDD"]],
    "Sunrise": [[0, "#1B1033"], [0.35, "#7B2CBF"], [0.65, "#FF7A59"], [1, "#FFE29A"]],
    "Viridis": "Viridis",
    "Plasma": "Plasma",
    "Teal to amber": [[0, "#12263F"], [0.4, "#0E7C86"], [0.7, "#2CC3B0"], [1, "#F5B04A"]],
}
RATING_SCALE = [[0, "#FF7A59"], [0.5, "#E8D5A5"], [1, "#2CC3B0"]]

# --- icons (Lucide, stroke style) ------------------------------------------------------------
_ICONS = {
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
    "calendar": '<path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/><path d="M3 10h18"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
    "trophy": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
    "repeat": '<path d="m17 2 4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/><path d="m7 22-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>',
    "pie": '<path d="M21.21 15.89A10 10 0 1 1 8 2.83"/><path d="M22 12A10 10 0 0 0 12 2v10z"/>',
    "trend": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
}


def icon_svg(name, size=22, color="currentColor"):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')


def _b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


# --- global CSS --------------------------------------------------------------------------------
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Figtree', system-ui, sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -0.005em; color: {TEXT}; }}
.stApp {{ background: radial-gradient(1100px 520px at 90% -12%, rgba(44,195,176,0.20), transparent 62%), radial-gradient(800px 400px at -10% 110%, rgba(245,176,74,0.07), transparent 60%), {BG}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {LINE}; }}
section[data-testid="stSidebar"] label {{ color: {MUTED}; font-size: 0.8rem; }}
div[data-baseweb="select"] > div {{ background: {SURFACE_2}; border-color: {LINE}; transition: border-color .2s ease, box-shadow .2s ease; }}
div[data-baseweb="select"] > div:hover {{ border-color: {TEAL}; box-shadow: 0 0 0 3px rgba(44,195,176,0.15); }}
div[data-testid="stPlotlyChart"] {{ border-radius: 16px; }}
.tx-hero {{ display:flex; align-items:center; gap:14px; margin-bottom: 0.5rem; flex-wrap: wrap; }}
.tx-hero .mark {{ width:42px; height:42px; border-radius:12px; display:grid; place-items:center; background:{SURFACE_2}; border:1px solid {LINE}; }}
.tx-hero .tag {{ color:{TEAL}; font-weight:600; letter-spacing:.01em; }}
.tx-title {{ font-family:'Fraunces',serif; font-size: 2.15rem; font-weight:600; color:{TEXT}; margin: 0.2rem 0 0.15rem 0; line-height:1.15; }}
.tx-sub {{ color:{MUTED}; margin-bottom: 1.1rem; max-width: 920px; font-size: 1.02rem; line-height:1.5; }}
.tx-chip {{ display:inline-block; padding: 3px 12px; border-radius: 999px; background: rgba(44,195,176,0.12); color:{TEAL}; font-size:.8rem; font-weight:600; margin-right:8px; border:1px solid {LINE}; }}
.tx-section {{ font-family:'Fraunces',serif; font-size:1.3rem; font-weight:600; color:{TEXT}; margin: 1.7rem 0 .15rem 0; }}
.tx-caption {{ color:{MUTED}; font-size:.9rem; margin-bottom:.6rem; max-width: 900px; }}
.tx-note {{ background: rgba(245,176,74,0.08); border:1px solid rgba(245,176,74,0.35); color:#FFE3B3; padding:.65rem .9rem; border-radius:12px; font-size:.9rem; margin: .4rem 0 .8rem 0; }}
.tx-takeaway {{ background: rgba(44,195,176,0.07); border-left:3px solid {TEAL}; color:#DDEFEA; padding:.7rem 1rem; border-radius:0 12px 12px 0; font-size:.93rem; margin:.5rem 0 1rem 0; }}
.tx-takeaway b {{ color:#fff; }}
.tx-panel {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:16px; padding: 1rem 1.1rem; }}
.tx-result {{ background: linear-gradient(160deg, {SURFACE_2}, {SURFACE}); border:1px solid {LINE}; border-radius:18px; padding:1.2rem 1.4rem; }}
.tx-result .big {{ font-family:'Fraunces',serif; font-size:2.6rem; font-weight:600; color:{TEXT}; line-height:1.1; }}
.tx-result .lab {{ color:{MUTED}; font-size:.85rem; }}
.tx-result .conf {{ color:{AMBER}; font-weight:600; }}
/* cards */
.tx-card {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:16px; padding:1.05rem 1.2rem; height:100%; margin-bottom: 1rem; transition: border-color .25s ease; }}
.tx-card:hover {{ border-color: {TEAL}; }}
.tx-card .kicker {{ font-size:.74rem; font-weight:700; letter-spacing:.06em; color:{AMBER}; }}
.tx-card h4 {{ margin:.25rem 0 .45rem 0; font-size:1.08rem; }}
.tx-card p {{ color:#D3E3DF; font-size:.93rem; line-height:1.55; margin:0 0 .6rem 0; }}
.tx-card .ev {{ border-top:1px solid {LINE}; padding-top:.55rem; color:{MUTED}; font-size:.83rem; }}
.tx-card .ev b {{ color:{TEXT}; }}
.tag-data {{ color:{TEAL} !important; }} .tag-reason {{ color:{AMBER} !important; }} .tag-gap {{ color:{CORAL} !important; }}
.tx-limits {{ background: linear-gradient(180deg, rgba(245,176,74,0.08), rgba(245,176,74,0.02)); border:1px solid rgba(245,176,74,0.38); border-radius:16px; padding:1.1rem 1.3rem; }}
.tx-limits h4 {{ color:{AMBER}; margin-top:0; }}
.tx-limits li {{ color:#EDE6D6; margin-bottom:.5rem; line-height:1.5; font-size:.93rem; }}
.tx-limits li b {{ color:#fff; }}
/* recommendation rows */
.tx-rec {{ display:flex; gap:14px; align-items:flex-start; background:{SURFACE}; border:1px solid {LINE}; border-radius:14px; padding:.8rem 1rem; margin-bottom:.6rem; transition: border-color .25s ease; }}
.tx-rec:hover {{ border-color:{TEAL}; }}
.tx-rec .rank {{ font-family:'Fraunces',serif; font-size:1.6rem; font-weight:600; color:{TEAL}; width:34px; text-align:center; }}
.tx-rec .name {{ font-weight:600; color:{TEXT}; font-size:1.02rem; }}
.tx-rec .meta {{ color:{MUTED}; font-size:.83rem; margin:.1rem 0 .3rem 0; }}
.tx-rec .why {{ color:#D3E3DF; font-size:.88rem; }}
.tx-rec .rate {{ margin-left:auto; text-align:right; min-width:92px; }}
.tx-rec .rate b {{ font-family:'Fraunces',serif; font-size:1.3rem; color:{AMBER}; }}
.tx-rec .rate span {{ display:block; color:{MUTED}; font-size:.72rem; }}
@media (prefers-reduced-motion: reduce) {{ .tx-card, .tx-rec {{ transition:none; }} }}
</style>
"""


def setup():
    """Call once per run, after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title, subtitle, chips=(), show_mark=True):
    mark = ""
    if show_mark:
        mark = (f'<div class="tx-hero"><div class="mark">{icon_svg("compass", 22, TEAL)}</div>'
                f'<span class="tag">Tourism Experience Analytics &nbsp;|&nbsp; Indonesia</span></div>')
    chip_html = "".join(f'<span class="tx-chip">{_html.escape(c)}</span>' for c in chips)
    st.markdown(f'{mark}<div class="tx-title">{_html.escape(title)}</div>'
                f'<div class="tx-sub">{_html.escape(subtitle)}</div><div>{chip_html}</div>', unsafe_allow_html=True)


def section(title, caption=""):
    st.markdown(f'<div class="tx-section">{_html.escape(title)}</div>'
                + (f'<div class="tx-caption">{_html.escape(caption)}</div>' if caption else ""), unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="tx-note">{_html.escape(text)}</div>', unsafe_allow_html=True)


def takeaway(text_html):
    """Short plain-language reading of the chart above. text_html may contain <b>."""
    st.markdown(f'<div class="tx-takeaway">{text_html}</div>', unsafe_allow_html=True)


# --- animated KPI cards (rendered in an iframe so the count-up script can run) ------------------
def kpi_row(items, height=138):
    """items: list of dicts with keys icon, label, prefix, value (float), decimals, suffix, delta (optional str),
    delta_good (bool, optional), accent (hex, optional), hint (optional)."""
    cards = []
    for i, k in enumerate(items):
        accent = k.get("accent", TEAL)
        delta = ""
        if k.get("delta"):
            cls = "up" if k.get("delta_good", True) else "down"
            delta = f'<div class="delta {cls}">{_html.escape(k["delta"])}</div>'
        hint = f'<div class="hint">{_html.escape(k["hint"])}</div>' if k.get("hint") else ""
        cards.append(
            f'<div class="card" style="--accent:{accent};animation-delay:{i * 70}ms">'
            f'<div class="ico">{icon_svg(k["icon"], 22, accent)}</div>'
            f'<div class="body"><div class="lab">{_html.escape(k["label"])}</div>'
            f'<div class="val"><span class="pre">{_html.escape(k.get("prefix", ""))}</span>'
            f'<span class="num" data-v="{k["value"]}" data-d="{k.get("decimals", 0)}">0</span>'
            f'<span class="suf">{_html.escape(k.get("suffix", ""))}</span></div>{delta}{hint}</div></div>')
    doc = f"""
<html><head><style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');
*{{box-sizing:border-box}} html,body{{margin:0;background:transparent;font-family:'Figtree',system-ui,sans-serif;color:{TEXT}}}
.row{{display:flex;gap:14px;overflow-x:auto;padding:4px 2px 10px 2px}}
.card{{flex:1 0 190px;min-width:190px;background:linear-gradient(160deg,{SURFACE_2},{SURFACE});border:1px solid {LINE};border-radius:16px;
  padding:14px 16px;display:flex;gap:12px;align-items:flex-start;opacity:0;transform:translateY(8px);animation:in .6s ease forwards;position:relative;overflow:hidden}}
.card:before{{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--accent)}}
.ico{{flex:0 0 40px;height:40px;border-radius:12px;display:grid;place-items:center;background:rgba(255,255,255,0.05);border:1px solid {LINE}}}
.lab{{font-size:12px;color:{MUTED};margin-bottom:4px;font-weight:500}}
.val{{font-family:'Fraunces',serif;font-weight:700;font-size:24px;line-height:1.15;white-space:nowrap}}
.pre,.suf{{font-size:15px;color:#D6E6E2;font-weight:600}} .suf{{margin-left:4px}}
.delta{{font-size:12px;font-weight:600;margin-top:5px}} .up{{color:{TEAL}}} .down{{color:{CORAL}}}
.hint{{font-size:11px;color:{MUTED};margin-top:3px}}
@keyframes in{{to{{opacity:1;transform:none}}}}
@media (prefers-reduced-motion: reduce){{.card{{animation:none;opacity:1;transform:none}}}}
</style></head><body><div class="row">{''.join(cards)}</div>
<script>
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
function fmt(v,d){{ return v.toLocaleString('en-IN',{{minimumFractionDigits:d,maximumFractionDigits:d}}); }}
document.querySelectorAll('.num').forEach((el,i)=>{{
  const end=parseFloat(el.dataset.v), d=parseInt(el.dataset.d||'0');
  if(reduce||!isFinite(end)){{ el.textContent=isFinite(end)?fmt(end,d):'n/a'; return; }}
  const dur=1100, t0=performance.now()+i*70;
  function step(t){{ const p=Math.min(Math.max((t-t0)/dur,0),1), e=1-Math.pow(1-p,3); el.textContent=fmt(end*e,d); if(p<1) requestAnimationFrame(step); }}
  requestAnimationFrame(step);
}});
</script></body></html>"""
    if hasattr(st, "iframe"):
        st.iframe(doc, height=height)
    else:  # older Streamlit versions
        components.html(doc, height=height, scrolling=False)


# --- Plotly styling ------------------------------------------------------------------------------
def style_fig(fig, height=420, legend=True, margin=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Figtree, sans-serif", color="#D6E6E2", size=13),
        colorway=COLORWAY,
        margin=margin or dict(l=10, r=10, t=30, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.3, x=0) if legend else None,
        showlegend=legend,
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=TEAL, font=dict(color=TEXT)),
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor="rgba(94,205,190,0.10)", zerolinecolor="rgba(94,205,190,0.22)", linecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor="rgba(94,205,190,0.10)", zerolinecolor="rgba(94,205,190,0.22)", linecolor=LINE, automargin=True)
    return fig


def html_card(kicker, title, body, evidence="", tag_class=""):
    ev = f'<div class="ev">{evidence}</div>' if evidence else ""
    return (f'<div class="tx-card"><div class="kicker {tag_class}">{_html.escape(kicker)}</div><h4>{_html.escape(title)}</h4>'
            f'<p>{body}</p>{ev}</div>')


def rec_row(rank, name, meta, why, rating):
    return (f'<div class="tx-rec"><div class="rank">{rank}</div><div><div class="name">{_html.escape(name)}</div>'
            f'<div class="meta">{_html.escape(meta)}</div><div class="why">{why}</div></div>'
            f'<div class="rate"><b>{rating:.1f}</b><span>expected rating</span></div></div>')


def plot(fig, key, **kw):
    """Draw a Plotly figure with the app's defaults (no toolbar, no Streamlit theme override)."""
    return st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, **kw)
