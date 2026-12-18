"""Design system: CSS + small reusable HTML components.

All user-supplied strings are passed through html.escape before being placed
into HTML. Colours follow the project palette:
primary #173B63, secondary #3478B8, background #F5F7FA, cards #FFFFFF,
text #1E293B, muted #64748B.
"""
from __future__ import annotations

from html import escape

import streamlit as st

from utils.helpers import class_ru, quality_ru

CSS = """
<style>
:root{
  --primary:#173B63; --secondary:#3478B8; --bg:#F5F7FA; --card:#FFFFFF;
  --text:#1E293B; --muted:#64748B; --border:#DCE3EC; --soft:#EEF3F9;
  --ok:#1F7A4D; --ok-bg:#E8F5EE; --warn:#9A6212; --warn-bg:#FDF4E3;
  --bad:#B42318; --bad-bg:#FDECEA; --pn:#9F2D20; --pn-bg:#FBEDEA; --nm:#1F6B4A; --nm-bg:#E7F4EE;
}
.block-container{padding-top:2.2rem; padding-bottom:3rem; max-width:1240px;}
h1,h2,h3{color:var(--primary); letter-spacing:-0.01em;}

/* Hide Streamlit chrome with English text */
[data-testid="stStatusWidget"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="InputInstructions"], [data-testid="stElementToolbar"]{display:none !important;}
[data-testid="stHeader"]{background:transparent;}

/* Page header */
.ps-eyebrow{font-size:.78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; color:var(--secondary); margin-bottom:.25rem;}
.ps-title{font-size:1.85rem; font-weight:700; color:var(--primary); line-height:1.2; margin:0 0 .35rem 0;}
.ps-sub{color:var(--muted); font-size:1rem; max-width:860px; margin-bottom:1.3rem;}

/* Cards */
.ps-card{background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1.1rem 1.25rem;
  box-shadow:0 1px 2px rgba(23,59,99,.05); margin-bottom:.9rem;}
.ps-card h4{margin:0 0 .6rem 0; font-size:1rem; color:var(--primary);}
.ps-stat{background:var(--card); border:1px solid var(--border); border-radius:12px; padding:1rem 1.15rem;
  box-shadow:0 1px 2px rgba(23,59,99,.05); height:100%;}
.ps-stat .lbl{font-size:.8rem; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.04em;}
.ps-stat .val{font-size:1.9rem; font-weight:700; color:var(--primary); line-height:1.25; margin-top:.2rem;}
.ps-stat .hint{font-size:.82rem; color:var(--muted);}
.ps-stat.accent{border-left:4px solid var(--secondary);}

/* Hero */
.ps-hero{background:var(--primary); color:#fff; border-radius:16px; padding:2rem 2.2rem; margin-bottom:1rem;}
.ps-hero .ps-eyebrow{color:#9CC4EC;}
.ps-hero h1{color:#fff; font-size:2rem; margin:.1rem 0 .6rem 0;}
.ps-hero p{color:#D5E2F0; max-width:760px; font-size:1.02rem; margin:0;}
.ps-hero ul{color:#D5E2F0; margin:.8rem 0 0 1.1rem; padding:0; font-size:.95rem;}

/* Badges */
.ps-badge{display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.78rem; font-weight:600; border:1px solid transparent; white-space:nowrap;}
.ps-badge.pn{background:var(--pn-bg); color:var(--pn); border-color:#F2C9C2;}
.ps-badge.nm{background:var(--nm-bg); color:var(--nm); border-color:#BFE3D0;}
.ps-badge.good{background:var(--ok-bg); color:var(--ok);}
.ps-badge.acceptable{background:var(--warn-bg); color:var(--warn);}
.ps-badge.poor{background:var(--bad-bg); color:var(--bad);}
.ps-badge.neutral{background:var(--soft); color:var(--primary);}

/* Result panel */
.ps-result{border-radius:14px; padding:1.3rem 1.4rem; border:1px solid var(--border); background:var(--card);}
.ps-result .k{font-size:.8rem; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; font-weight:600;}
.ps-result .cls{font-size:2.1rem; font-weight:700; line-height:1.15; margin:.15rem 0 .2rem 0;}
.ps-result.pn{border-left:6px solid var(--pn);} .ps-result.pn .cls{color:var(--pn);}
.ps-result.nm{border-left:6px solid var(--nm);} .ps-result.nm .cls{color:var(--nm);}

/* Score bar with threshold marker */
.ps-scale{position:relative; height:12px; border-radius:6px; margin:.5rem 0 .25rem 0;
  background:linear-gradient(90deg, #CFE8DC 0%, #CFE8DC 50%, #F4D3CD 50%, #F4D3CD 100%);}
.ps-scale .mark{position:absolute; top:-5px; width:4px; height:22px; border-radius:2px; background:var(--primary);}
.ps-scale .thr{position:absolute; top:-3px; left:50%; width:1px; height:18px; background:var(--muted);}
.ps-scale-lbl{display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted);}

/* Quality checks */
.ps-check{display:flex; gap:.7rem; padding:.55rem 0; border-bottom:1px solid #EEF2F6;}
.ps-check:last-child{border-bottom:none;}
.ps-dot{flex:0 0 10px; height:10px; border-radius:50%; margin-top:.42rem;}
.ps-dot.ok{background:var(--ok);} .ps-dot.warn{background:#D99A29;} .ps-dot.fail{background:var(--bad);}
.ps-check .t{font-weight:600; color:var(--text); font-size:.92rem;}
.ps-check .v{color:var(--muted); font-size:.85rem; margin-left:.35rem;}
.ps-check .m{color:var(--muted); font-size:.84rem;}

/* Steps */
.ps-steps{display:flex; gap:.5rem; margin:.2rem 0 1.2rem 0; flex-wrap:wrap;}
.ps-step{flex:1 1 150px; border:1px solid var(--border); background:var(--card); border-radius:10px; padding:.55rem .8rem; font-size:.86rem; color:var(--muted);}
.ps-step b{display:block; color:var(--muted); font-size:.72rem; letter-spacing:.06em; text-transform:uppercase;}
.ps-step.done{border-color:#BFD6EE; background:#F2F7FC; color:var(--primary);}
.ps-step.active{border-color:var(--secondary); box-shadow:inset 0 -3px 0 var(--secondary); color:var(--primary); font-weight:600;}

/* Notes */
.ps-note{border:1px solid #C9DBEE; background:#F2F7FC; color:#24476E; border-radius:10px; padding:.8rem 1rem; font-size:.9rem; margin:.4rem 0 .9rem 0;}
.ps-note.warn{border-color:#F0D9A8; background:#FDF7EA; color:#7A4E0E;}
.ps-disclaimer{border:1px solid #C9DBEE; border-left:4px solid var(--primary); background:#fff; border-radius:10px; padding:.9rem 1.1rem; font-size:.88rem; color:#334155;}

/* Key-value list */
.ps-kv{display:grid; grid-template-columns:minmax(120px,42%) 1fr; gap:.35rem .8rem; font-size:.9rem;}
.ps-kv .k{color:var(--muted);} .ps-kv .v{color:var(--text); font-weight:600; word-break:break-word;}

/* Colour scale for Grad-CAM */
.ps-cbar{height:10px; border-radius:5px; background:linear-gradient(90deg,#30123B,#4686FB,#1AE4B6,#A2FC3C,#FABA39,#E4460A,#7A0403);}

/* Gallery */
.ps-gname{font-size:.82rem; font-weight:600; color:var(--text); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-top:.35rem;}
.ps-gmeta{font-size:.76rem; color:var(--muted);}
[data-testid="stImage"] img{border-radius:8px;}

/* File uploader — Russian labels over Streamlit's built-in English text */
[data-testid="stFileUploaderDropzone"]{min-height:210px; border:2px dashed #A9C3E0; background:#F7FAFD; border-radius:14px; align-items:center; justify-content:center;}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span,
[data-testid="stFileUploaderDropzoneInstructions"] > div > small{display:none;}
[data-testid="stFileUploaderDropzoneInstructions"] > div::before{content:"Перетащите рентгеновский снимок сюда"; display:block; font-weight:600; color:var(--primary); font-size:1rem;}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after{content:"JPG, JPEG или PNG · до 15 МБ"; display:block; color:var(--muted); font-size:.85rem; margin-top:.2rem;}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p{font-size:0 !important;}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after{content:"Выбрать файл"; font-size:.92rem;}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderDeleteBtn"]{display:none;}

/* Sidebar: let long Russian page names wrap instead of being cut off */
[data-testid="stSidebarNavLink"] .stMarkdownEllipsis, [data-testid="stSidebarNavLink"] p{white-space:normal !important; overflow:visible !important; text-overflow:clip !important; line-height:1.3;}
[data-testid="stSidebarNavLink"]{height:auto; min-height:2rem; padding-top:.3rem; padding-bottom:.3rem;}
[data-testid="stSidebar"] .ps-side-note{font-size:.76rem; color:#A9BED6; line-height:1.45; border-top:1px solid #2A5786; padding-top:.8rem; margin-top:.6rem;}

@media (max-width: 768px){
  .ps-title{font-size:1.45rem;} .ps-hero{padding:1.3rem;} .ps-hero h1{font-size:1.5rem;}
  .ps-result .cls{font-size:1.6rem;} .ps-kv{grid-template-columns:1fr;}
}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def md(html: str) -> None:
    """Render trusted HTML built by this module."""
    st.markdown(html, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    eb = f'<div class="ps-eyebrow">{escape(eyebrow)}</div>' if eyebrow else ""
    sub = f'<div class="ps-sub">{escape(subtitle)}</div>' if subtitle else ""
    md(f'{eb}<div class="ps-title">{escape(title)}</div>{sub}')


def stat_card(label: str, value, hint: str = "", accent: bool = False) -> None:
    cls = "ps-stat accent" if accent else "ps-stat"
    h = f'<div class="hint">{escape(hint)}</div>' if hint else ""
    md(f'<div class="{cls}"><div class="lbl">{escape(label)}</div><div class="val">{escape(str(value))}</div>{h}</div>')


def class_badge(cls: str) -> str:
    kind = "pn" if cls == "PNEUMONIA" else "nm"
    return f'<span class="ps-badge {kind}">{escape(class_ru(cls))}</span>'


def quality_badge(level: str) -> str:
    return f'<span class="ps-badge {escape(level)}">{escape(quality_ru(level))}</span>'


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="ps-badge {kind}">{escape(text)}</span>'


def kv_list(rows: list[tuple[str, str]]) -> str:
    inner = "".join(f'<div class="k">{escape(k)}</div><div class="v">{v}</div>' for k, v in rows)
    return f'<div class="ps-kv">{inner}</div>'


def card(title: str, body_html: str) -> None:
    t = f"<h4>{escape(title)}</h4>" if title else ""
    md(f'<div class="ps-card">{t}{body_html}</div>')


def note(text: str, warn: bool = False) -> None:
    md(f'<div class="ps-note{" warn" if warn else ""}">{escape(text)}</div>')


def disclaimer(text: str) -> None:
    md(f'<div class="ps-disclaimer">{escape(text)}</div>')


def steps(active: int) -> None:
    names = ["Загрузка снимка", "Качество изображения", "Анализ нейросетью", "Результат и отчёт"]
    items = []
    for i, n in enumerate(names, start=1):
        state = "done" if i < active else "active" if i == active else ""
        items.append(f'<div class="ps-step {state}"><b>Шаг {i}</b>{escape(n)}</div>')
    md(f'<div class="ps-steps">{"".join(items)}</div>')


def quality_checks_html(checks) -> str:
    rows = []
    for c in checks:
        status = c["status"] if isinstance(c, dict) else c.status
        get = (lambda k: c[k]) if isinstance(c, dict) else (lambda k: getattr(c, k))
        rows.append(
            f'<div class="ps-check"><div class="ps-dot {escape(status)}"></div><div>'
            f'<span class="t">{escape(get("title"))}</span><span class="v">{escape(get("value"))}</span>'
            f'<div class="m">{escape(get("message"))}</div></div></div>'
        )
    return "".join(rows)


def score_scale_html(pneumonia_score: float) -> str:
    pos = max(0.0, min(1.0, pneumonia_score)) * 100
    return (
        f'<div class="ps-scale"><div class="thr"></div><div class="mark" style="left:calc({pos:.2f}% - 2px)"></div></div>'
        '<div class="ps-scale-lbl"><span>0 · «Норма»</span><span>порог 0,5</span><span>«Пневмония» · 1</span></div>'
    )
