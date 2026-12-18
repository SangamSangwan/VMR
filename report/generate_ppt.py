"""Generate a minimal, light-themed, visual PowerPoint presentation for UML501."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ASSETS = Path(__file__).parent / "assets"
OUT    = Path(__file__).parent / "VMR_Presentation.pptx"

BG_COLOR    = RGBColor(0xFA, 0xF9, 0xF6)  # warm off-white
TITLE_COLOR = RGBColor(0x1B, 0x36, 0x5D)  # muted navy
TEXT_COLOR  = RGBColor(0x1A, 0x1A, 0x18)  # dark ink
MUTED_COLOR = RGBColor(0x66, 0x64, 0x5E)  # warm gray
LINE_COLOR  = RGBColor(0xD5, 0xD1, 0xC8)  # subtle divider
FONT_NAME   = "Calibri"

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide():
    slide = prs.slides.add_slide(BLANK)
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_COLOR
    return slide


def add_header(slide, title, page_num=None):
    tb = slide.shapes.add_textbox(Inches(0.75), Inches(0.38), Inches(11.5), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = TITLE_COLOR

    line = slide.shapes.add_shape(1, Inches(0.75), Inches(1.05), Inches(11.83), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE_COLOR
    line.line.fill.background()

    if page_num is not None:
        nb = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.8), Inches(0.3))
        np = nb.text_frame.paragraphs[0]
        np.text = str(page_num)
        np.alignment = PP_ALIGN.RIGHT
        np.font.name = FONT_NAME
        np.font.size = Pt(11)
        np.font.color.rgb = MUTED_COLOR


def add_bullets(slide, left, top, width, height, items, font_size=16, space_after=12):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.25
        if isinstance(item, tuple):
            bold_part, rest_part = item
            r0 = p.add_run()
            r0.text = "•  " + bold_part
            r0.font.name = FONT_NAME
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = TEXT_COLOR

            r1 = p.add_run()
            r1.text = rest_part
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = TEXT_COLOR
        else:
            r = p.add_run()
            r.text = "•  " + item
            r.font.name = FONT_NAME
            r.font.size = Pt(font_size)
            r.font.color.rgb = TEXT_COLOR


def add_caption(slide, left, top, width, text):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.35))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.CENTER
    p.font.name = FONT_NAME
    p.font.size = Pt(11.5)
    p.font.italic = True
    p.font.color.rgb = MUTED_COLOR


# ── SLIDE 1: Title Slide (Centered Logo + Prominent Heading) ─────────────────
s1 = new_slide()
s1.shapes.add_picture(str(ASSETS / "thapar_logo.png"), Inches(5.65), Inches(0.55), width=Inches(2.05))

tb = s1.shapes.add_textbox(Inches(1.0), Inches(2.65), Inches(11.333), Inches(1.3))
tf = tb.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "Video Moment Retrieval"
p.alignment = PP_ALIGN.CENTER
p.font.name = FONT_NAME
p.font.size = Pt(46)
p.font.bold = True
p.font.color.rgb = TITLE_COLOR

p2 = tf.add_paragraph()
p2.text = "Finding exact moments in videos using plain-English queries"
p2.alignment = PP_ALIGN.CENTER
p2.space_before = Pt(6)
p2.font.name = FONT_NAME
p2.font.size = Pt(20)
p2.font.color.rgb = MUTED_COLOR

rule = s1.shapes.add_shape(1, Inches(5.4), Inches(4.15), Inches(2.533), Inches(0.035))
rule.fill.solid()
rule.fill.fore_color.rgb = TITLE_COLOR
rule.line.fill.background()

mb = s1.shapes.add_textbox(Inches(1.5), Inches(4.45), Inches(10.333), Inches(2.4))
mtf = mb.text_frame
mtf.word_wrap = True
meta = [
    ("Machine Learning Lab (UML501)  |  July – Dec 2026", True, TITLE_COLOR),
    ("Submitted to: Mr Harjot Singh", False, TEXT_COLOR),
    ("Sangam Sangwan (1024170388)   &   Samyak Jain (1024170400)", True, TEXT_COLOR),
    ("Department of Computer Science & Engineering, TIET Patiala", False, MUTED_COLOR),
]
for idx, (txt, is_b, col) in enumerate(meta):
    mp = mtf.paragraphs[0] if idx == 0 else mtf.add_paragraph()
    mp.alignment = PP_ALIGN.CENTER
    mp.space_after = Pt(8)
    r = mp.add_run()
    r.text = txt
    r.font.name = FONT_NAME
    r.font.size = Pt(16)
    r.font.bold = is_b
    r.font.color.rgb = col


# ── SLIDE 2: The Problem (3-4 simple points) ─────────────────────────────────
s2 = new_slide()
add_header(s2, "The Problem", 2)

add_bullets(s2, 0.85, 1.65, 11.5, 5.0, [
    ("What we are solving: ", "Given a long video and a plain sentence (e.g., \"a person puts a book on a shelf\"), jump straight to the exact start and end seconds."),
    ("Why manual search fails: ", "Watching or dragging the slider through a 30-minute video takes too long, and normal search only checks video titles."),
    ("Why long videos are hard for AI: ", "A 30-minute video splits into ~240 short clips, and many look almost identical (same room, same person), causing false matches."),
    ("Our goal: ", "Build an accurate, fast pipeline that runs locally on a single 6 GB laptop GPU without cloud servers."),
], font_size=19, space_after=22)


# ── SLIDE 3: Dataset (Larger, Clearer Graph) ─────────────────────────────────
s3 = new_slide()
add_header(s3, "Dataset: Charades-STA", 3)

add_bullets(s3, 0.75, 1.55, 4.3, 5.2, [
    ("9,848 videos: ", "Everyday indoor activities with timestamped sentences."),
    ("Split: ", "12,408 train queries and 3,720 test queries."),
    ("Clean data: ", "0 missing rows and 0 duplicates."),
    ("Moment length: ", "~8.3s on average (fits 7.5s windows well)."),
    ("Example: ", "\"person turn a light on\" -> 24.3s to 30.4s."),
], font_size=15.5, space_after=14)

s3.shapes.add_picture(str(ASSETS / "fig1_eda.png"), Inches(5.15), Inches(1.55), width=Inches(7.6))
add_caption(s3, 5.15, 4.65, 7.6, "Ground-truth moment duration (left) and query word-length (right)")


# ── SLIDE 4: Horizontal Pipeline Flowchart ───────────────────────────────────
s4 = new_slide()
add_header(s4, "How Our Pipeline Works", 4)

s4.shapes.add_picture(str(ASSETS / "fig_flowchart_horiz.png"), Inches(0.55), Inches(1.35), width=Inches(12.2))

add_bullets(s4, 0.85, 5.45, 11.6, 1.6, [
    ("Funnel design: ", "Instead of checking every frame heavily, we quickly filter out 90% of the video first, then zoom in on only the best candidate areas."),
    ("Two-model check: ", "If the Temporal Span Localizer and Boundary Cross-Checker agree (IoU >= 0.6), we average their timestamps for steadier boundaries."),
], font_size=15.5, space_after=8)


# ── SLIDE 5: What Happens Inside (Simple Terms, No Repetition) ───────────────
s5 = new_slide()
add_header(s5, "Why Each Stage Matters", 5)

add_bullets(s5, 0.85, 1.55, 11.6, 5.4, [
    ("Why adapt CLIP (Coarse Window Retriever): ", "Default CLIP knows static objects (\"book\", \"shelf\"), not actions over time. A lightweight adapter tunes it to find action clips."),
    ("Why combine sequence + attention (Temporal Span Localizer): ", "Reading the clip forward and backward spots where an action begins and ends inside the shortlisted region."),
    ("Why blend global and local scores: ", "A local model can be overly confident on the wrong clip; multiplying by the global match score prevents false positives."),
    ("Why rerank at the end (Candidate Span Reranker): ", "In long videos, look-alike background clips fool single-clip scoring. Comparing the top candidates side-by-side filters them out."),
], font_size=17.5, space_after=20)


# ── SLIDE 6: Results + Evaluation Terms Explained Below ──────────────────────
s6 = new_slide()
add_header(s6, "Results & Evaluation Terms", 6)

s6.shapes.add_picture(str(ASSETS / "fig2_progression.png"), Inches(0.6), Inches(1.25), width=Inches(6.05))
s6.shapes.add_picture(str(ASSETS / "fig_long_video.png"), Inches(6.8), Inches(1.25), width=Inches(5.95))

add_caption(s6, 0.6, 4.02, 6.05, "Short clips (n=300): 31.5% -> 41.0% (+30% relative gain)")
add_caption(s6, 6.8, 4.02, 5.95, "Long videos (n=50/tier): 18.0% (5m), 12.0% (15m), 8.0% (30m)")

add_bullets(s6, 0.85, 4.65, 11.6, 2.3, [
    ("IoU (Intersection over Union): ", "Measures how much the predicted clip overlaps with the true answer clip (overlap divided by combined length)."),
    ("R@1@0.5 (Recall@1 at IoU = 0.5): ", "Percentage of queries where our #1 top prediction overlaps the true moment by at least 50%."),
    ("R@1@0.7: ", "A stricter check where the #1 prediction must overlap the true moment by at least 70%."),
], font_size=15, space_after=8)


# ── SLIDE 7: Web Interface & How Results Are Displayed ───────────────────────
s7 = new_slide()
add_header(s7, "Web Interface (seek) & Result Display", 7)

add_bullets(s7, 0.85, 1.55, 6.1, 5.2, [
    ("1. Upload & Describe: ", "Drop any long video file and type what moment you want to find in plain English."),
    ("2. Local Processing: ", "The server runs the 3-stage pipeline in the background while showing a live timer."),
    ("3. Ranked Timestamps: ", "Results are listed from #1 downward with exact [start - end] timestamps and clip duration."),
    ("4. Match Score & Playback: ", "Each result shows a relative confidence bar (how strongly it ranked vs. other moments in that video) and an inline MP4 player cut by ffmpeg."),
], font_size=16, space_after=15)

s7.shapes.add_picture(str(ASSETS / "fig_webapp.png"), Inches(7.25), Inches(1.35), width=Inches(5.2))
add_caption(s7, 7.25, 6.45, 5.2, "seek localhost web app (http://127.0.0.1:8765)")


# ── SLIDE 8: Future Scope (Simple, Clear Terms) ──────────────────────────────
s8 = new_slide()
add_header(s8, "Future Scope", 8)

add_bullets(s8, 0.85, 1.65, 11.5, 5.0, [
    ("Better visual understanding: ", "Use a stronger image-text model so 30-minute videos do not confuse similar-looking rooms or actions."),
    ("Overlapping video chunks: ", "Check overlapping clips instead of fixed 7.5s cuts so an action happening right at a cut is not split in half."),
    ("Use audio and speech too: ", "Combine spoken words and background sounds with video frames to catch moments described through sound."),
    ("Multi-step search: ", "Handle two-part queries (like \"picks up a cup and then leaves the room\") by finding both actions in order."),
], font_size=18.5, space_after=20)


# ── SLIDE 9: Thank You & References Used in PPT ──────────────────────────────
s9 = new_slide()

tb_end = s9.shapes.add_textbox(Inches(1.0), Inches(2.4), Inches(11.333), Inches(1.4))
etf = tb_end.text_frame
ep1 = etf.paragraphs[0]
ep1.text = "Thank You"
ep1.alignment = PP_ALIGN.CENTER
ep1.font.name = FONT_NAME
ep1.font.size = Pt(44)
ep1.font.bold = True
ep1.font.color.rgb = TITLE_COLOR

# Subtle bottom references (only those used in the PPT)
rb = s9.shapes.add_textbox(Inches(0.85), Inches(5.35), Inches(11.6), Inches(1.7))
rtf = rb.text_frame
rtf.word_wrap = True

rh = rtf.paragraphs[0]
rh.text = "References"
rh.font.name = FONT_NAME
rh.font.size = Pt(12)
rh.font.bold = True
rh.font.color.rgb = TITLE_COLOR
rh.space_after = Pt(4)

refs = [
    "1. Radford et al. (2021) — CLIP: Learning Transferable Visual Models From Natural Language Supervision (ICML).",
    "2. Gao et al. (2017) — Charades-STA: TALL: Temporal Activity Localization via Language Query (ICCV).",
    "3. Lei et al. (2021) — Moment-DETR: Detecting Moments and Highlights in Videos via Natural Language Queries (NeurIPS).",
    "4. Project Repository — https://github.com/SangamSangwan/VMR",
]
for ref in refs:
    rp = rtf.add_paragraph()
    rp.text = ref
    rp.font.name = FONT_NAME
    rp.font.size = Pt(10.5)
    rp.font.color.rgb = MUTED_COLOR
    rp.space_after = Pt(2)

prs.save(str(OUT))
print(f"Saved {OUT} ({len(prs.slides)} slides, {OUT.stat().st_size:,} bytes)")
