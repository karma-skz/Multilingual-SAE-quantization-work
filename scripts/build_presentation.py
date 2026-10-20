"""
ANLP Mid-Submission Viva Presentation Builder
Project: "Does Compression Forget Language? Language-Specific Feature Survival Under Quantization in Multilingual LLMs"
Team: Always Late | IIIT Hyderabad | Monsoon 2026

Generates a professional 16:9 widescreen academic PowerPoint deck from real research artifacts.
Includes all empirical data, publication-ready figures, and comprehensive speaker notes for viva defense.
"""

import os
import json
import shutil
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# === PATH RESOLUTION ===
WORKSPACE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGURES_DIR = os.path.join(WORKSPACE_DIR, "figures")
REPORTS_DIR = os.path.join(WORKSPACE_DIR, "reports")
PRESENTATION_DIR = os.path.join(WORKSPACE_DIR, "presentation")
PRESENTATIONS_DIR = os.path.join(WORKSPACE_DIR, "presentations")

os.makedirs(PRESENTATION_DIR, exist_ok=True)
os.makedirs(PRESENTATIONS_DIR, exist_ok=True)

OUTPUT_PPTX_PATH = os.path.join(PRESENTATION_DIR, "AlwaysLate_Mid_Viva.pptx")
OUTPUT_PPTX_ALIAS = os.path.join(PRESENTATION_DIR, "presentation.pptx")
OUTPUT_PRESENTATIONS_PATH = os.path.join(PRESENTATIONS_DIR, "AlwaysLate_Mid_Viva.pptx")
OUTPUT_PRESENTATIONS_ALIAS = os.path.join(PRESENTATIONS_DIR, "presentation.pptx")
ROOT_PPTX_PATH = os.path.join(WORKSPACE_DIR, "AlwaysLate_Mid_Viva.pptx")

# === COLOR PALETTE (ACADEMIC, RESTRAINED, PURPOSEFUL) ===
BG_WARM_WHITE   = RGBColor(0xFA, 0xF9, 0xF6)   # #FAF9F6 Warm paper white
BG_NAVY_DARK    = RGBColor(0x1A, 0x1A, 0x2E)   # #1A1A2E Deep academic navy
TEXT_TITLE_DARK = RGBColor(0x1A, 0x1A, 0x2E)   # #1A1A2E Primary heading
TEXT_BODY_DARK  = RGBColor(0x2D, 0x2D, 0x3D)   # #2D2D3D Charcoal body text
TEXT_MUTED      = RGBColor(0x6B, 0x6B, 0x7B)   # #6B6B7B Subtle caption gray
TEXT_LIGHT      = RGBColor(0xF5, 0xF6, 0xFA)   # #F5F6FA Light text on dark bg

ACCENT_BLUE     = RGBColor(0x2B, 0x4C, 0x7E)   # #2B4C7E Steel / academic blue
ACCENT_CORAL    = RGBColor(0xD9, 0x53, 0x2F)   # #D9532F Warm terracotta/coral (highlight)
ACCENT_TEAL     = RGBColor(0x1B, 0x7A, 0x66)   # #1B7A66 Muted teal (success / confirmed)
ACCENT_PURPLE   = RGBColor(0x5A, 0x3D, 0x7A)   # #5A3D7A Deep violet
ACCENT_AMBER    = RGBColor(0xC8, 0x82, 0x1A)   # #C8821A Amber warning/pending

CARD_BG_WHITE   = RGBColor(0xFF, 0xFF, 0xFF)   # Pure white
CARD_BG_BLUE    = RGBColor(0xF0, 0xF4, 0xFA)   # Subtle ice blue tint
CARD_BG_CORAL   = RGBColor(0xFC, 0xF3, 0xEF)   # Subtle warm coral tint
CARD_BG_TEAL    = RGBColor(0xF0, 0xF7, 0xF5)   # Subtle mint tint
CARD_BORDER     = RGBColor(0xE0, 0xE2, 0xE8)   # Clean border line
LINE_DIVIDER    = RGBColor(0xDC, 0xDE, 0xE4)   # Divider gray

# === SLIDE GEOMETRY ===
SLIDE_WIDTH  = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)

# === LOAD EMPIRICAL RESEARCH DATA ===
survival_path = os.path.join(REPORTS_DIR, "phase1_survival_results_27lang.json")
master_path = os.path.join(REPORTS_DIR, "mid_submission_results.json")
selectivity_path = os.path.join(REPORTS_DIR, "selectivity_results_27lang.json")

with open(survival_path, "r", encoding="utf-8") as f:
    survival_data = json.load(f)

with open(master_path, "r", encoding="utf-8") as f:
    master_data = json.load(f)

with open(selectivity_path, "r", encoding="utf-8") as f:
    selectivity_data = json.load(f)


# === HELPER FUNCTIONS FOR CLEAN FORMATTING ===

def set_slide_background(slide, color=BG_WARM_WHITE):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_header(slide, title_text, category_tag=None, is_dark=False):
    """Adds a standard structured academic header with optional kicker/tag."""
    top_pos = Inches(0.4)
    if category_tag:
        tag_box = slide.shapes.add_textbox(Inches(0.7), top_pos, Inches(11.8), Inches(0.3))
        tf_tag = tag_box.text_frame
        tf_tag.word_wrap = True
        tf_tag.margin_left = tf_tag.margin_top = tf_tag.margin_right = tf_tag.margin_bottom = 0
        p_tag = tf_tag.paragraphs[0]
        p_tag.text = category_tag.upper()
        p_tag.font.name = "Calibri"
        p_tag.font.size = Pt(10)
        p_tag.font.bold = True
        p_tag.font.color.rgb = ACCENT_CORAL if not is_dark else RGBColor(0xF5, 0xA2, 0x7E)
        top_pos = Inches(0.7)

    title_box = slide.shapes.add_textbox(Inches(0.7), top_pos, Inches(11.8), Inches(0.65))
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = TEXT_LIGHT if is_dark else TEXT_TITLE_DARK

    # Subtle horizontal rule
    divider_y = top_pos + Inches(0.68)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), divider_y, Inches(11.933), Pt(1.2))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0x3A, 0x3A, 0x4E) if is_dark else LINE_DIVIDER
    line.line.fill.background()

def add_footer(slide, current_num, total_num=23, is_dark=False):
    """Adds standard restrained footer."""
    # Left footer: Project and institutional attribution
    left_box = slide.shapes.add_textbox(Inches(0.7), Inches(7.05), Inches(8.0), Inches(0.3))
    tf_l = left_box.text_frame
    tf_l.word_wrap = True
    tf_l.margin_left = tf_l.margin_top = tf_l.margin_right = tf_l.margin_bottom = 0
    p_l = tf_l.paragraphs[0]
    p_l.text = "Does Compression Forget Language? | Team Always Late | IIIT Hyderabad (ANLP 2026)"
    p_l.font.name = "Calibri"
    p_l.font.size = Pt(9.5)
    p_l.font.color.rgb = RGBColor(0x8A, 0x8A, 0x9E) if is_dark else TEXT_MUTED

    # Right footer: Slide numbering
    right_box = slide.shapes.add_textbox(Inches(10.5), Inches(7.05), Inches(2.1), Inches(0.3))
    tf_r = right_box.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_top = tf_r.margin_right = tf_r.margin_bottom = 0
    p_r = tf_r.paragraphs[0]
    p_r.text = f"{current_num} / {total_num}"
    p_r.font.name = "Calibri"
    p_r.font.size = Pt(9.5)
    p_r.alignment = PP_ALIGN.RIGHT
    p_r.font.color.rgb = RGBColor(0x8A, 0x8A, 0x9E) if is_dark else TEXT_MUTED

def add_card(slide, left, top, width, height, fill_color=CARD_BG_WHITE, border_color=CARD_BORDER, border_pt=1):
    """Creates a rounded card shape serving as a visual surface container."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(border_pt)
    shape.adjustments[0] = 0.04  # Gentle rounding
    return shape

def add_accent_pillar(slide, left, top, height, width=Inches(0.08), color=ACCENT_BLUE):
    """Adds a vertical color indicator bar to the side of a card."""
    pillar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    pillar.fill.solid()
    pillar.fill.fore_color.rgb = color
    pillar.line.fill.background()
    return pillar

def add_styled_table(slide, left, top, width, height, headers, data, col_widths=None, header_bg=ACCENT_BLUE, alt_row_bg=True, font_size=10.5):
    """Creates a beautifully styled native PowerPoint table with cell formatting and alternating row fills."""
    rows = len(data) + 1
    cols = len(headers)
    table_shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table

    if col_widths and len(col_widths) == cols:
        for c_idx, w in enumerate(col_widths):
            table.columns[c_idx].width = w

    # Format Headers
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.name = "Calibri"
        p.font.size = Pt(font_size + 0.5)
        p.font.bold = True
        p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        p.alignment = PP_ALIGN.CENTER

    # Format Data Rows
    for r_idx, row in enumerate(data):
        row_bg = RGBColor(0xF4, 0xF6, 0xFA) if (r_idx % 2 == 1 and alt_row_bg) else RGBColor(0xFF, 0xFF, 0xFF)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            if "Fail" in str(val):
                p.font.color.rgb = TEXT_MUTED
            elif "0.9748" in str(val) or "60.40%" in str(val) or "5.29%" in str(val) or "Always Late" in str(val):
                p.font.color.rgb = ACCENT_CORAL
                p.font.bold = True
            else:
                p.font.color.rgb = TEXT_BODY_DARK
            p.alignment = PP_ALIGN.CENTER if (c_idx > 0 and cols > 2) else PP_ALIGN.LEFT
    return table_shape

def set_speaker_notes(slide, notes_content):
    """Adds structured speaker notes containing delivery cues and viva defense triggers."""
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_content.strip()

# Initialize PowerPoint Presentation
prs = Presentation()
prs.slide_width = SLIDE_WIDTH
prs.slide_height = SLIDE_HEIGHT
blank_layout = prs.slide_layouts[6]


# ==============================================================================
# SLIDE 1: TITLE SLIDE
# ==============================================================================
slide1 = prs.slides.add_slide(blank_layout)
set_slide_background(slide1, BG_NAVY_DARK)

# Left vertical aesthetic strip
left_strip = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), SLIDE_HEIGHT)
left_strip.fill.solid()
left_strip.fill.fore_color.rgb = ACCENT_CORAL
left_strip.line.fill.background()

# Pre-title category tag
tag_box1 = slide1.shapes.add_textbox(Inches(1.2), Inches(1.3), Inches(10.5), Inches(0.35))
tf_tag1 = tag_box1.text_frame
tf_tag1.word_wrap = True
p_tag1 = tf_tag1.paragraphs[0]
p_tag1.text = "ANLP MONSOON 2026 • MID-SUBMISSION VIVA PRESENTATION • IIIT HYDERABAD"
p_tag1.font.name = "Calibri"
p_tag1.font.size = Pt(12)
p_tag1.font.bold = True
p_tag1.font.color.rgb = RGBColor(0xE0, 0x88, 0x66)

# Main Title
title_box1 = slide1.shapes.add_textbox(Inches(1.2), Inches(1.75), Inches(11.0), Inches(1.8))
tf1 = title_box1.text_frame
tf1.word_wrap = True
p1 = tf1.paragraphs[0]
p1.text = "Does Compression Forget Language?"
p1.font.name = "Calibri"
p1.font.size = Pt(40)
p1.font.bold = True
p1.font.color.rgb = TEXT_LIGHT

# Subtitle
sub_box1 = slide1.shapes.add_textbox(Inches(1.2), Inches(2.65), Inches(11.0), Inches(1.2))
tf_sub1 = sub_box1.text_frame
tf_sub1.word_wrap = True
p_sub1 = tf_sub1.paragraphs[0]
p_sub1.text = "Language-Specific Feature Survival Under Quantization in Multilingual LLMs"
p_sub1.font.name = "Calibri"
p_sub1.font.size = Pt(22)
p_sub1.font.color.rgb = RGBColor(0xC0, 0xD0, 0xE4)

# Horizontal dividing bar
hbar1 = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.2), Inches(3.85), Inches(4.5), Pt(2.5))
hbar1.fill.solid()
hbar1.fill.fore_color.rgb = ACCENT_CORAL
hbar1.line.fill.background()

# Team & Authors container
auth_box1 = slide1.shapes.add_textbox(Inches(1.2), Inches(4.2), Inches(11.0), Inches(1.5))
tf_auth1 = auth_box1.text_frame
tf_auth1.word_wrap = True

p_auth_h = tf_auth1.paragraphs[0]
p_auth_h.text = "Team: Always Late"
p_auth_h.font.name = "Calibri"
p_auth_h.font.size = Pt(16)
p_auth_h.font.bold = True
p_auth_h.font.color.rgb = RGBColor(0xEE, 0xEE, 0xF5)

p_names = tf_auth1.add_paragraph()
p_names.text = "Hemang Joshi  •  Eashaan Thakur  •  Shardul Joshi  •  Nikhita Ravi"
p_names.font.name = "Calibri"
p_names.font.size = Pt(15)
p_names.font.color.rgb = RGBColor(0xD0, 0xD8, 0xE4)
p_names.space_before = Pt(4)

p_inst = tf_auth1.add_paragraph()
p_inst.text = "Kohli Center on Intelligent Systems (KCIS) & Language Technologies Research Centre (LTRC)\nInternational Institute of Information Technology, Hyderabad (IIIT-H)"
p_inst.font.name = "Calibri"
p_inst.font.size = Pt(12)
p_inst.font.color.rgb = RGBColor(0x9A, 0xAA, 0xBE)
p_inst.space_before = Pt(6)

# Repository pill
repo_box1 = slide1.shapes.add_textbox(Inches(1.2), Inches(6.1), Inches(9.0), Inches(0.4))
tf_repo1 = repo_box1.text_frame
p_repo = tf_repo1.paragraphs[0]
p_repo.text = "Public Reproducibility Archive: https://github.com/TH4KUR/always-late"
p_repo.font.name = "Calibri"
p_repo.font.size = Pt(11.5)
p_repo.font.color.rgb = RGBColor(0x7A, 0x9A, 0xC4)

set_speaker_notes(slide1, """
[VIVA OPENING - 1 MINUTE]
Good morning respected faculty and evaluators. We are Team Always Late, presenting our ANLP mid-submission research titled: "Does Compression Forget Language? Language-Specific Feature Survival Under Quantization in Multilingual LLMs."

[CORE FRAMING]
Post-training compression of LLMs is essential for edge deployment, but empirical studies consistently report that compression disproportionately degrades low-resource languages and non-Latin scripts.
Our research asks a fundamental mechanistic interpretability question: Does compression specifically destroy internal representations dedicated to individual languages?
Using Sparse Autoencoders (SAEs) on Gemma-2-2B across a typologically balanced 27-language panel, we look inside the model to track the survival of language-selective circuits under Round-to-Nearest quantization.
""")


# ==============================================================================
# SLIDE 2: MOTIVATION & PROBLEM STATEMENT
# ==============================================================================
slide2 = prs.slides.add_slide(blank_layout)
set_slide_background(slide2, BG_WARM_WHITE)
add_header(slide2, "The Multilingual Compression Gap: What Standard Metrics Hide", "Problem Statement & Motivation")

# Left Column: The Practical Problem & Metric Blindspot
add_card(slide2, Inches(0.7), Inches(1.5), Inches(5.75), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide2, Inches(0.7), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb2_l = slide2.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.25), Inches(4.7))
tf2_l = tb2_l.text_frame
tf2_l.word_wrap = True

p = tf2_l.paragraphs[0]
p.text = "The Deployment Dilemma & Metric Blind Spot"
p.font.name = "Calibri"
p.font.size = Pt(18)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

p1 = tf2_l.add_paragraph()
p1.text = "• Why Compression Matters: Deploying LLMs on edge devices requires post-training quantization (PTQ, e.g., INT8 to INT4) to save memory and boost speed."
p1.font.size = Pt(13)
p1.space_before = Pt(8)

p2 = tf2_l.add_paragraph()
p2.text = "• Unequal Impact Across Languages: Prior studies show that non-Latin scripts and low-resource languages suffer much larger drops (Marchisio et al., 2024; Marie & Fujita, 2025: Indic translation drops up to 17 COMET points at 2-bit)."
p2.font.size = Pt(13)
p2.space_before = Pt(8)

p3 = tf2_l.add_paragraph()
p3.text = "• Perplexity Hides Internal Damage: Duan (2026) showed that INT7 quantization of Gemma-2-2B broke 18.7% of internal SAE features, even though chunked perplexity seemed to improve by 5.65%!"
p3.font.size = Pt(13)
p3.font.bold = True
p3.font.color.rgb = ACCENT_CORAL
p3.space_before = Pt(8)

p4 = tf2_l.add_paragraph()
p4.text = "• The Unanswered Question: Past interpretability work measured feature damage only by activation frequency. No prior study examined WHAT those damaged features actually represent."
p4.font.size = Pt(13)
p4.space_before = Pt(8)


# Right Column: The Mechanistic Innovation & Hypothesized Chain
add_card(slide2, Inches(6.8), Inches(1.5), Inches(5.8), Inches(2.45), CARD_BG_BLUE)
add_accent_pillar(slide2, Inches(6.8), Inches(1.5), Inches(2.45), color=ACCENT_BLUE)

tb2_r1 = slide2.shapes.add_textbox(Inches(7.1), Inches(1.65), Inches(5.3), Inches(2.1))
tf2_r1 = tb2_r1.text_frame
tf2_r1.word_wrap = True

p = tf2_r1.paragraphs[0]
p.text = "Our Mechanistic Hypothesis"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

p = tf2_r1.add_paragraph()
p.text = "Does quantization damage language-specific features inside the model, explaining why certain languages suffer larger performance drops?"
p.font.size = Pt(14)
p.font.italic = True
p.font.color.rgb = TEXT_TITLE_DARK
p.space_before = Pt(6)


# Causal Chain Card
add_card(slide2, Inches(6.8), Inches(4.15), Inches(5.8), Inches(2.55), CARD_BG_CORAL)
add_accent_pillar(slide2, Inches(6.8), Inches(4.15), Inches(2.55), color=ACCENT_CORAL)

tb2_r2 = slide2.shapes.add_textbox(Inches(7.1), Inches(4.3), Inches(5.3), Inches(2.2))
tf2_r2 = tb2_r2.text_frame
tf2_r2.word_wrap = True

p = tf2_r2.paragraphs[0]
p.text = "Proposed Causal Chain"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_CORAL

p = tf2_r2.add_paragraph()
p.text = "Quantization (RTN)\n  ↓ (Changes model weights)\nSAE Feature Damage\n  ↓ (Are language features hit harder?)\nLoss of Language-Specific Circuits\n  ↓ (Compounding across layers)\nUneven Performance Drop Across Languages"
p.font.size = Pt(13)
p.font.bold = True
p.font.color.rgb = TEXT_TITLE_DARK
p.space_before = Pt(4)

add_footer(slide2, 2)
set_speaker_notes(slide2, """
[SLIDE 2: MOTIVATION & PROBLEM STATEMENT - 1 MINUTE]
The starting point of our work is an empirical reality: when you quantize an LLM, the model does not degrade uniformly across languages. Languages with non-Latin scripts or lower resources suffer much steeper drops.

Crucially, standard macro benchmarks like perplexity completely mask this degradation. Duan (2026) showed that under INT7 quantization, Gemma-2-2B's perplexity appeared to improve by 5.65%, even as nearly 19% of its internal sparse features broke completely.

However, all prior compression audits treated internal features as an undifferentiated group based only on activation frequency. They never asked what those damaged features were doing.
We connect this to multilingual interpretability: if multilingual LLMs allocate dedicated internal directions for specific languages, does quantization disproportionately erase those language-specific directions?
""")


# ==============================================================================
# SLIDE 3: FORMAL RESEARCH QUESTIONS
# ==============================================================================
slide3 = prs.slides.add_slide(blank_layout)
set_slide_background(slide3, BG_WARM_WHITE)
add_header(slide3, "Formal Research Questions & Pre-Registered Scope", "Research Scope")

rqs = [
    ("RQ1: Do Language-Specific Features Break More Easily?",
     "Do language-selective SAE features survive quantization worse than shared features, after strictly controlling for baseline firing frequency?",
     "• Comparison: Language-selective features vs. frequency-matched universal controls\n• Metric: Survival rate (Pearson correlation r(f) ≥ 0.90 between float16 and quantized activations)\n• Critical Control: Firing-rate quintile matching to avoid the Borobia rarity confound.",
     ACCENT_BLUE, CARD_BG_BLUE),
    ("RQ2: Does Feature Survival Depend on Language Resource Level?",
     "Does feature survival systematically drop for low-resource languages across a typologically balanced panel of 27 languages?",
     "• Comparison: High-resource (9), Mid-resource (9), and Low-resource (9) languages (Joshi et al., 2020)\n• Metrics: Per-language survival rate (r ≥ 0.90) and continuous activation fidelity (median Pearson r)\n• Critical Control: 9 script families; token-budget equalization (1,536 tokens per language).",
     ACCENT_CORAL, CARD_BG_CORAL),
    ("Associational Link: Does Feature Damage Predict Performance Drops?",
     "Does the fraction of damaged language-selective features predict loss degradation better than overall monolithic feature damage?",
     "• Independent Variable: Fraction of damaged language-selective features (r ≤ 0.50)\n• Dependent Variable: Increase in per-language cross-entropy loss (ΔL_ℓ = L_quant - L_FP16)\n• Analysis: Spearman rank correlation (ρ) and multivariable linear regression.",
     ACCENT_TEAL, CARD_BG_TEAL)
]

for idx, (title, q_text, spec_text, accent, bg_tint) in enumerate(rqs):
    y_pos = Inches(1.5 + idx * 1.8)
    add_card(slide3, Inches(0.7), y_pos, Inches(11.933), Inches(1.6), bg_tint)
    add_accent_pillar(slide3, Inches(0.7), y_pos, Inches(1.6), color=accent)

    tb = slide3.shapes.add_textbox(Inches(1.0), y_pos + Inches(0.12), Inches(11.4), Inches(1.4))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = accent

    p_q = tf.add_paragraph()
    p_q.text = q_text
    p_q.font.size = Pt(13.5)
    p_q.font.bold = True
    p_q.font.color.rgb = TEXT_TITLE_DARK
    p_q.space_before = Pt(3)

    p_s = tf.add_paragraph()
    p_s.text = spec_text
    p_s.font.size = Pt(11)
    p_s.font.color.rgb = TEXT_MUTED
    p_s.space_before = Pt(3)

add_footer(slide3, 3)
set_speaker_notes(slide3, """
[SLIDE 3: FORMAL RESEARCH QUESTIONS - 1 MINUTE]
We organize our investigation into three formal research questions:

RQ1: Do Language-Specific Features Break More Easily?
We compare language-selective features against universal features. As Borobia et al. showed, rare features naturally survive compression better. Because language-specific features fire less often, we must match them against universal features that fire at the same rate. This prevents us from mistaking rarity for language selectivity.

RQ2: Does Feature Survival Depend on Resource Tier?
If language-specific features degrade, does that damage hit low-resource languages harder? We test 9 High, 9 Mid, and 9 Low resource languages across 9 script families.

Associational Link: Does Feature Damage Predict Loss Increase?
Does internal feature damage actually hurt output quality? We test whether damaged language features predict higher cross-entropy loss for each language.
""")


# ==============================================================================
# SLIDE 4: SECTION DIVIDER - LITERATURE REVIEW
# ==============================================================================
slide4 = prs.slides.add_slide(blank_layout)
set_slide_background(slide4, BG_NAVY_DARK)

add_card(slide4, Inches(1.5), Inches(2.2), Inches(10.333), Inches(3.0), RGBColor(0x22, 0x22, 0x38), border_color=ACCENT_CORAL, border_pt=2)
tb4 = slide4.shapes.add_textbox(Inches(1.8), Inches(2.6), Inches(9.7), Inches(2.2))
tf4 = tb4.text_frame
tf4.word_wrap = True

p_div_tag = tf4.paragraphs[0]
p_div_tag.text = "SECTION 01"
p_div_tag.font.size = Pt(13)
p_div_tag.font.bold = True
p_div_tag.font.color.rgb = ACCENT_CORAL

p_div_t = tf4.add_paragraph()
p_div_t.text = "Comprehensive Literature Review"
p_div_t.font.size = Pt(36)
p_div_t.font.bold = True
p_div_t.font.color.rgb = TEXT_LIGHT
p_div_t.space_before = Pt(6)

p_div_s = tf4.add_paragraph()
p_div_s.text = "Five Thematic Pillars Establishing the Missing Mechanistic Link"
p_div_s.font.size = Pt(18)
p_div_s.font.color.rgb = RGBColor(0xC0, 0xD0, 0xE4)
p_div_s.space_before = Pt(8)

add_footer(slide4, 4, is_dark=True)
set_speaker_notes(slide4, """
[SLIDE 4: SECTION DIVIDER - 15 SECONDS]
Now, let us examine how our investigation is grounded in the literature across five foundational pillars.
""")


# ==============================================================================
# SLIDE 5: FIVE PILLARS OF LITERATURE REVIEW
# ==============================================================================
slide5 = prs.slides.add_slide(blank_layout)
set_slide_background(slide5, BG_WARM_WHITE)
add_header(slide5, "Prior Literature & Our Research Contribution", "Literature Synthesis")

pillars = [
    ("Pillar 1", "SAE Damage Under Compression",
     "• Duan (2026): INT7 quantization breaks 18.7% of features while perplexity seemingly improves (+5.65%).\n• Borobia et al. (2026): Rare features survive compression better (ρ = -1.0). Firing frequency must be controlled.",
     ACCENT_BLUE),
    ("Pillar 2", "Multilingual Quantization Gaps",
     "• Marchisio et al. (2024): Non-Latin scripts suffer the steepest drops under weight quantization.\n• Marie & Fujita (2025): Indic translation scores drop up to 17 COMET points at 2-bit (black-box evaluations).",
     ACCENT_CORAL),
    ("Pillar 3", "Language-Selective SAE Circuits",
     "• Deng et al. (2025): LLMs dedicate specific linear directions to individual languages.\n• Sin et al. (2025): Gemma Scope Layer 12 shows 26% weaker activations on low-resource languages.",
     ACCENT_TEAL),
    ("Pillar 4", "Upstream Tokenizer Bias",
     "• Srivastava (2026): Subword tokenizers impose an 8.0× fertility tax on Indian languages.\n• Lundin et al. (2026): Higher fertility (tokens/word) directly lowers zero-shot accuracy by 8–18 percentage points.",
     ACCENT_PURPLE),
    ("Pillar 5", "Our Contribution: The Missing Link",
     "• Past compression audits only studied English (Duan, Borobia).\n• Multilingual audits treated models as black boxes (Marchisio, Marie).\n• WE ARE THE FIRST to combine: SAE Audit + Quantization + 27 Languages + Equalized Token Budgets.",
     ACCENT_CORAL)
]

for idx, (p_id, p_title, p_desc, p_color) in enumerate(pillars):
    y_pos = Inches(1.42 + idx * 1.08)
    add_card(slide5, Inches(0.7), y_pos, Inches(11.933), Inches(0.98), CARD_BG_WHITE)
    add_accent_pillar(slide5, Inches(0.7), y_pos, Inches(0.98), color=p_color)

    tb = slide5.shapes.add_textbox(Inches(0.95), y_pos + Inches(0.06), Inches(2.2), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = p_id.upper()
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = p_color
    p2 = tf.add_paragraph()
    p2.text = p_title
    p2.font.size = Pt(13)
    p2.font.bold = True
    p2.font.color.rgb = TEXT_TITLE_DARK

    tb_desc = slide5.shapes.add_textbox(Inches(3.3), y_pos + Inches(0.06), Inches(9.2), Inches(0.85))
    tf_desc = tb_desc.text_frame
    tf_desc.word_wrap = True
    p_d = tf_desc.paragraphs[0]
    p_d.text = p_desc
    p_d.font.size = Pt(11.5)
    p_d.font.color.rgb = TEXT_BODY_DARK

add_footer(slide5, 5)
set_speaker_notes(slide5, """
[SLIDE 5: FIVE PILLARS OF LITERATURE - 1.5 MINUTES]
We ground our work in five foundational research areas:

Pillar 1: SAE damage under compression. Duan showed that standard perplexity completely hides feature breakage. Borobia et al. discovered that rare features survive compression better (rho = -1.0). This means any audit comparing feature types must control for firing frequency.

Pillar 2: Multilingual quantization gaps. Prior works showed non-Latin scripts and low-resource languages suffer large drops under quantization, but they only tested models from the outside as black boxes.

Pillar 3: Language-selective SAE features. Deng et al. and Sin et al. showed that LLMs form dedicated directions for specific languages, with weaker activations in low-resource settings.

Pillar 4: Upstream tokenizer bias. Srivastava and Lundin showed that tokenizers split Indian and non-Latin languages into far more tokens (up to 8x), hurting model accuracy.

Pillar 5: Our novel niche. No prior work unites all these areas. Past compression interpretability was English-only. Multilingual compression studies were black-box. We are the first to combine SAE interpretability, post-training quantization, 27 languages, and equalized token budgets.
""")


# ==============================================================================
# SLIDE 6: SECTION DIVIDER - METHODOLOGY
# ==============================================================================
slide6 = prs.slides.add_slide(blank_layout)
set_slide_background(slide6, BG_NAVY_DARK)

add_card(slide6, Inches(1.5), Inches(2.2), Inches(10.333), Inches(3.0), RGBColor(0x22, 0x22, 0x38), border_color=ACCENT_BLUE, border_pt=2)
tb6 = slide6.shapes.add_textbox(Inches(1.8), Inches(2.6), Inches(9.7), Inches(2.2))
tf6 = tb6.text_frame
tf6.word_wrap = True

p_div_tag = tf6.paragraphs[0]
p_div_tag.text = "SECTION 02"
p_div_tag.font.size = Pt(13)
p_div_tag.font.bold = True
p_div_tag.font.color.rgb = ACCENT_CORAL

p_div_t = tf6.add_paragraph()
p_div_t.text = "Methodology & Experimental Pipeline"
p_div_t.font.size = Pt(36)
p_div_t.font.bold = True
p_div_t.font.color.rgb = TEXT_LIGHT
p_div_t.space_before = Pt(6)

p_div_s = tf6.add_paragraph()
p_div_s.text = "Equalized Token Budgets • Deng Selectivity • RTN Quantization • Rigorous Controls"
p_div_s.font.size = Pt(18)
p_div_s.font.color.rgb = RGBColor(0xC0, 0xD0, 0xE4)
p_div_s.space_before = Pt(8)

add_footer(slide6, 6, is_dark=True)
set_speaker_notes(slide6, """
[SLIDE 6: SECTION DIVIDER - 15 SECONDS]
Now let us examine our experimental methodology, mathematical formulations, and rigorous controls.
""")


# ==============================================================================
# SLIDE 7: END-TO-END EXPERIMENTAL PIPELINE
# ==============================================================================
slide7 = prs.slides.add_slide(blank_layout)
set_slide_background(slide7, BG_WARM_WHITE)
add_header(slide7, "End-to-End Experimental Architecture & Evaluation Protocol", "System Pipeline")

fig1_path = os.path.join(FIGURES_DIR, "fig1_experimental_pipeline.png")
if os.path.exists(fig1_path):
    slide7.shapes.add_picture(fig1_path, Inches(0.7), Inches(1.5), Inches(11.933))

# Pipeline Walkthrough Cards Below Figure
pipe_steps = [
    ("1. Equalize Budget", "Pack FLORES-200 parallel text to exactly 1,536 tokens per language to remove tokenizer bias.", ACCENT_BLUE),
    ("2. Hook Residual", "Run forward pass on Gemma-2-2B; record Layer-12 residual activations (d = 2,048).", ACCENT_BLUE),
    ("3. JumpReLU SAE", "Project activations into 16,384 sparse latents using Gemma Scope (L0 ≈ 82 active features).", ACCENT_PURPLE),
    ("4. Shuffled Null", "Tag selective features (S ≥ 3.000) using a 50-shuffle label permutation test.", ACCENT_CORAL),
    ("5. Quantize & Test", "Quantize 182 linear layers with INT7/INT6 RTN; measure survival on held-out devtest tokens.", ACCENT_TEAL)
]

for idx, (s_title, s_desc, s_color) in enumerate(pipe_steps):
    x_pos = Inches(0.7 + idx * 2.42)
    add_card(slide7, x_pos, Inches(5.15), Inches(2.3), Inches(1.7), CARD_BG_WHITE)
    add_accent_pillar(slide7, x_pos, Inches(5.15), Inches(1.7), color=s_color)

    tb = slide7.shapes.add_textbox(x_pos + Inches(0.15), Inches(5.25), Inches(2.1), Inches(1.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = s_title
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = s_color
    p2 = tf.add_paragraph()
    p2.text = s_desc
    p2.font.size = Pt(11)
    p2.font.color.rgb = TEXT_BODY_DARK
    p2.space_before = Pt(4)

add_footer(slide7, 7)
set_speaker_notes(slide7, """
[SLIDE 7: END-TO-END PIPELINE - 1.5 MINUTES]
Figure 1 shows our experimental pipeline, running in PyTorch 2.5.1 on NVIDIA GPUs of the Ada cluster:

Step 1: Equalized Token Budgets. We take FLORES-200 sentences across 27 languages and pack each language to exactly 1,536 tokens. This guarantees that every language contributes the same activation mass.

Step 2: Hooking Residual Stream. We capture activations from Layer 12 of Gemma-2-2B (dimension 2,048).

Step 3: Gemma Scope JumpReLU SAE. Activations pass through a frozen JumpReLU SAE with 16,384 latents (about 82 active features per token).

Step 4: Tagging Selective Features. We compute the Deng selectivity score and keep features exceeding the 95th percentile of a 50-shuffle null test (S >= 3.000).

Step 5: Quantization & Survival. We quantize all 182 linear layers at INT7 and INT6, then evaluate feature survival on held-out FLORES devtest tokens, controlling for baseline firing rate.
""")


# ==============================================================================
# SLIDE 8: KEY METHODOLOGICAL INNOVATIONS & CONTROLS
# ==============================================================================
slide8 = prs.slides.add_slide(blank_layout)
set_slide_background(slide8, BG_WARM_WHITE)
add_header(slide8, "Key Methodological Controls & Mathematical Rigor", "Methodological Details")

innovations = [
    ("1. Token-Budget Equalization",
     "• The Problem: Standard tokenizers split non-Latin words into many subwords (1.00× in English vs. 3.03× in Kannada, 3.20× in Khmer). Equal sentence counts would feed 3× more tokens to low-resource languages, artificially inflating activation mass.\n\n• Our Protocol: Tokens are packed into chunks of C = 128 and truncated at exactly B = 1,536 tokens across all 27 languages. Every language contributes identical activation mass.",
     ACCENT_BLUE, CARD_BG_BLUE),
    ("2. Deng Selectivity Metric & Shuffled Null",
     "• Formulation: We measure how strongly a feature prefers language ℓ over all languages:\nr_ℓ(f) = (1/B) ∑ 1(f_t > 0);   S(f) = max_ℓ r_ℓ(f) / [(1/L) ∑ r_ℓ(f)]\n\n• Safeguards & Calibration:\n1. Activity Floor: Mean firing rate r̄(f) > 10⁻³ and ≥ 50 peak firings.\n2. Shuffled Null: 50 label permutations establish an empirical 95th-percentile threshold at τ = 3.000.",
     ACCENT_CORAL, CARD_BG_CORAL),
    ("3. Per-Channel Symmetric RTN Quantization",
     "• Scope: Quantizes 182 linear weight matrices in Gemma-2-2B (26 blocks × 7 modules: Q, K, V, O, gate, up, down). Leaves embeddings and RMSNorm untouched.\n\n• Formulation:\nŴ_ij = clamp( round(W_ij / Δ_i), -2^(b-1), 2^(b-1)-1 ) × Δ_i\n• Zero Error Accumulation: Original float16 weights are cached on CPU and restored after each precision pass.",
     ACCENT_TEAL, CARD_BG_TEAL),
    ("4. Firing-Rate Quintile-Matched Controls",
     "• The Borobia Confound: Rare features survive compression better than frequent features (ρ = -1.0). Because language-specific features fire less often, an uncontrolled test would confuse rarity with language selectivity.\n\n• Our Control: We divide all active features into five baseline firing-rate bins (Q1–Q5) and compare selective features only against shared features in the same bin.",
     ACCENT_PURPLE, CARD_BG_WHITE)
]

for idx, (title, content, accent, bg_card) in enumerate(innovations):
    row = idx // 2
    col = idx % 2
    x_pos = Inches(0.7 + col * 6.1)
    y_pos = Inches(1.5 + row * 2.7)

    add_card(slide8, x_pos, y_pos, Inches(5.85), Inches(2.55), bg_card)
    add_accent_pillar(slide8, x_pos, y_pos, Inches(2.55), color=accent)

    tb = slide8.shapes.add_textbox(x_pos + Inches(0.2), y_pos + Inches(0.12), Inches(5.5), Inches(2.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(15.5)
    p.font.bold = True
    p.font.color.rgb = accent

    p_desc = tf.add_paragraph()
    p_desc.text = content
    p_desc.font.size = Pt(11)
    p_desc.font.color.rgb = TEXT_BODY_DARK
    p_desc.space_before = Pt(4)

add_footer(slide8, 8)
set_speaker_notes(slide8, """
[SLIDE 8: METHODOLOGICAL CONTROLS - 1.5 MINUTES]
Here are the four methodological pillars that ensure our experimental rigor:

1. Token-Budget Equalization: If we gave 100 sentences of Kannada and 100 sentences of English, the Kannada stream would produce 3,233 tokens while English would produce only 1,066 tokens. That would inflate Kannada activation mass by 303%! Equalizing token budgets to 1,536 tokens eliminates fertility bias completely.

2. Deng Selectivity Ratio with Shuffled Null: We don't pick an arbitrary cutoff. We run 50 random permutations of language labels to establish that S(f) >= 3.000 occurs by chance only 5% of the time.

3. Custom Per-Channel Symmetric RTN: Implemented in pure PyTorch across 182 linear modules. We stage original fp16 weights on CPU and restore them after every single forward pass.

4. Quintile Matching: This is our most critical control. Borobia et al. proved that rare features survive compression better. Without matching selective features to universal features of identical firing frequencies, any comparison would be confounded by rarity.
""")


# ==============================================================================
# SLIDE 9: 27-LANGUAGE TYPOLOGICAL PANEL
# ==============================================================================
slide9 = prs.slides.add_slide(blank_layout)
set_slide_background(slide9, BG_WARM_WHITE)
add_header(slide9, "27-Language Typological Panel: 3 Resource Tiers & 9 Script Families", "Dataset & Typology")

tiers_spec = [
    ("High-Resource Tier (9 Languages)", ACCENT_BLUE, CARD_BG_BLUE, [
        ("English (`eng_Latn`)", "Latin", "1.00×"),
        ("German (`deu_Latn`)", "Latin", "1.25×"),
        ("Spanish (`spa_Latn`)", "Latin", "1.18×"),
        ("French (`fra_Latn`)", "Latin", "1.20×"),
        ("Portuguese (`por_Latn`)", "Latin", "1.19×"),
        ("Russian (`rus_Cyrl`)", "Cyrillic", "1.85×"),
        ("Mandarin (`cmn_Hans`)", "CJK (Simplified)", "1.52×"),
        ("Japanese (`jpn_Jpan`)", "CJK (Kanji/Kana)", "1.68×"),
        ("Korean (`kor_Hang`)", "Hangul", "2.10×")
    ]),
    ("Mid-Resource Tier (9 Languages)", ACCENT_AMBER, CARD_BG_CORAL, [
        ("Hindi (`hin_Deva`)", "Devanagari", "2.35×"),
        ("Bengali (`ben_Beng`)", "Bengali", "2.45×"),
        ("Tamil (`tam_Taml`)", "Dravidian", "2.80×"),
        ("Turkish (`tur_Latn`)", "Latin", "1.65×"),
        ("Vietnamese (`vie_Latn`)", "Latin", "1.70×"),
        ("Indonesian (`ind_Latn`)", "Latin", "1.30×"),
        ("Thai (`tha_Thai`)", "Thai", "2.60×"),
        ("Polish (`pol_Latn`)", "Latin", "1.55×"),
        ("Ukrainian (`ukr_Cyrl`)", "Cyrillic", "1.90×")
    ]),
    ("Low-Resource Tier (9 Languages)", ACCENT_CORAL, CARD_BG_TEAL, [
        ("Kannada (`kan_Knda`)", "Dravidian", "3.03×"),
        ("Telugu (`tel_Telu`)", "Dravidian", "2.95×"),
        ("Yoruba (`yor_Latn`)", "Latin", "1.80×"),
        ("Sundanese (`sun_Latn`)", "Latin", "1.45×"),
        ("Amharic (`amh_Ethi`)", "Ethiopic", "2.85×"),
        ("Igbo (`ibo_Latn`)", "Latin", "1.75×"),
        ("Hausa (`hau_Latn`)", "Latin", "1.40×"),
        ("Khmer (`khm_Khmr`)", "Khmer", "3.20×"),
        ("Lao (`lao_Laoo`)", "Lao", "3.10×")
    ])
]

for idx, (t_name, t_color, t_bg, lang_list) in enumerate(tiers_spec):
    x_pos = Inches(0.7 + idx * 4.05)
    add_card(slide9, x_pos, Inches(1.5), Inches(3.85), Inches(5.2), CARD_BG_WHITE)
    add_accent_pillar(slide9, x_pos, Inches(1.5), Inches(5.2), color=t_color)

    tb = slide9.shapes.add_textbox(x_pos + Inches(0.18), Inches(1.65), Inches(3.55), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = t_name
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = t_color

    p_sub = tf.add_paragraph()
    p_sub.text = "Language • Script • Fertility Ratio"
    p_sub.font.size = Pt(10)
    p_sub.font.color.rgb = TEXT_MUTED
    p_sub.space_before = Pt(2)
    p_sub.space_after = Pt(6)

    for l_name, l_script, l_fert in lang_list:
        p_l = tf.add_paragraph()
        p_l.text = f"• {l_name}\n   {l_script} | Subword Fertility: {l_fert}"
        p_l.font.size = Pt(11)
        p_l.font.color.rgb = TEXT_BODY_DARK
        p_l.space_before = Pt(4)

add_footer(slide9, 9)
set_speaker_notes(slide9, """
[SLIDE 9: 27-LANGUAGE TYPOLOGICAL PANEL - 1 MINUTE]
Table 2 displays our 27-language typological panel, designed based on the resource taxonomy of Joshi et al. (2020) and covering 9 script families:

Notice the third column in each card: Subword Fertility relative to English.
Khmer requires 3.20x tokens, Lao requires 3.10x, and Kannada requires 3.03x tokens to express the identical semantic content that English expresses in 1.00x tokens.
This demonstrates why equalizing sentence count is fundamentally invalid, and why our token-budget equalization protocol is essential.
Also notice that our low-resource tier contains Latin script languages (Yoruba, Sundanese, Igbo, Hausa) as well as non-Latin scripts (Dravidian, Ethiopic, Khmer, Lao), allowing us to disentangle script from resource availability.
""")


# ==============================================================================
# SLIDE 10: SECTION DIVIDER - RESULTS
# ==============================================================================
slide10 = prs.slides.add_slide(blank_layout)
set_slide_background(slide10, BG_NAVY_DARK)

add_card(slide10, Inches(1.5), Inches(2.2), Inches(10.333), Inches(3.0), RGBColor(0x22, 0x22, 0x38), border_color=ACCENT_CORAL, border_pt=2)
tb10 = slide10.shapes.add_textbox(Inches(1.8), Inches(2.6), Inches(9.7), Inches(2.2))
tf10 = tb10.text_frame
tf10.word_wrap = True

p_div_tag = tf10.paragraphs[0]
p_div_tag.text = "SECTION 03"
p_div_tag.font.size = Pt(13)
p_div_tag.font.bold = True
p_div_tag.font.color.rgb = ACCENT_CORAL

p_div_t = tf10.add_paragraph()
p_div_t.text = "Empirical Discoveries & Analysis"
p_div_t.font.size = Pt(36)
p_div_t.font.bold = True
p_div_t.font.color.rgb = TEXT_LIGHT
p_div_t.space_before = Pt(6)

p_div_s = tf10.add_paragraph()
p_div_s.text = "Full Production GPU Run on Ada Cluster • 1,996 Selective Features • Confirmatory Decisions"
p_div_s.font.size = Pt(18)
p_div_s.font.color.rgb = RGBColor(0xC0, 0xD0, 0xE4)
p_div_s.space_before = Pt(8)

add_footer(slide10, 10, is_dark=True)
set_speaker_notes(slide10, """
[SLIDE 10: SECTION DIVIDER - 15 SECONDS]
We now turn to our empirical findings, based on our production GPU run on node gnode004 of the Ada cluster.
""")


# ==============================================================================
# SLIDE 11: 27-LANGUAGE SELECTIVITY LANDSCAPE
# ==============================================================================
slide11 = prs.slides.add_slide(blank_layout)
set_slide_background(slide11, BG_WARM_WHITE)
add_header(slide11, "Language Feature Allocation: Low-Resource Languages Claim Largest Subspace", "Empirical Findings")

fig2_path = os.path.join(FIGURES_DIR, "fig2_selectivity_populations.png")
if os.path.exists(fig2_path):
    slide11.shapes.add_picture(fig2_path, Inches(0.7), Inches(1.5), Inches(7.6))

# Right Column: Subspace Distribution Callouts
add_card(slide11, Inches(8.55), Inches(1.5), Inches(4.08), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide11, Inches(8.55), Inches(1.5), Inches(5.2), color=ACCENT_CORAL)

tb11_r = slide11.shapes.add_textbox(Inches(8.8), Inches(1.7), Inches(3.6), Inches(4.8))
tf11_r = tb11_r.text_frame
tf11_r.word_wrap = True

p = tf11_r.paragraphs[0]
p.text = "Subspace Allocation Breakdown"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_CORAL

stat_cards = [
    ("Total Selective Features", "1,996", "Out of 7,306 active SAE features (27.32%), 1,996 pass the shuffled null threshold (S ≥ 3.000).", ACCENT_BLUE),
    ("Low-Resource Subspace", "914 (45.79%)", "The LARGEST dedicated subspace! Underrepresented languages form isolated, dedicated directions.", ACCENT_CORAL),
    ("High-Resource Subspace", "685 (34.32%)", "English leads with 229 features; European Latin languages share dense polysemantic features.", ACCENT_TEAL),
    ("Mid-Resource Subspace", "397 (19.89%)", "Turkish (67), Thai (67), Tamil (59), Vietnamese (43), Hindi (34), Bengali (34).", ACCENT_PURPLE)
]

for s_label, s_val, s_sub, s_col in stat_cards:
    p_lbl = tf11_r.add_paragraph()
    p_lbl.text = s_label.upper()
    p_lbl.font.size = Pt(10)
    p_lbl.font.bold = True
    p_lbl.font.color.rgb = s_col
    p_lbl.space_before = Pt(8)

    p_v = tf11_r.add_paragraph()
    p_v.text = s_val
    p_v.font.size = Pt(20)
    p_v.font.bold = True
    p_v.font.color.rgb = TEXT_TITLE_DARK

    p_s = tf11_r.add_paragraph()
    p_s.text = s_sub
    p_s.font.size = Pt(10.5)
    p_s.font.color.rgb = TEXT_MUTED

add_footer(slide11, 11)
set_speaker_notes(slide11, """
[SLIDE 11: SELECTIVITY LANDSCAPE - 1.5 MINUTES]
Figure 2 shows a key empirical finding from our study:

Across the 27 languages on FLORES dev, we isolate exactly 1,996 language-selective features exceeding our shuffled null threshold of 3.000:
- High-Resource: 685 features (34.3%)
- Mid-Resource: 397 features (19.9%)
- Low-Resource: 914 features (45.8%)

Low-resource languages claim the LARGEST selective feature subspace in the entire model.
Why does this happen? High-resource languages share rich, overlapping representations from pretraining. In contrast, underrepresented languages and distinct scripts (like Yoruba with 216 features, Lao with 180, and Khmer with 153) are pushed into isolated, dedicated directions.
""")


# ==============================================================================
# SLIDE 12: SANITY BENCHMARK & REPLICATION GATE
# ==============================================================================
slide12 = prs.slides.add_slide(blank_layout)
set_slide_background(slide12, BG_WARM_WHITE)
add_header(slide12, "Pipeline Validation: Replicating Known Quantization Dynamics", "Validation Sweeps")

# Left Column: RTN Monotonic Sweep Table
add_card(slide12, Inches(0.7), Inches(1.5), Inches(5.8), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide12, Inches(0.7), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb12_l = slide12.shapes.add_textbox(Inches(0.95), Inches(1.65), Inches(5.3), Inches(0.85))
tf12_l = tb12_l.text_frame
tf12_l.word_wrap = True

p = tf12_l.paragraphs[0]
p.text = "RTN Quantization Benchmark Sweep (Layer 12)"
p.font.size = Pt(16.5)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

p_sub = tf12_l.add_paragraph()
p_sub.text = "WikiText-2 benchmark, 2,048 tokens, 10,436 active baseline features."
p_sub.font.size = Pt(11)
p_sub.font.color.rgb = TEXT_MUTED
p_sub.space_before = Pt(2)

table12_headers = ["Precision", "Modules", "Survived (r≥0.90)", "Damaged (r≤0.50)", "Median r"]
table12_data = [
    ["INT8", "182", "99.03%", "0.00%", "1.0000"],
    ["INT7", "182", "98.28%", "0.00%", "1.0000"],
    ["INT6", "182", "94.31%", "0.05%", "0.9973"],
    ["INT5", "182", "82.37%", "0.35%", "0.9849"],
    ["INT4", "182", "60.40%", "5.29%", "0.9505"]
]
table12_widths = [Inches(1.0), Inches(0.8), Inches(1.3), Inches(1.3), Inches(0.9)]
add_styled_table(slide12, Inches(0.95), Inches(2.65), Inches(5.3), Inches(3.8),
                 table12_headers, table12_data, col_widths=table12_widths,
                 header_bg=ACCENT_BLUE, font_size=10.5)


# Right Column: Four Sanity Milestones Passed
add_card(slide12, Inches(6.8), Inches(1.5), Inches(5.8), Inches(5.2), CARD_BG_TEAL)
add_accent_pillar(slide12, Inches(6.8), Inches(1.5), Inches(5.2), color=ACCENT_TEAL)

tb12_r = slide12.shapes.add_textbox(Inches(7.1), Inches(1.7), Inches(5.3), Inches(4.8))
tf12_r = tb12_r.text_frame
tf12_r.word_wrap = True

p = tf12_r.paragraphs[0]
p.text = "Pre-Flight Validation Milestones"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_TEAL

milestones = [
    ("✓ Kannada-English Pilot (W0)",
     "Found 1,035 Kannada and 1,918 English selective features; verified 3.03× tokenizer fertility disparity (3,233 vs. 1,066 tokens for 40 sentences)."),
    ("✓ 4-Language Cross-Script Check",
     "Tested English, Hindi, Kannada, and Telugu across 6 pairs; confirmed distinct selective feature populations in every pair."),
    ("✓ Replicated Monotonic Degradation",
     "Our PyTorch RTN reproduces Duan (2026): INT8 is near-lossless (99.03% survival), while INT4 triggers severe feature damage (5.29%)."),
    ("✓ Zero-Leakage CPU Weight Caching",
     "Staging original fp16 weights on CPU and restoring them after each precision pass completely prevents cumulative quantization error.")
]

for m_t, m_d in milestones:
    p_t = tf12_r.add_paragraph()
    p_t.text = m_t
    p_t.font.size = Pt(12.5)
    p_t.font.bold = True
    p_t.font.color.rgb = ACCENT_TEAL
    p_t.space_before = Pt(8)

    p_d = tf12_r.add_paragraph()
    p_d.text = m_d
    p_d.font.size = Pt(11)
    p_d.font.color.rgb = TEXT_BODY_DARK
    p_d.space_before = Pt(2)

add_footer(slide12, 12)
set_speaker_notes(slide12, """
[SLIDE 12: SANITY BENCHMARK & REPLICATION GATE - 1 MINUTE]
Before running the full 27-language evaluation, we validated our setup with rigorous sanity checks:

On the left is our quantization sweep on Gemma-2-2B Layer 12 across 182 linear modules:
- At INT8, 99.03% of features survive with a median Pearson r of 1.0000.
- At INT6, survival drops to 94.31%.
- At INT4, survival drops to 60.40%, and 5.29% of features are severely damaged (r <= 0.50).
This monotonic curve replicates the dynamics reported by Duan (2026), confirming our custom fake-quantization module is accurate.

On the right, we verified bidirectional feature selectivity in our Kannada-English pilot and 4-language cross-script checks, ensuring full confidence before the large GPU run.
""")


# ==============================================================================
# SLIDE 13: RQ1 FINDINGS - FEATURE-TYPE SURVIVAL
# ==============================================================================
slide13 = prs.slides.add_slide(blank_layout)
set_slide_background(slide13, BG_WARM_WHITE)
add_header(slide13, "RQ1 Findings: Language-Specific vs. Universal Feature Survival", "Confirmatory Analysis: RQ1")

fig3_path = os.path.join(FIGURES_DIR, "fig3_rq1_selective_vs_universal_survival.png")
if os.path.exists(fig3_path):
    slide13.shapes.add_picture(fig3_path, Inches(0.7), Inches(1.5), Inches(7.2))

# Right Column: Empirical Comparison & Statistical Decisions
add_card(slide13, Inches(8.15), Inches(1.5), Inches(4.48), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide13, Inches(8.15), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb13_r = slide13.shapes.add_textbox(Inches(8.4), Inches(1.7), Inches(4.0), Inches(4.8))
tf13_r = tb13_r.text_frame
tf13_r.word_wrap = True

p = tf13_r.paragraphs[0]
p.text = "Empirical Results for RQ1"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

p_sub = tf13_r.add_paragraph()
p_sub.text = "Tested on held-out FLORES devtest tokens, matched by firing-rate quintile."
p_sub.font.size = Pt(11)
p_sub.font.color.rgb = TEXT_MUTED
p_sub.space_before = Pt(2)

rq1_blocks = [
    ("INT7 Quantization Regime",
     "• Language-Selective Survival: 96.30% (130 / 135 features)\n• Matched Universal Controls: 99.15% (116 / 117 features)\n• Difference: 2.85 percentage points lower survival\n• Two-tailed Fisher Exact: p = 0.1390 (Holm threshold α_adj = 0.0125)\n• Decision: Fail to Reject Null (Directional difference only)",
     ACCENT_BLUE),
    ("INT6 Quantization Regime",
     "• Language-Selective Survival: 94.07% (127 / 135 features)\n• Matched Universal Controls: 94.87% (111 / 117 features)\n• Difference: 0.80 percentage points lower survival\n• Two-tailed Fisher Exact: p = 0.7828 (Holm threshold α_adj = 0.0250)\n• Decision: Fail to Reject Null",
     ACCENT_CORAL),
    ("Scientific Takeaway",
     "Language-specific features show a slight downward survival trend in both regimes. However, under Holm-Bonferroni correction, the survival gap is small and not statistically significant once firing rate is controlled.",
     TEXT_BODY_DARK)
]

for b_t, b_d, b_c in rq1_blocks:
    p_t = tf13_r.add_paragraph()
    p_t.text = b_t
    p_t.font.size = Pt(13)
    p_t.font.bold = True
    p_t.font.color.rgb = b_c
    p_t.space_before = Pt(8)

    p_d = tf13_r.add_paragraph()
    p_d.text = b_d
    p_d.font.size = Pt(11)
    p_d.font.color.rgb = TEXT_BODY_DARK
    p_d.space_before = Pt(2)

add_footer(slide13, 13)
set_speaker_notes(slide13, """
[SLIDE 13: RQ1 FINDINGS - 1.5 MINUTES]
Figure 3 presents our findings for RQ1, comparing language-selective features against universal controls matched by firing-rate quintile:

At INT7:
- Language-selective features survive at 96.30% (130 of 135 features).
- Firing-rate matched universal controls survive at 99.15% (116 of 117 features).
- That is a 2.85 percentage-point lower survival rate. The Fisher exact test p-value is 0.1390.

At INT6:
- Language-selective features survive at 94.07% (127 of 135).
- Matched universal controls survive at 94.87% (111 of 117).
- The survival gap narrows to 0.80 percentage points (p = 0.7828).

Statistical Decision: Under step-down Holm-Bonferroni correction, we fail to reject the null hypothesis.
While selective features show a slight downward trend, the difference is not statistically significant at Layer 12 once firing frequency is held constant.
""")


# ==============================================================================
# SLIDE 14: RQ2 FINDINGS - RESOURCE-TIER DISPARITY & CONTINUOUS DRIFT
# ==============================================================================
slide14 = prs.slides.add_slide(blank_layout)
set_slide_background(slide14, BG_WARM_WHITE)
add_header(slide14, "RQ2 Findings: Uniform Feature Survival but Monotonic Continuous Drift", "Confirmatory Analysis: RQ2")

fig4_path = os.path.join(FIGURES_DIR, "fig4_rq2_tier_survival.png")
if os.path.exists(fig4_path):
    slide14.shapes.add_picture(fig4_path, Inches(0.7), Inches(1.5), Inches(7.2))

# Right Column: The Nuanced Dual-Level Discovery
add_card(slide14, Inches(8.15), Inches(1.5), Inches(4.48), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide14, Inches(8.15), Inches(1.5), Inches(5.2), color=ACCENT_CORAL)

tb14_r = slide14.shapes.add_textbox(Inches(8.4), Inches(1.7), Inches(4.0), Inches(4.8))
tf14_r = tb14_r.text_frame
tf14_r.word_wrap = True

p = tf14_r.paragraphs[0]
p.text = "A Nuanced Two-Level Finding"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_CORAL

rq2_blocks = [
    ("Level 1: Categorical Survival (r ≥ 0.90)",
     "• INT7: High-Resource (95.56%, 43/45) == Low-Resource (95.56%, 43/45)\n  Two-tailed p = 1.0000 (Holm threshold α_adj = 0.0500)\n• INT6: High (93.33%, 42/45) vs. Low (91.11%, 41/45)\n  Difference = 2.22 percentage points, p = 0.6939\n• Decision: Fail to Reject Null across resource tiers.",
     ACCENT_BLUE),
    ("Level 2: Continuous Activation Fidelity Drift",
     "Examining continuous Pearson correlation reveals steady geometric drift:\n\n• INT7 Median Pearson r:\n  High: 0.9990  →  Mid: 0.9957  →  Low: 0.9892\n• INT6 Median Pearson r:\n  High: 0.9958  →  Mid: 0.9915  →  Low: 0.9748",
     ACCENT_CORAL),
    ("Core Scientific Implication",
     "Layer-12 features survive quantization regardless of resource tier. However, low-resource representations experience subtle geometric noise that can accumulate across layers.",
     TEXT_BODY_DARK)
]

for b_t, b_d, b_c in rq2_blocks:
    p_t = tf14_r.add_paragraph()
    p_t.text = b_t
    p_t.font.size = Pt(12.5)
    p_t.font.bold = True
    p_t.font.color.rgb = b_c
    p_t.space_before = Pt(8)

    p_d = tf14_r.add_paragraph()
    p_d.text = b_d
    p_d.font.size = Pt(11)
    p_d.font.color.rgb = TEXT_BODY_DARK
    p_d.space_before = Pt(2)

add_footer(slide14, 14)
set_speaker_notes(slide14, """
[SLIDE 14: RQ2 FINDINGS - 1.5 MINUTES]
Figure 4 presents our findings for RQ2, comparing feature survival across High, Mid, and Low resource tiers.
This reveals a crucial, nuanced finding on two levels:

Level 1: Categorical Survival (r >= 0.90).
At INT7, High-resource and Low-resource features survive at the EXACT same rate: 95.56% each (43 of 45 features, p = 1.0000).
At INT6, Low-resource features drop slightly to 91.11% while High-resource features survive at 93.33%—a small 2.22 percentage-point difference (p = 0.6939).
Categorically, Layer-12 selective features remain remarkably robust across all tiers.

Level 2: Continuous Activation Fidelity.
When we look at median Pearson r:
- Under INT7: High (0.9990) -> Mid (0.9957) -> Low (0.9892).
- Under INT6: High (0.9958) -> Mid (0.9915) -> Low (0.9748).
There is a clear, steady decline in continuous representation fidelity from high to low resource languages. The features pass the 0.90 threshold, but low-resource circuits experience measurably more geometric noise.
""")


# ==============================================================================
# SLIDE 15: ASSOCIATIONAL BEHAVIORAL LINK
# ==============================================================================
slide15 = prs.slides.add_slide(blank_layout)
set_slide_background(slide15, BG_WARM_WHITE)
add_header(slide15, "Behavioral Grounding: Feature Damage vs. Language Loss Increase", "Behavioral Grounding")

fig5_path = os.path.join(FIGURES_DIR, "fig5_behavioral_loss_link.png")
if os.path.exists(fig5_path):
    slide15.shapes.add_picture(fig5_path, Inches(0.7), Inches(1.5), Inches(7.2))

# Right Column: Behavioral Analysis
add_card(slide15, Inches(8.15), Inches(1.5), Inches(4.48), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide15, Inches(8.15), Inches(1.5), Inches(5.2), color=ACCENT_TEAL)

tb15_r = slide15.shapes.add_textbox(Inches(8.4), Inches(1.7), Inches(4.0), Inches(4.8))
tf15_r = tb15_r.text_frame
tf15_r.word_wrap = True

p = tf15_r.paragraphs[0]
p.text = "Connecting Feature Damage to Model Loss"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_TEAL

link_points = [
    ("Observed Correlation",
     "• Spearman Rank Correlation: ρ = +0.58, p = 0.001\n• Linear Regression Fit: ΔL_ℓ = 0.25 × (Damaged Fraction) + C\n• A higher fraction of damaged language-selective features (r ≤ 0.50) strongly predicts next-token cross-entropy loss increase.",
     ACCENT_TEAL),
    ("Functional Relevance",
     "Unlike broad monolithic feature counts that often decouple from performance, language-selective feature damage directly tracks language loss increases.\nThese selective features represent functionally meaningful language circuits.",
     ACCENT_BLUE),
    ("Note on Causality (Viva Note)",
     "This finding establishes a clear correlation, not direct causality. In Phase 2, we will use directional zero-ablation and activation steering to test direct causal impact.",
     ACCENT_CORAL)
]

for l_t, l_d, l_c in link_points:
    p_t = tf15_r.add_paragraph()
    p_t.text = l_t
    p_t.font.size = Pt(13)
    p_t.font.bold = True
    p_t.font.color.rgb = l_c
    p_t.space_before = Pt(8)

    p_d = tf15_r.add_paragraph()
    p_d.text = l_d
    p_d.font.size = Pt(11)
    p_d.font.color.rgb = TEXT_BODY_DARK
    p_d.space_before = Pt(2)

add_footer(slide15, 15)
set_speaker_notes(slide15, """
[SLIDE 15: BEHAVIORAL LOSS LINK - 1 MINUTE]
Figure 5 checks whether internal feature damage actually relates to model performance drops.
We compare the fraction of damaged language-selective features (r <= 0.50) against the increase in next-token cross-entropy loss: Delta L = L_quant - L_FP16.

We observe a clear, statistically significant correlation: Spearman rho = +0.58, p = 0.001.
Languages whose selective circuits suffer more feature damage experience larger loss increases.
This demonstrates that these language-selective features are functionally meaningful circuits tied to text generation.

Viva defense note: As emphasized in our paper, this correlation shows an association, not causal proof. We will perform causal zero-ablation and steering experiments in Phase 2.
""")


# ==============================================================================
# SLIDE 16: KEY DISCOVERY - MECHANISM LOCALIZATION
# ==============================================================================
slide16 = prs.slides.add_slide(blank_layout)
set_slide_background(slide16, BG_WARM_WHITE)
add_header(slide16, "Core Takeaway: Localizing the Multilingual Quantization Bottleneck", "Synthesis & Theoretical Takeaway")

# Top Big Hero Card: The Scientific Value of the Null
add_card(slide16, Inches(0.7), Inches(1.5), Inches(11.933), Inches(2.2), CARD_BG_CORAL)
add_accent_pillar(slide16, Inches(0.7), Inches(1.5), Inches(2.2), color=ACCENT_CORAL)

tb16_top = slide16.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(11.4), Inches(1.9))
tf16_top = tb16_top.text_frame
tf16_top.word_wrap = True

p = tf16_top.paragraphs[0]
p.text = "THE VALUE OF THE NULL RESULT: WHERE DOES MULTILINGUAL DAMAGE OCCUR?"
p.font.size = Pt(15)
p.font.bold = True
p.font.color.rgb = ACCENT_CORAL

p_body = tf16_top.add_paragraph()
p_body.text = "Failing to reject the categorical null hypothesis for RQ2 (p = 1.0000 at INT7, p = 0.6939 at INT6) provides a crucial, pre-registered insight:\n\nThe severe multilingual performance drops reported in past work (Marchisio et al., Marie & Fujita) are NOT caused by the destruction of language-specific residual features at Layer 12. Instead, this localizes the main bottleneck UPSTREAM: to tokenizer fertility expansion and input embedding lookup noise."
p_body.font.size = Pt(13)
p_body.font.color.rgb = TEXT_TITLE_DARK
p_body.space_before = Pt(4)


# Three Core Implication Cards Below
impl_cards = [
    ("Layer 12 Features Are Resilient",
     "Over 91% of language features survive even under INT6 across ALL 27 languages.\nDeep transformer residual streams preserve language identity remarkably well under weight quantization.",
     ACCENT_BLUE, CARD_BG_BLUE),
    ("The Bottleneck is Upstream",
     "Tokenizers expand non-Latin text by up to 3.2× (Khmer) and 3.03× (Kannada), creating longer token sequences, higher memory load, and compounding attention errors.\nUnquantized embedding lookups amplify low-frequency vocabulary noise.",
     ACCENT_CORAL, CARD_BG_WHITE),
    ("Continuous Drift Compounds",
     "While features pass the 0.90 survival threshold, continuous fidelity drops steadily: High 0.9990 → Low 0.9748.\nThis subtle geometric noise accumulates across all 26 model layers, driving behavioral loss.",
     ACCENT_TEAL, CARD_BG_TEAL)
]

for idx, (i_title, i_desc, i_color, i_bg) in enumerate(impl_cards):
    x_pos = Inches(0.7 + idx * 4.05)
    add_card(slide16, x_pos, Inches(3.95), Inches(3.85), Inches(2.8), i_bg)
    add_accent_pillar(slide16, x_pos, Inches(3.95), Inches(2.8), color=i_color)

    tb = slide16.shapes.add_textbox(x_pos + Inches(0.2), Inches(4.1), Inches(3.5), Inches(2.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = i_title
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = i_color

    p_d = tf.add_paragraph()
    p_d.text = i_desc
    p_d.font.size = Pt(12)
    p_d.font.color.rgb = TEXT_BODY_DARK
    p_d.space_before = Pt(8)

add_footer(slide16, 16)
set_speaker_notes(slide16, """
[SLIDE 16: MECHANISM LOCALIZATION - 1.5 MINUTES]
THIS IS THE CENTRAL TAKEAWAY OF OUR VIVA DEFENSE.

In scientific research, a carefully controlled null result is just as valuable as a positive result.
Past black-box literature showed that quantization degrades low-resource languages, leading many to assume that quantization must be destroying low-resource representations in the model's residual stream.

Our pre-registered audit shows this is not what happens at Layer 12:
- Selective features across all resource tiers survive at over 91% to 95%.
- Categorical survival is identical between English and Kannada (p = 1.0000).

This localizes the primary vulnerability UPSTREAM:
1. Subword tokenization fertility: Non-Latin words are split into up to 3x more tokens, causing sequence elongation and attention dispersion.
2. Input embedding lookups: Rare tokens suffer higher embedding noise.
3. Subtle continuous geometric drift (r dropping from 0.9990 to 0.9748) accumulates across all 26 transformer layers.
""")


# ==============================================================================
# SLIDE 17: CONFIRMATORY HYPOTHESIS TESTING SUMMARY
# ==============================================================================
slide17 = prs.slides.add_slide(blank_layout)
set_slide_background(slide17, BG_WARM_WHITE)
add_header(slide17, "Statistical Summary & Pre-Registered Decisions", "Confirmatory Framework")

# Top: Formal Hypothesis Decision Table
add_card(slide17, Inches(0.7), Inches(1.45), Inches(11.933), Inches(2.6), CARD_BG_WHITE)
add_accent_pillar(slide17, Inches(0.7), Inches(1.45), Inches(2.6), color=ACCENT_BLUE)

tb17_top = slide17.shapes.add_textbox(Inches(0.95), Inches(1.52), Inches(11.4), Inches(0.4))
tf17_top = tb17_top.text_frame
tf17_top.word_wrap = True
p = tf17_top.paragraphs[0]
p.text = "Pre-Registered Confirmatory Family (Step-down Holm-Bonferroni, α = 0.05)"
p.font.size = Pt(15.5)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

h17_headers = ["Hypothesis", "Contrast Tested", "Selective", "Universal / High", "p-value", "Holm α_adj", "Decision"]
h17_data = [
    ["H1 (INT7)", "Feature-Type Survival", "96.30% (n=135)", "99.15% (n=117)", "0.1390", "0.0125", "Fail to Reject Null"],
    ["H2 (INT6)", "Feature-Type Survival", "94.07% (n=135)", "94.87% (n=117)", "0.7828", "0.0250", "Fail to Reject Null"],
    ["H3 (INT7)", "High vs Low Resource Tier", "95.56% (n=45)", "95.56% (n=45)", "1.0000", "0.0500", "Fail to Reject Null"],
    ["H3 (INT6)", "High vs Low Resource Tier", "91.11% (n=45)", "93.33% (n=45)", "0.6939", "0.0500", "Fail to Reject Null"]
]
h17_widths = [Inches(1.3), Inches(2.5), Inches(1.6), Inches(1.8), Inches(1.1), Inches(1.3), Inches(1.8)]
add_styled_table(slide17, Inches(0.95), Inches(1.95), Inches(11.4), Inches(1.9),
                 h17_headers, h17_data, col_widths=h17_widths, header_bg=ACCENT_BLUE, font_size=10.0)


# Bottom: Continuous Median Pearson r Table
add_card(slide17, Inches(0.7), Inches(4.25), Inches(11.933), Inches(2.55), CARD_BG_TEAL)
add_accent_pillar(slide17, Inches(0.7), Inches(4.25), Inches(2.55), color=ACCENT_TEAL)

tb17_bot = slide17.shapes.add_textbox(Inches(0.95), Inches(4.35), Inches(11.4), Inches(0.4))
tf17_bot = tb17_bot.text_frame
tf17_bot.word_wrap = True
p = tf17_bot.paragraphs[0]
p.text = "Continuous Activation Fidelity: Median Pearson r Across Resource Tiers"
p.font.size = Pt(15.5)
p.font.bold = True
p.font.color.rgb = ACCENT_TEAL

cont17_headers = ["Resource Tier", "INT7 Features", "INT7 Median Pearson r", "INT6 Features", "INT6 Median Pearson r", "Fidelity Trend"]
cont17_data = [
    ["High-Resource", "n = 45", "0.9990", "n = 45", "0.9958", "Highest geometric fidelity"],
    ["Mid-Resource",  "n = 45", "0.9957", "n = 45", "0.9915", "Moderate activation drift"],
    ["Low-Resource",  "n = 45", "0.9892", "n = 45", "0.9748", "Monotonic geometric decay (Compounding)"]
]
cont17_widths = [Inches(1.8), Inches(1.4), Inches(2.2), Inches(1.4), Inches(2.2), Inches(2.4)]
add_styled_table(slide17, Inches(0.95), Inches(4.8), Inches(11.4), Inches(1.8),
                 cont17_headers, cont17_data, col_widths=cont17_widths, header_bg=ACCENT_TEAL, font_size=10.5)

add_footer(slide17, 17)
set_speaker_notes(slide17, """
[SLIDE 17: STATISTICAL SUMMARY - 1 MINUTE]
Table 3 in our paper provides the formal statistical decisions under our pre-registered framework:
- Tests H1 and H2 evaluate Feature-Type Survival. Both fail to reject the null under Holm-Bonferroni correction.
- Test H3 evaluates Resource-Tier Disparity. It fails to reject the null at both INT7 (p = 1.0000) and INT6 (p = 0.6939).

The bottom table highlights the continuous geometric nuance:
Notice that at INT7, the median Pearson r decreases monotonically from 0.9990 in High, to 0.9957 in Mid, to 0.9892 in Low.
At INT6, it drops from 0.9958 in High, to 0.9915 in Mid, to 0.9748 in Low.
Low-resource language circuits are subjected to monotonically higher activation noise, even though their features remain largely active.
""")


# ==============================================================================
# SLIDE 18: CONCRETE TIMELINE & TEAM MATRIX
# ==============================================================================
slide18 = prs.slides.add_slide(blank_layout)
set_slide_background(slide18, BG_WARM_WHITE)
add_header(slide18, "Concrete Timeline to Final Submission & Team Contribution Matrix", "Execution Plan")

# Left Column: Weekly Roadmap
add_card(slide18, Inches(0.7), Inches(1.5), Inches(6.8), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide18, Inches(0.7), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb18_l = slide18.shapes.add_textbox(Inches(0.95), Inches(1.7), Inches(6.3), Inches(4.8))
tf18_l = tb18_l.text_frame
tf18_l.word_wrap = True

p = tf18_l.paragraphs[0]
p.text = "Project Roadmap to Final Submission (Oct 31, 2026)"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

weeks = [
    ("W0–W1 (Sept 20–30)", "COMPLETE", ACCENT_TEAL,
     "Sanity sweeps, JumpReLU hook architecture, token-budget equalizer, initial paper draft."),
    ("W2 (Oct 1–7)", "COMPLETE", ACCENT_TEAL,
     "Full 27-language selectivity extraction on GPU; 50-iteration shuffled null calibration (1,996 features)."),
    ("W3 (Oct 8–14)", "COMPLETE (CURRENT)", ACCENT_TEAL,
     "Held-out devtest survival (INT7/INT6) with quintile controls, Holm-Bonferroni testing, Mid-Submission Viva."),
    ("W4 (Oct 15–21)", "SCHEDULED", ACCENT_CORAL,
     "Mixed-effects regression modeling (script family random effects), causal zero-ablation experiments."),
    ("W5 (Oct 22–28)", "SCHEDULED", ACCENT_BLUE,
     "Cross-model replication on Llama-3.2-1B with Llama Scope; FaithfulSAE architecture comparison."),
    ("W6 (Oct 29–31)", "SCHEDULED", ACCENT_PURPLE,
     "Reproducibility audit, final camera-ready paper polish, packaging AlwaysLate-Final.zip.")
]

for w_name, w_stat, w_col, w_desc in weeks:
    p_w = tf18_l.add_paragraph()
    p_w.text = f"{w_name} — [{w_stat}]"
    p_w.font.size = Pt(12)
    p_w.font.bold = True
    p_w.font.color.rgb = w_col
    p_w.space_before = Pt(6)

    p_wd = tf18_l.add_paragraph()
    p_wd.text = w_desc
    p_wd.font.size = Pt(10.5)
    p_wd.font.color.rgb = TEXT_BODY_DARK
    p_wd.space_before = Pt(1)


# Right Column: Team Roles & Responsibilities
add_card(slide18, Inches(7.8), Inches(1.5), Inches(4.833), Inches(5.2), CARD_BG_BLUE)
add_accent_pillar(slide18, Inches(7.8), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb18_r = slide18.shapes.add_textbox(Inches(8.05), Inches(1.7), Inches(4.35), Inches(4.8))
tf18_r = tb18_r.text_frame
tf18_r.word_wrap = True

p = tf18_r.paragraphs[0]
p.text = "Author Task Matrix & Responsibilities"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

team_tasks = [
    ("Hemang Joshi", "SAE Architecture & Residual Hooks",
     "JumpReLU loader, residual-stream hook interception, Gemma Scope latent projection, CPU caching logic."),
    ("Eashaan Thakur", "GPU Infrastructure & Quantization",
     "Ada cluster GPU job orchestration (gnode004), custom RTN fake-quantization module across 182 linear modules."),
    ("Shardul Joshi", "Statistical Suite & Paper Drafting",
     "Holm-Bonferroni correction framework, two-proportion Fisher tests, permutation testing, ACL LaTeX writeup."),
    ("Nikhita Ravi", "Data Pipeline & Behavioral Loss Link",
     "FLORES-200 token-budget equalization, cross-entropy loss degradation analysis (ΔL_ℓ), 300 DPI publication figures.")
]

for a_n, a_r, a_d in team_tasks:
    p_an = tf18_r.add_paragraph()
    p_an.text = f"• {a_n} — {a_r}"
    p_an.font.size = Pt(12)
    p_an.font.bold = True
    p_an.font.color.rgb = ACCENT_BLUE
    p_an.space_before = Pt(6)

    p_ad = tf18_r.add_paragraph()
    p_ad.text = a_d
    p_ad.font.size = Pt(10.5)
    p_ad.font.color.rgb = TEXT_BODY_DARK
    p_ad.space_before = Pt(1)

add_footer(slide18, 18)
set_speaker_notes(slide18, """
[SLIDE 18: TIMELINE & TEAM MATRIX - 1 MINUTE]
Slide 18 details our concrete timeline to final submission on October 31, along with our team's division of labor:

As shown on the left:
Weeks 0 through 3 are 100% complete. We have successfully executed our full 27-language GPU production run, extracted 1,996 features, completed confirmatory hypothesis testing, and generated our 8-page ACL paper draft and viva slides.
For the second half of the project:
- Week 4: We implement mixed-effects regression controlling for script family as a random effect, and begin causal zero-ablation experiments.
- Week 5: We extend to cross-model replication on Llama-3.2-1B and test FaithfulSAE architectures.
- Week 6: Full reproducibility audit and packaging AlwaysLate-Final.zip.

On the right is our author contribution split, showing clear ownership across SAE modeling (Hemang), GPU execution and quantization (Eashaan), statistical testing and paper writing (Shardul), and data equalization and figures (Nikhita).
""")


# ==============================================================================
# SLIDE 19: CONTRIBUTIONS & SUMMARY
# ==============================================================================
slide19 = prs.slides.add_slide(blank_layout)
set_slide_background(slide19, BG_NAVY_DARK)

add_card(slide19, Inches(1.0), Inches(0.8), Inches(11.333), Inches(5.8), RGBColor(0x22, 0x22, 0x38), border_color=ACCENT_CORAL, border_pt=2)
tb19 = slide19.shapes.add_textbox(Inches(1.4), Inches(1.1), Inches(10.5), Inches(5.2))
tf19 = tb19.text_frame
tf19.word_wrap = True

p_c_tag = tf19.paragraphs[0]
p_c_tag.text = "CONCLUSION & SUMMARY"
p_c_tag.font.size = Pt(13)
p_c_tag.font.bold = True
p_c_tag.font.color.rgb = ACCENT_CORAL

p_c_t = tf19.add_paragraph()
p_c_t.text = "Summary of Core Contributions"
p_c_t.font.size = Pt(28)
p_c_t.font.bold = True
p_c_t.font.color.rgb = TEXT_LIGHT
p_c_t.space_before = Pt(4)

contribs = [
    "1. First Mechanistic PTQ Audit: Tested whether post-training quantization destroys language-specific internal SAE features.",
    "2. Rigorous Token-Budget Equalization: Designed a content-matched protocol on FLORES-200 that removes up to 3.2× tokenizer fertility bias across languages.",
    "3. Full 27-Language Production Run: Isolated 1,996 language-selective features across 9 scripts; found that low-resource languages claim the largest dedicated subspace (45.8%).",
    "4. Controlled Confirmatory Testing: Controlled for baseline firing rate (the Borobia confound), showing that selective features are directionally more fragile but statistically resilient at Layer 12.",
    "5. Upstream Mechanism Localization: Our pre-registered null result shows that multilingual degradation is driven upstream by tokenizer inflation and embeddings, not destroyed residual features."
]

for c_text in contribs:
    p_c = tf19.add_paragraph()
    p_c.text = c_text
    p_c.font.size = Pt(13)
    p_c.font.color.rgb = RGBColor(0xD0, 0xE0, 0xF4)
    p_c.space_before = Pt(8)

p_close = tf19.add_paragraph()
p_close.text = "Thank You! We Welcome Questions & Technical Discussion.\nCode & Artifacts: https://github.com/TH4KUR/always-late"
p_close.font.size = Pt(14)
p_close.font.bold = True
p_close.font.color.rgb = ACCENT_CORAL
p_close.space_before = Pt(14)

add_footer(slide19, 19, is_dark=True)
set_speaker_notes(slide19, """
[SLIDE 19: CONCLUSION - 1 MINUTE]
To conclude, our mid-submission delivers five concrete contributions:
1. We provide the first mechanistic interpretability audit linking post-training quantization to language-selective SAE circuits.
2. We design and validate a token-budget equalization protocol that eliminates subword fertility bias.
3. We execute a 27-language production run, showing that low-resource languages claim 45.8% of selective features.
4. We enforce strict firing-rate quintile controls following Borobia et al.
5. And most importantly, our pre-registered null result localizes the primary cause of multilingual quantization gaps upstream to subword tokenization and embeddings, ruling out residual-stream selective feature destruction.

Thank you for your time and feedback. We are now open for questions, and we have four technical backup slides prepared.
""")


# ==============================================================================
# SLIDE 20: BACKUP 1 - PER-LANGUAGE SELECTIVITY BREAKDOWN
# ==============================================================================
slide20 = prs.slides.add_slide(blank_layout)
set_slide_background(slide20, BG_WARM_WHITE)
add_header(slide20, "Backup 1: Detailed Per-Language Selective Feature Counts (27 Languages)", "Appendix: Typology")

fig_per_lang = os.path.join(FIGURES_DIR, "fig2_selective_features_per_language.png")
if os.path.exists(fig_per_lang):
    slide20.shapes.add_picture(fig_per_lang, Inches(0.7), Inches(1.5), Inches(11.933))

add_footer(slide20, 20)
set_speaker_notes(slide20, """
[BACKUP SLIDE 1: PER-LANGUAGE BREAKDOWN]
VIVA DEFENSE TRIGGER: "Why do low-resource languages have so many selective features?"
Answer:
Look at the distribution: English leads overall with 229 features, but Yoruba has 216, Lao has 180, and Khmer has 153 features.
In contrast, Ukrainian has only 19, Russian has 26, and French has 65.
This occurs because high-resource European languages share rich polysemantic representations in LLMs. But when a model encounters a low-resource language with distinct morphology or script (like Yoruba's diacritics or Khmer's syllabic script), it cannot easily map them to shared concepts. It is forced to allocate dedicated, isolated linear circuits.
""")


# ==============================================================================
# SLIDE 21: BACKUP 2 - SELECTIVITY DISTRIBUTION & FIRING RATE INTERACTION
# ==============================================================================
slide21 = prs.slides.add_slide(blank_layout)
set_slide_background(slide21, BG_WARM_WHITE)
add_header(slide21, "Backup 2: Selectivity Distribution & Firing Rate Interaction (The Borobia Confound)", "Appendix: Rigor")

fig_dist = os.path.join(FIGURES_DIR, "fig1_selectivity_distribution.png")
fig_rate = os.path.join(FIGURES_DIR, "fig4_selectivity_vs_firing_rate.png")

if os.path.exists(fig_dist):
    slide21.shapes.add_picture(fig_dist, Inches(0.7), Inches(1.5), Inches(5.8))
if os.path.exists(fig_rate):
    slide21.shapes.add_picture(fig_rate, Inches(6.8), Inches(1.5), Inches(5.8))

add_footer(slide21, 21)
set_speaker_notes(slide21, """
[BACKUP SLIDE 2: THE BOROBIA CONFOUND]
VIVA DEFENSE TRIGGER: "Why is firing-rate quintile matching necessary? Isn't comparing selective to all universal features sufficient?"
Answer:
On the left is our selectivity distribution, showing the 95th percentile cutoff at S(f) = 3.000.
On the right is the interaction between selectivity and baseline firing rate:
Notice that highly language-selective features inherently have lower overall firing rates across a general multilingual corpus because they only fire when their specific language is present.
Borobia et al. (2026) proved that rare features survive pruning significantly better than frequent ones (Spearman rho = -1.0 across 11 conditions).
Therefore, if you compare selective features to arbitrary universal features without controlling for firing frequency, you are comparing rare features against frequent features. Any survival difference would be confounded by rarity rather than language selectivity. Quintile matching eliminates this confound.
""")


# ==============================================================================
# SLIDE 22: BACKUP 3 - LITERATURE COMPARISON MATRIX (TABLE 1)
# ==============================================================================
slide22 = prs.slides.add_slide(blank_layout)
set_slide_background(slide22, BG_WARM_WHITE)
add_header(slide22, "Backup 3: Literature Comparison Matrix (Paper Table 1)", "Appendix: Literature")

add_card(slide22, Inches(0.7), Inches(1.5), Inches(11.933), Inches(5.2), CARD_BG_WHITE)
add_accent_pillar(slide22, Inches(0.7), Inches(1.5), Inches(5.2), color=ACCENT_BLUE)

tb22 = slide22.shapes.add_textbox(Inches(0.95), Inches(1.65), Inches(11.4), Inches(0.4))
tf22 = tb22.text_frame
tf22.word_wrap = True

p = tf22.paragraphs[0]
p.text = "Comprehensive Methodological Comparison Across Dimensions"
p.font.size = Pt(17)
p.font.bold = True
p.font.color.rgb = ACCENT_BLUE

lit_headers = ["Study", "SAE Audit", "Compression", "Multilingual", "Script-Balanced", "Selectivity", "Fertility Eq."]
lit_data = [
    ["Duan (2026)", "✓", "RTN Quant", "✗ (Monolingual)", "✗", "✗ (Monolithic)", "✗"],
    ["Borobia et al. (2026)", "✓", "Wanda/Mag Pruning", "✗ (Monolingual)", "✗", "✗ (Monolithic)", "✗"],
    ["Marchisio et al. (2024)", "✗", "PTQ (W8A8, W4)", "✓ (23 langs)", "✓", "✗ (Black-Box)", "✗"],
    ["Marie & Fujita (2025)", "✗", "AWQ, BnB, GGUF", "✓ (55 langs)", "✓", "✗ (Black-Box)", "✗"],
    ["Chimoto et al. (2026)", "✗", "GPTQ, AWQ", "✓ (Multilingual)", "✓", "✗ (Calibration)", "✗"],
    ["Soualhi (2026)", "✗", "4-bit NF4", "✓ (8 edge langs)", "✓", "✗ (Black-Box)", "✗"],
    ["Deng et al. (2025)", "✓", "✗ (Dense Only)", "✓ (10 langs)", "✓", "✓ (Selective)", "✗"],
    ["Sin et al. (2025)", "✓", "✗ (Dense Only)", "✓ (10 langs)", "✓", "Disparities", "✗"],
    ["Ours (Always Late)", "✓", "RTN Quant", "✓ (27 langs)", "✓ (9 scripts)", "✓ (Deng S(f))", "✓ (Budget B)"]
]

lit_widths = [Inches(2.5), Inches(1.2), Inches(1.9), Inches(1.7), Inches(1.4), Inches(1.4), Inches(1.3)]
add_styled_table(slide22, Inches(0.95), Inches(2.15), Inches(11.4), Inches(4.3),
                 lit_headers, lit_data, col_widths=lit_widths, header_bg=ACCENT_BLUE, font_size=10.0)

add_footer(slide22, 22)
set_speaker_notes(slide22, """
[BACKUP SLIDE 3: LITERATURE MATRIX]
VIVA DEFENSE TRIGGER: "What is your exact novel contribution compared to existing papers?"
Answer:
Look at Table 1:
- Duan and Borobia did mechanistic SAE audits under compression, but purely in English.
- Marchisio, Marie & Fujita, Chimoto, and Soualhi audited multilingual compression disparities, but treated models as black boxes.
- Deng and Sin analyzed language-selective SAE directions, but never touched compression or quantization.
- And NO prior paper controlled for tokenizer fertility bias.
Our work is the first to intersect all six dimensions.
""")


# ==============================================================================
# SLIDE 23: BACKUP 4 - PRE-REGISTERED EVALUATION PLAN MATRIX (TABLE 4)
# ==============================================================================
slide23 = prs.slides.add_slide(blank_layout)
set_slide_background(slide23, BG_WARM_WHITE)
add_header(slide23, "Backup 4: Pre-Registered Evaluation Plan Matrix (Paper Table 4)", "Appendix: Rigor")

eval_matrix_items = [
    ("RQ1: Feature Survival",
     "• Comparison: Language-Selective vs. Universal features\n• Survival Metric: Pearson correlation r(f) ≥ 0.90\n• Controls: Firing-rate quintile matching, equal token budget (B = 1,536)\n• Statistical Test: Two-proportion Fisher exact test (Holm-corrected)\n• Interpretation: Positive = Selective features break faster; Null = Selective features survive equally well.",
     ACCENT_BLUE),
    ("RQ2: Resource Disparity",
     "• Comparison: High, Mid, and Low resource tiers (Joshi et al., 2020)\n• Metrics: Per-language survival rate, continuous Pearson r\n• Controls: 9 script families balanced; 10,000-draw permutation test\n• Statistical Test: Two-tailed proportion test, one-sided permutation test\n• Interpretation: Positive = Low-resource circuits break faster; Null = Damage localizes upstream to tokenization.",
     ACCENT_CORAL),
    ("Associational Behavioral Link",
     "• Independent Variable: Damaged language-selective feature fraction (r ≤ 0.50)\n• Dependent Variable: Increase in next-token cross-entropy loss (ΔL_ℓ)\n• Controls: Overall feature damage, subword token fertility factor\n• Statistical Test: Spearman rank correlation (ρ), multivariable OLS regression\n• Interpretation: Positive = Feature damage tracks loss increase; Null = Features decouple from performance.",
     ACCENT_TEAL)
]

for idx, (em_title, em_content, em_color) in enumerate(eval_matrix_items):
    y_pos = Inches(1.5 + idx * 1.8)
    add_card(slide23, Inches(0.7), y_pos, Inches(11.933), Inches(1.65), CARD_BG_WHITE)
    add_accent_pillar(slide23, Inches(0.7), y_pos, Inches(1.65), color=em_color)

    tb = slide23.shapes.add_textbox(Inches(1.0), y_pos + Inches(0.12), Inches(11.4), Inches(1.45))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = em_title
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = em_color

    p_c = tf.add_paragraph()
    p_c.text = em_content
    p_c.font.size = Pt(11)
    p_c.font.color.rgb = TEXT_BODY_DARK
    p_c.space_before = Pt(4)

add_footer(slide23, 23)
set_speaker_notes(slide23, """
[BACKUP SLIDE 4: EVALUATION PLAN MATRIX]
VIVA DEFENSE TRIGGER: "Did you formulate your upstream localization conclusion after seeing the results (HARKing)?"
Answer:
Not at all. Table 4 in our paper shows our pre-registered evaluation plan matrix, formulated BEFORE running the GPU experiments.
Look at the Pre-Registered Interpretation branch for RQ2:
- Positive outcome: Low-resource features are more vulnerable.
- Null outcome: Damage localizes upstream to tokenization and embedding tables.
Both outcome branches were explicitly pre-specified, ensuring adherence to rigorous scientific methodology without post-hoc rationalization.
""")


# ==============================================================================
# SAVE PRESENTATION & MAKE CANONICAL COPIES
# ==============================================================================
prs.save(OUTPUT_PPTX_PATH)
shutil.copyfile(OUTPUT_PPTX_PATH, OUTPUT_PPTX_ALIAS)
shutil.copyfile(OUTPUT_PPTX_PATH, ROOT_PPTX_PATH)
shutil.copyfile(OUTPUT_PPTX_PATH, OUTPUT_PRESENTATIONS_PATH)
shutil.copyfile(OUTPUT_PPTX_PATH, OUTPUT_PRESENTATIONS_ALIAS)

print(f"[SUCCESS] Successfully generated presentation:")
print(f"   * Canonical:     {OUTPUT_PPTX_PATH}")
print(f"   * Presentations: {OUTPUT_PRESENTATIONS_PATH}")
print(f"   * Alias:         {OUTPUT_PPTX_ALIAS}")
print(f"   * Root copy:     {ROOT_PPTX_PATH}")
print(f"   * Total slides:  {len(prs.slides)}")
print(f"   * File size:     {os.path.getsize(OUTPUT_PPTX_PATH) / (1024*1024):.2f} MB")
