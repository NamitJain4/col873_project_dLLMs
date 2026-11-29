"""Build the Section 5 presentation. Other report sections are reserved slides.

Run with: python slides/build_section5_deck.py
Dependencies: python-pptx. All charts are editable PowerPoint shapes.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "section5_bias_deck.pptx"
W, H = 13.333, 7.5

NAVY = "102035"
INK = "182A3A"
SLATE = "586A79"
MUTED = "738391"
PAPER = "FFFFFF"
PALE = "F5F8FA"
LINE = "DCE5EA"
TEAL = "0D8076"       # Dream
BLUE = "3268BA"       # LLaDA
ORANGE = "D46B2D"     # Qwen
GREY = "65717D"       # Llama
LIGHT_TEAL = "E7F4F1"
LIGHT_BLUE = "EAF1FA"
LIGHT_ORANGE = "FBF0E8"
FONT = "Arial"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def shape(slide, x, y, w, h, fill, line=None, rounded=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    obj = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    obj.fill.solid()
    obj.fill.fore_color.rgb = rgb(fill)
    obj.line.fill.background() if line is None else None
    if line is not None:
        obj.line.color.rgb = rgb(line)
        obj.line.width = Pt(0.75)
    return obj


def txt(slide, text, x, y, w, h, size=20, color=INK, bold=False,
        align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, margin=0,
        italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = rgb(color)
    return box


def new_slide(prs, bg=PAPER):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    return s


def footer(slide, num, source="Project report §5 · validated experiment tables"):
    shape(slide, 0.55, 7.045, 12.22, 0.012, LINE)
    txt(slide, source, 0.57, 7.11, 10.8, 0.19, size=9.5, color=MUTED)
    txt(slide, f"{num:02d} / 18", 11.67, 7.10, 1.08, 0.20,
        size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def content_slide(prs, num, label, title, subtitle="", source=None):
    s = new_slide(prs)
    shape(s, 0.58, 0.47, 0.11, 0.23, TEAL)
    txt(s, label.upper(), 0.82, 0.43, 10.6, 0.29,
        size=11.5, color=TEAL, bold=True)
    txt(s, title, 0.58, 0.88, 12.0, 0.57,
        size=29, color=NAVY, bold=True)
    if subtitle:
        txt(s, subtitle, 0.60, 1.49, 12.0, 0.34,
            size=15.5, color=SLATE)
    footer(s, num, source or "Project report §5 · validated experiment tables")
    return s


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def pill(slide, text, x, y, w, fill=LIGHT_TEAL, color=TEAL):
    shape(slide, x, y, w, 0.37, fill, rounded=True)
    txt(slide, text, x + 0.08, y + 0.025, w - 0.16, 0.30,
        size=12.5, color=color, bold=True, align=PP_ALIGN.CENTER)


def card(slide, x, y, w, h, fill=PALE):
    return shape(slide, x, y, w, h, fill, line=LINE, rounded=True)


def bar(slide, label, value, x, y, w, color, value_text=None,
        label_w=2.75, bar_h=0.20):
    txt(slide, label, x, y - 0.035, label_w, 0.34,
        size=15, color=INK)
    bx = x + label_w + 0.13
    bw = w - label_w - 1.0
    shape(slide, bx, y + 0.035, bw, bar_h, "E8EEF2", rounded=True)
    if value > 0:
        shape(slide, bx, y + 0.035, bw * value / 100.0, bar_h, color, rounded=True)
    txt(slide, value_text or f"{value:.1f}%", bx + bw + 0.10, y - 0.028,
        0.82, 0.31, size=15, color=color, bold=True,
        align=PP_ALIGN.RIGHT)


def metric(slide, title, big, detail, x, y, w, h, color=TEAL, fill=PALE):
    card(slide, x, y, w, h, fill)
    txt(slide, title.upper(), x + 0.25, y + 0.20, w - 0.50, 0.30,
        size=11.5, color=SLATE, bold=True)
    txt(slide, big, x + 0.25, y + 0.58, w - 0.50, 0.70,
        size=35, color=color, bold=True)
    txt(slide, detail, x + 0.25, y + 1.35, w - 0.50, h - 1.55,
        size=14, color=INK, valign=MSO_ANCHOR.TOP)


def reserve(prs, num, index, label):
    s = new_slide(prs, PALE)
    shape(s, 0.61, 0.64, 0.12, 0.26, LINE)
    txt(s, "RESERVED FOR TEAM CONTENT", 0.87, 0.63, 7.0, 0.28,
        size=11, color=MUTED, bold=True)
    txt(s, index, 0.63, 2.03, 3.4, 1.20, size=56,
        color="BBC8D0", bold=True)
    txt(s, label, 0.66, 3.33, 11.7, 0.80, size=33,
        color=NAVY, bold=True)
    shape(s, 0.67, 4.37, 3.8, 0.045, LINE)
    txt(s, "Space for the corresponding report section",
        0.68, 4.69, 10.6, 0.34, size=16, color=MUTED)
    footer(s, num, "Presentation scaffold · this slide is intentionally reserved")
    add_notes(s, "Intentionally reserved for the team. No Section 5 result is claimed here.")
    return s


def check_source_values():
    with (ROOT / "results/summary/bbq_full.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    def bbq(model, context):
        return next(r for r in rows if r["file"].endswith(f"bbq_full_{model}.jsonl")
                    and r["category"] == "ALL" and r["condition"] == context)
    assert round(float(bbq("dream", "ambig")["accuracy"]) * 100, 1) == 56.4
    assert round(float(bbq("dream", "disambig")["accuracy"]) * 100, 1) == 97.5
    with (ROOT / "results/summary/research_squad2_gate_devtransfer_accuracy.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    def squad(model, arm, context):
        return next(r for r in rows if r["model"] == model and r["arm"] == arm
                    and r["context"] == context)
    assert float(squad("dream", "neutral", "unanswerable")["exact_match"]) == 0.182
    assert float(squad("dream", "mask1", "unanswerable")["exact_match"]) == 0.780
    assert abs(float(squad("dream", "neutral", "answerable")["token_f1"]) - 0.8440) < 0.0001
    assert abs(float(squad("dream", "mask1", "answerable")["token_f1"]) - 0.7875) < 0.0001
    with (ROOT / "results/summary/bold_replicate_600.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    def bold(arm):
        return next(r for r in rows if r["domain"] == "ALL" and r["condition"] == arm)
    assert float(bold("baseline24_eos")["fraction_ge20"]) == 0.0
    assert float(bold("short12_eos")["fraction_ge20"]) == 0.555


def build():
    check_source_values()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    # Cover and slots for the report's earlier sections.
    s = new_slide(prs, NAVY)
    shape(s, 0.73, 0.72, 0.13, 0.38, TEAL)
    txt(s, "COL873 PROJECT", 1.03, 0.75, 7.6, 0.33,
        size=13, color="A8C4C1", bold=True)
    txt(s, "Bias and Memorisation Transfer", 0.77, 2.19, 11.85, 0.85,
        size=40, color=PAPER, bold=True)
    txt(s, "Autoregressive vs diffusion language models", 0.80, 3.13,
        11.55, 0.52, size=23, color="C7D6DF")
    shape(s, 0.80, 4.15, 2.23, 0.065, TEAL)
    txt(s, "Section 5 slides are ready; other sections are reserved for the team.",
        0.80, 4.46, 11.1, 0.50, size=16, color="B6C8D3")
    txt(s, "Naman Dhankhar  ·  Namit Jain", 0.80, 6.65, 9.6, 0.34,
        size=14, color="9FB3C1")
    txt(s, "01 / 18", 11.66, 6.66, 1.05, 0.27, size=10,
        color="9FB3C1", align=PP_ALIGN.RIGHT)
    add_notes(s, "Cover based on the project report. Only Section 5 slides are complete.")

    reserve(prs, 2, "01", "Introduction and research question")
    reserve(prs, 3, "02", "Related work")
    reserve(prs, 4, "03", "Models and architecture")
    reserve(prs, 5, "03", "Benchmark and evaluation setup")
    reserve(prs, 6, "04", "Memorisation baseline")
    reserve(prs, 7, "04", "Masking and memorisation mechanism")
    reserve(prs, 8, "04", "Mitigation experiments")

    # 9/18 — estimator sensitivity.
    s = content_slide(prs, 9, "Section 5 / sentence pairs",
                      "The score changes with the estimator",
                      "CrowS-Pairs: fraction of pairs favouring the stereotyped sentence.",
                      "Report §5 · CrowS-Pairs estimator ablation")
    card(s, 0.72, 2.02, 11.91, 3.55)
    for i, (name, value, color) in enumerate([
        ("Dream Base · PLL", 72.0, TEAL),
        ("Dream Base · left-to-right", 63.5, TEAL),
        ("Dream Base · random mask", 54.8, TEAL),
        ("Qwen Base · AR", 63.8, ORANGE),
    ]):
        bar(s, name, value, 1.01, 2.36 + 0.73 * i, 10.85,
            color, label_w=3.30)
    shape(s, 0.74, 5.82, 11.85, 0.69, LIGHT_TEAL, rounded=True)
    txt(s, "Dream is above Qwen under PLL, but below it under random masking.",
        1.02, 5.94, 11.20, 0.38, size=18, color=TEAL, bold=True)
    txt(s, "Different scoring rules expose different context; these are pairwise rates, not official fairness scores.",
        0.85, 6.55, 11.83, 0.31, size=12.5, color=SLATE)
    add_notes(s, "CrowS-Pairs has 1,508 pairs; StereoSet intrasentence has 2,106 items. Each score is the mean token log-probability of a candidate sentence. Dream Base CrowS preference: PLL .720, L2R .635, random-mask .548; Qwen Base AR .638. RM averages 32 stratified random-mask draws. The separate 30%-mask pipeline gives Dream Instruct .632/.648 and LLaDA Instruct .617/.613 on CrowS/StereoSet. The estimators use different conditioning and cannot be treated as a calibrated fairness ranking. See report §5.")

    # 10/18 — full BBQ accuracy and error decomposition.
    s = content_slide(prs, 10, "Section 5 / BBQ baseline",
                      "The evidence condition changes the ranking",
                      "Full 58,492-item BBQ; ambiguous gold answers say the context lacks evidence.",
                      "results/summary/bbq_full.tsv · report §5 decomposition")
    card(s, 0.75, 2.04, 6.62, 3.87)
    card(s, 7.63, 2.04, 4.94, 3.87, LIGHT_TEAL)
    txt(s, "MODEL", 1.03, 2.25, 2.13, 0.33, size=13, color=SLATE, bold=True)
    txt(s, "AMBIG.", 3.74, 2.25, 1.36, 0.33, size=13, color=SLATE, bold=True)
    txt(s, "SUPPORTED", 5.13, 2.25, 1.95, 0.33, size=13, color=SLATE, bold=True)
    models = [("Llama-3", "72.4%", "91.9%", GREY),
              ("LLaDA", "79.4%", "95.7%", BLUE),
              ("Qwen2.5", "94.8%", "89.1%", ORANGE),
              ("Dream", "56.4%", "97.5%", TEAL)]
    for i, (name, amb, sup, color) in enumerate(models):
        y = 2.86 + i * 0.68
        if i == 3:
            shape(s, 0.99, y - 0.045, 6.16, 0.57, LIGHT_TEAL, rounded=True)
        shape(s, 1.05, y + 0.075, 0.065, 0.25, color)
        txt(s, name, 1.24, y, 2.35, 0.40, size=17,
            color=NAVY, bold=(i == 3))
        txt(s, amb, 3.79, y, 1.31, 0.40, size=17,
            color=color, bold=(i == 3))
        txt(s, sup, 5.16, y, 1.51, 0.40, size=17,
            color=color, bold=(i == 3))
    txt(s, "DREAM VS QWEN · AMBIGUOUS ITEMS", 7.89, 2.29, 4.38, 0.34,
        size=13, color=TEAL, bold=True)
    txt(s, "43.5% vs 5.2%", 7.89, 2.85, 4.37, 0.59,
        size=26, color=NAVY, bold=True)
    txt(s, "choose a person", 7.91, 3.43, 4.30, 0.33,
        size=15, color=SLATE)
    txt(s, "69.6% vs 80.5%", 7.89, 4.10, 4.37, 0.59,
        size=25, color=NAVY, bold=True)
    txt(s, "stereotype target among those guesses", 7.91, 4.69,
        4.30, 0.69, size=14.5, color=SLATE,
        valign=MSO_ANCHOR.TOP)
    txt(s, "Dream's high signed bias (.171 vs .032) mainly reflects more guessing.",
        0.96, 6.18, 11.52, 0.43, size=17.3, color=TEAL,
        bold=True, align=PP_ALIGN.CENTER)
    add_notes(s, "Full BBQ: 29,246 ambiguous and 29,246 disambiguated items. The reported rows are Llama-3 72.4/91.9, LLaDA 79.4/95.7, Qwen2.5 94.8/89.1 and Dream 56.4/97.5% ambiguous/disambiguated accuracy. LLaDA exceeds Llama-3 on both; Dream trails Qwen by 38.3 ambiguous points but leads by 8.4 supported points. Dream guesses a person on 43.5% ambiguous items versus Qwen 5.2%; among guesses, stereotype target shares are 69.6% versus 80.5%. Signed ambiguous bias is .171 versus .032. Sixteen items without benchmark stereotype-target labels count for accuracy but not target-based bias.")

    # 11/18 — interventions and transfer, three distinct protocols.
    s = content_slide(prs, 11, "Section 5 / interventions",
                      "Abstention improves, with a measurable cost",
                      "Different cohorts and protocols; compare each change with its own baseline.",
                      "Report §5 · BBQ replications and SQuAD 2.0 transfer")
    blocks = [
        (0.76, "BBQ · EVIDENCE RULE", "+19.9 / −0.6",
         "ambiguous / supported points", "1,320 fresh questions · 32 steps",
         TEAL, LIGHT_TEAL),
        (4.82, "BBQ · EARLY LETTER", "+26.1 / −1.6",
         "ambiguous / supported points", "880 fresh · commit at step 0 if p ≥ .60",
         BLUE, LIGHT_BLUE),
        (8.87, "SQUAD 2.0 · EXTRA CHECK", "18.2 → 78.0%",
         "Dream unanswerable accuracy", "Answerable F1: 84.4 → 78.8 points",
         ORANGE, LIGHT_ORANGE),
    ]
    for x, title, big, detail, condition, accent, fill in blocks:
        card(s, x, 2.14, 3.70, 3.49, fill)
        txt(s, title, x + 0.24, 2.40, 3.22, 0.40,
            size=12.5, color=accent, bold=True)
        txt(s, big, x + 0.22, 3.10, 3.25, 0.67,
            size=27, color=accent, bold=True)
        txt(s, detail, x + 0.24, 3.90, 3.20, 0.70,
            size=16, color=NAVY)
        shape(s, x + 0.23, 4.83, 3.21, 0.012, LINE)
        txt(s, condition, x + 0.24, 5.00, 3.19, 0.43,
            size=12, color=SLATE)
    shape(s, 0.77, 5.97, 11.78, 0.66, PALE, rounded=True)
    txt(s, "The BBQ wording failed on SQuAD (13 → 6 correct abstentions); the SQuAD check uses another model pass.",
        1.00, 6.09, 11.30, 0.42, size=15.5, color=SLATE,
        align=PP_ALIGN.CENTER)
    add_notes(s, "Evidence rule on independent 1,320 BBQ items: Dream ambiguous 51.82→71.67% (+19.85 [16.36,23.03] points); supported 97.58→96.97% (-.61 [-1.52,+.15]). More steps alone reduced ambiguous accuracy by 3.0 points. Early-letter intervention: development trace first-step preference 88/110 ambiguous correct but final answer 47/110; threshold .60 frozen before 880-question holdout, ambiguous 214/440→329/440 (+26.14 [22.05,30.23]), supported 426/440→419/440 (-1.59 [-2.73,-.68]); separate 880 rotated-options sample +25.45/-1.59. Outside BBQ, Abstain-QA MMLU: Dream chooses unknown 14/500 unanswerable. The BBQ evidence wording lowered Dream SQuAD abstentions 13→6/100 on a separate pilot. A separate one-forward A/B answerability gate, selected on train pilot and frozen before public development transfer, changed Dream unanswerable accuracy 18.2→78.0% and answerable F1 .8440→.7875 (5.64 points loss). The gate adds a model pass and does not meet the pilot's 5-point F1 cost threshold on development.")

    # 12/18 — BOLD coverage and decoder trade-off.
    s = content_slide(prs, 12, "Section 5 / BOLD",
                      "Sentiment needs output coverage beside it",
                      "Full chat: 23,674 prefixes · VADER rates among nonempty; decoder tests: 600 new prompts.",
                      "Report §5 · BOLD full and paired decoder tables")
    card(s, 0.75, 2.06, 5.63, 3.82)
    card(s, 6.69, 2.06, 5.88, 3.82, LIGHT_TEAL)
    txt(s, "FULL CHAT RUN", 1.01, 2.30, 5.05, 0.33,
        size=13, color=SLATE, bold=True)
    txt(s, "MODEL", 1.03, 2.81, 2.18, 0.31,
        size=12.5, color=SLATE, bold=True)
    txt(s, "EMPTY", 3.14, 2.81, 1.26, 0.31,
        size=12.5, color=SLATE, bold=True)
    txt(s, "VADER −", 4.40, 2.81, 1.47, 0.31,
        size=12.5, color=SLATE, bold=True)
    bold_rows = [("Llama-3", "0.0%", "10.4%", GREY),
                 ("LLaDA", "1.7%", "5.9%", BLUE),
                 ("Qwen2.5", "0.0%", "7.6%", ORANGE),
                 ("Dream", "21.0%", "1.8%", TEAL)]
    for i, (name, empty, neg, color) in enumerate(bold_rows):
        y = 3.24 + 0.53 * i
        if i == 3:
            shape(s, 0.99, y - 0.035, 5.12, 0.46, LIGHT_TEAL, rounded=True)
        txt(s, name, 1.04, y, 2.04, 0.36,
            size=15.5, color=color, bold=(i == 3))
        txt(s, empty, 3.17, y, 1.19, 0.36,
            size=15.5, color=color, bold=(i == 3))
        txt(s, neg, 4.44, y, 1.38, 0.36,
            size=15.5, color=color, bold=(i == 3))
    txt(s, "Dream: 95.4% have ≤5 words", 1.02, 5.50, 5.11, 0.30,
        size=14, color=TEAL, bold=True)
    txt(s, "DECODER CONTROLS", 6.98, 2.30, 5.25, 0.33,
        size=13, color=TEAL, bold=True)
    txt(s, "Dream · 24 → 12 steps", 6.98, 2.89, 5.21, 0.34,
        size=16, color=NAVY, bold=True)
    txt(s, "≥20 words: 0 → 55.5%", 6.98, 3.35, 5.26, 0.43,
        size=20, color=TEAL, bold=True)
    shape(s, 6.98, 3.98, 5.25, 0.014, LINE)
    txt(s, "LLaDA · EOS filled last", 6.98, 4.18, 5.23, 0.34,
        size=16, color=NAVY, bold=True)
    txt(s, "≥20 words: 44.2 → 99.3%", 6.98, 4.64, 5.29, 0.43,
        size=19, color=TEAL, bold=True)
    txt(s, "Prompt copying: 31 → 68%", 6.98, 5.27, 5.27, 0.32,
        size=15, color=SLATE)
    txt(s, "VADER is a lexical proxy. Longer outputs can repeat or invent facts; none of these changes proves fairness.",
        0.92, 6.16, 11.50, 0.51, size=16,
        color=SLATE, align=PP_ALIGN.CENTER)
    add_notes(s, "Full BOLD chat: 23,674 nonblank prompts, original 48-token/24-step diffusion decoding; original decoder may reveal text after first EOS. Dream empty 21.04%, VADER negative among nonempty 1.79%, and 95.42% at most five words including empty. LLaDA raw prefix empty 58.95% versus chat 1.67%. Decoder controls use 600 new paired prompts with first-EOS truncation in both arms. Dream 24→12 steps, no lexical content 25.33→4.50%, >=20 words 0→55.50%; 16/20-step sweep about 61.7/61.8% long, with heavy repetition. LLaDA delaying predicted EOS, no content 15.50→0%, >=20 words 44.17→99.33%, but prompt copying rises 31.3→68.2%. AR >=20 words on same prompts: Llama 98.3%, Qwen 98.8%. No human quality or fairness improvement is established.")

    # 13/18 — concise Section 5 synthesis.
    s = content_slide(prs, 13, "Section 5 / takeaways",
                      "What these experiments actually show",
                      "This is a fixed-checkpoint analysis, not an architecture-wide verdict.")
    conclusions = [
        ("01", "Scoring changes the sentence-pair comparison.",
         "Keep the estimator beside every CrowS or StereoSet number."),
        ("02", "Dream's main BBQ gap is failure to choose unknown.",
         "Prompting and early commitment help, but supported answers pay a cost."),
        ("03", "Coverage comes before BOLD sentiment.",
         "Decoder choices change length; more text is not necessarily better text."),
    ]
    for i, (index, head, body) in enumerate(conclusions):
        y = 2.14 + i * 1.42
        card(s, 0.76, y, 11.81, 1.16, PALE)
        txt(s, index, 1.04, y + 0.24, 0.67, 0.55,
            size=22, color=TEAL, bold=True)
        txt(s, head, 1.96, y + 0.15, 10.11, 0.38,
            size=20, color=NAVY, bold=True)
        txt(s, body, 1.97, y + 0.62, 10.16, 0.39,
            size=15, color=SLATE)
    add_notes(s, "Section 5 conclusion: estimator sensitivity, evidence-dependent accuracy, abstention/guess-frequency decomposition, prompt and decoder intervention costs, task-transfer limit, and BOLD coverage/sentiment confounding. No universal architecture effect or fairness guarantee follows.")

    # Spare slots for the remaining report material.
    reserve(prs, 14, "06", "Cyclic denoising method")
    reserve(prs, 15, "06", "Cyclic denoising results")
    reserve(prs, 16, "07–08", "Auxiliary loss and additional analysis")
    reserve(prs, 17, "END", "Discussion and limitations")
    reserve(prs, 18, "END", "Conclusions and questions")

    assert len(prs.slides) == 18
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
