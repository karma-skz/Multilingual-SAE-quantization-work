// Rebuild: npm install pptxgenjs@3.12.0, then
//   NODE_PATH=./node_modules APPLY_THEME=<pptx-skill>/scripts/apply_theme.js node build_final_viva.js AlwaysLate_Final_Viva.pptx
// (APPLY_THEME writes the palette into the theme part; without it, scheme colours fall back to Office defaults.)
// Final viva deck for "Does Compression Forget Language?" (team Always Late).
// Every number is taken from reports/*.json as verified in the paper (chunked L=256 runs).
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.APPLY_THEME);

const OUT = process.argv[2];

const THEME = {
  name: "Always Late",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C232B", lt1: "FFFFFF", dk2: "22313F", lt2: "EEF2F4",
    accent1: "D9822B", // saffron: selective / highlight
    accent2: "2A7F7A", // teal: per-output-channel, Gemma
    accent3: "B4485A", // rose: per-tensor, broken links
    accent4: "6B7A89", // slate: universal / controls
    accent5: "E9B44C", // gold
    accent6: "4F6D8A",
    hlink: "2A7F7A", folHlink: "6B7A89",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Does Compression Forget Language? Final Viva";
pres.author = "Team Always Late";
pres.subject = "ANLP Monsoon 2026, IIIT Hyderabad";
const C = pres.SchemeColor;

const W = 13.333, M = 0.6;
const FOOT = "Always Late · ANLP Monsoon 2026 · IIIT Hyderabad";

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.1, w: 8.6, h: 1.9, fontFace: "Cambria", fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.15, w: 8.4, h: 1.0, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.4, M, 0.6, M],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.85, fontFace: "Cambria", fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: M, y: 7.0, w: 7, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.45, w: W - 2 * M, h: 0.9, fontFace: "Cambria", fontSize: 36, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

// ---------------------------------------------------------------- helpers
const T = (o) => Object.assign({ isTextBox: true, margin: 0, valign: "top" }, o);

function card(slide, name, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" } });
}

function statCard(slide, name, x, y, w, h, stat, statColor, label) {
  card(slide, name, x, y, w, h);
  slide.addText(stat, T({ objectName: name + " stat", x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.65, fontFace: "Cambria", fontSize: 32, bold: true, color: statColor }));
  slide.addText(label, T({ objectName: name + " label", x: x + 0.25, y: y + 0.85, w: w - 0.5, h: h - 1.0, fontSize: 14, color: C.text1 }));
}

function noteCard(slide, name, x, y, w, h, head, body, headColor = C.text2, size = 14) {
  card(slide, name, x, y, w, h);
  slide.addText([
    { text: head, options: { bold: true, color: headColor, breakLine: true } },
    { text: body, options: { color: C.text1 } },
  ], T({ objectName: name + " text", x: x + 0.25, y: y + 0.18, w: w - 0.5, h: h - 0.3, fontSize: size, paraSpaceAfter: 2 }));
}

function numberDot(slide, name, x, y, n, fill = C.accent1) {
  slide.addShape(pres.shapes.OVAL, { objectName: name, x, y, w: 0.5, h: 0.5, fill: { color: fill }, line: { type: "none" } });
  slide.addText(String(n), T({ objectName: name + " n", x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" }));
}

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
function baseChart(extra) {
  if (extra.title && extra.objectName && CUR) {
    CUR.addText(extra.title, T({ objectName: extra.objectName + " caption", x: extra.x, y: extra.y, w: extra.w, h: 0.35, fontSize: 14, bold: true, color: C.text2 }));
    extra.y += 0.4; extra.h -= 0.4;
  }
  return Object.assign({
    catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent4, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    valGridLine: { color: "D9DEE3", size: 0.75 }, catGridLine: { style: "none" },
    showTitle: false,
    legendFontSize: 12, legendColor: HEX.dk1, dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
  }, chartText, extra);
}

let CUR = null; // slide that baseChart() writes chart captions onto
const BITS = ["INT8", "INT7", "INT6", "INT5", "INT4"];

// ================================================================ 1. Title
pres.addSection({ title: "Introduction" });
let s = CUR = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("ANLP Monsoon 2026 · Final Viva", T({ objectName: "kicker", x: M, y: 1.45, w: 8, h: 0.4, fontSize: 16, bold: true, color: C.accent1 }));
s.addText("Does Compression Forget Language?", { placeholder: "title" });
s.addText("Language-specific SAE feature survival under quantization and pruning in multilingual LLMs", { placeholder: "body" });
s.addText([
  { text: "Team Always Late", options: { bold: true, color: C.background1, breakLine: true } },
  { text: "Hemang Joshi · Eashaan Thakur · Shardul Joshi · Nikhita Ravi", options: { color: C.background2, breakLine: true } },
  { text: "IIIT Hyderabad", options: { color: C.background2 } },
], T({ objectName: "team", x: M, y: 5.55, w: 8.5, h: 1.2, fontSize: 16, paraSpaceAfter: 4 }));
// Motif: the 27-language panel as three tiers of nine dots
const tiers = [["High-resource", C.accent2], ["Mid-resource", C.accent5], ["Low-resource", C.accent1]];
tiers.forEach(([label, col], r) => {
  const y0 = 2.35 + r * 1.15;
  s.addText(label, T({ objectName: `tier label ${r}`, x: 9.75, y: y0 - 0.38, w: 3, h: 0.3, fontSize: 12, color: C.background2 }));
  for (let i = 0; i < 9; i++) {
    s.addShape(pres.shapes.OVAL, { objectName: `lang dot ${r}-${i}`, x: 9.75 + i * 0.32, y: y0, w: 0.22, h: 0.22, fill: { color: col }, line: { type: "none" } });
  }
});
s.addText("27 FLORES-200 languages · 9 scripts", T({ objectName: "panel caption", x: 9.75, y: 5.6, w: 3.2, h: 0.3, fontSize: 12, color: C.background2 }));
s.addNotes("Final viva. One question: when we compress a multilingual LLM, do the internal features that encode specific languages get destroyed more than other features? Model: Gemma-2-2B with Google's Gemma Scope SAEs; cross-checked on Llama-3.2-1B. Panel: 27 FLORES-200 languages, 9 per resource tier, 9 scripts.");

// ================================================================ 2. Motivation
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Does compression forget language?", { placeholder: "title" });
const motiv = [
  ["Uneven damage", "Post-training quantization hurts low-resource and non-Latin-script languages most (Marchisio et al. 2024; Marie & Fujita 2025)."],
  ["Hidden damage", "Frozen-SAE audits show features degrade while perplexity looks fine (Duan 2026; Borobia et al. 2026)."],
  ["Missing link", "No one has asked whether the damaged features are the language-selective ones."],
];
motiv.forEach(([h, b], i) => {
  const y = 1.55 + i * 1.45;
  numberDot(s, `motiv dot ${i}`, M, y + 0.05, i + 1);
  s.addText([
    { text: h, options: { bold: true, color: C.text2, fontSize: 18, breakLine: true } },
    { text: b, options: { color: C.text1, fontSize: 15 } },
  ], T({ objectName: `motiv text ${i}`, x: M + 0.75, y, w: 5.6, h: 1.25, paraSpaceAfter: 3 }));
});
const chain = ["Compression", "Feature damage", "Selective-representation loss", "Uneven degradation across languages"];
chain.forEach((t, i) => {
  const y = 1.5 + i * 1.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `chain box ${i}`, x: 7.9, y, w: 4.8, h: 0.85, rectRadius: 0.08, fill: { color: i === 2 ? C.accent1 : C.background2 }, line: { type: "none" } });
  s.addText(t, T({ objectName: `chain text ${i}`, x: 8.1, y, w: 4.4, h: 0.85, fontSize: 16, bold: true, color: i === 2 ? C.background1 : C.text2, align: "center", valign: "middle" }));
  if (i < 3) s.addShape(pres.shapes.DOWN_ARROW, { objectName: `chain arrow ${i}`, x: 10.15, y: y + 0.9, w: 0.3, h: 0.35, fill: { color: C.accent4 }, line: { type: "none" } });
});
s.addText("RQ1 selectivity  ·  RQ2 resource tier  ·  RQ3 causal restoration", T({ objectName: "rq line", x: M, y: 6.3, w: 6.8, h: 0.4, fontSize: 14, italic: true, color: C.accent4 }));
s.addNotes("Two literatures that have not been connected. Behavioural studies: compression hurts low-resource languages most. Interpretability audits: compression damages SAE features even when perplexity is fine. Our hypothesis is the chain on the right; the highlighted link (selective-representation loss) is the one nobody had tested. RQ1: are selective features more fragile than matched universal ones? RQ2: does that depend on resource tier? RQ3: does restoring damaged features recover the loss?");

// ================================================================ 3. Duan discrepancy
pres.addSection({ title: "Measurement" });
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Measurement" });
s.addText("The mid-viva gap was the quantization axis", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Duan (2026)", labels: BITS, values: [99.1, 81.3, 51.3, 27.7, 12.4] },
  { name: "Per-output-channel (HF, Duan's Eq. 2)", labels: BITS, values: [100.0, 100.0, 97.2, 71.5, 28.5] },
  { name: "Per-input-channel (TransformerLens layout)", labels: BITS, values: [99.8, 93.8, 58.1, 25.7, 10.3] },
  { name: "Per-tensor", labels: BITS, values: [88.5, 47.2, 15.4, 4.1, 0.2] },
], baseChart({
  objectName: "axis chart", x: M, y: 1.4, w: 7.7, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [HEX.dk2, HEX.accent2, HEX.accent1, HEX.accent3],
  title: "Layer-12 features surviving (%), Gemma-2-2B, 50k tokens", valAxisMaxVal: 100, valAxisMinVal: 0,
  showLegend: true, legendPos: "b", showValue: false,
}));
statCard(s, "card per-output", 8.65, 1.45, 4.08, 1.35, "97.2%", C.accent2, "INT6, per-output-channel: the scheme Duan specifies");
statCard(s, "card per-input", 8.65, 2.95, 4.08, 1.35, "58.1%", C.accent1, "INT6, per-input-channel; Duan reports 51.3%");
statCard(s, "card per-tensor", 8.65, 4.45, 4.08, 1.35, "15.4%", C.accent3, "INT6, per-tensor: same bit-width, one scale");
s.addText("Not the token budget: INT6 survival rises 88.7% → 97.2% from 2k to 50k tokens. Our FP perplexity 15.98 vs. Duan's 458.5.", T({ objectName: "axis note", x: 8.65, y: 5.95, w: 4.1, h: 0.8, fontSize: 12, color: C.accent4 }));
s.addNotes("Mid-viva we reported ~98% survival at INT7/INT6; Duan reported 81.3% and 51.3%. The quantizer was not broken. With the per-output-channel scheme Duan's own Eq. 2 specifies, 97.2% survive INT6. Changing only the axis on which the scale is computed moves INT6 survival by 39 points: per-input-channel gives 58.1%, per-tensor 15.4%. A row-wise scale on TransformerLens's input-major weight layout IS a per-input-channel scale, and Duan's pipeline is TransformerLens; plausible but unconfirmed, we did not run their code. Partial reconciliation: INT5/INT4 within ~2 points, INT6 within 7, INT7 still 12.6 points above. Two things ruled out: token budget (survival rises with more tokens) and our baseline (FP PPL 15.98 vs 458.5; no INT7 perplexity improvement in our runs).");

// ================================================================ 4. Quantization vs pruning
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Measurement" });
s.addText("Quantization and pruning break the same features", { placeholder: "title" });
card(s, "overlap hero", M, 1.45, 4.6, 3.55);
s.addText("99.1%", T({ objectName: "overlap stat", x: M + 0.3, y: 1.7, w: 4.0, h: 1.1, fontFace: "Cambria", fontSize: 60, bold: true, color: C.accent1 }));
s.addText("of the 3,858 features that per-input-channel INT6 fails to preserve also fail under Wanda 40%, at matched perplexity (+13.0% vs. +12.6%).", T({ objectName: "overlap label", x: M + 0.3, y: 2.9, w: 4.0, h: 1.9, fontSize: 16, color: C.text1 }));
s.addChart(pres.charts.BAR, [
  { name: "Observed Jaccard J", labels: ["Per-input INT6 vs. Wanda 40%", "INT5 vs. magnitude 16%", "Per-output INT6 vs. magnitude 16%"], values: [0.70, 0.57, 0.16] },
  { name: "Chance level J0 (independent sets)", labels: ["Per-input INT6 vs. Wanda 40%", "INT5 vs. magnitude 16%", "Per-output INT6 vs. magnitude 16%"], values: [0.32, 0.12, 0.02] },
], baseChart({
  objectName: "jaccard chart", x: 5.55, y: 1.4, w: 7.2, h: 3.7, barDir: "bar", barGrouping: "clustered", barGapWidthPct: 50,
  chartColors: [HEX.accent1, HEX.accent4], title: "Overlap of non-survived feature sets", valAxisMaxVal: 1, valAxisMinVal: 0,
  showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", catAxisOrientation: "maxMin",
}));
noteCard(s, "rho card", M, 5.3, 5.95, 1.45, "Same vulnerability ordering", "Damage-rank Spearman ρ = 0.89–0.97 across all 36 RTN × pruning pairs (ρ = 0.95 for the matched pair).");
noteCard(s, "extends card", 6.8, 5.3, 5.95, 1.45, "Extends Duan (2026) to Wanda", "Duan showed this for magnitude pruning; it also holds for activation-aware Wanda, against an explicit chance baseline.");
s.addNotes("Raw Jaccard grows mechanically with set size, so we always report J0, the overlap expected for independent sets of the same sizes. The right comparison is at matched perplexity: per-input INT6 (+13.0% PPL) and Wanda 40% (+12.6%). 3,825 of the 3,858 INT6 failures also fail under Wanda: J = 0.70 vs 0.32 by chance, hypergeometric p < 1e-3, Spearman 0.95 on damage scores. Across 36 pairs the damage ranking agrees (rho 0.89 to 0.97). Quantization and pruning agree on WHICH features are vulnerable; the milder condition fails on a near-subset of the harsher one.");

// ================================================================ 5. Cross-model
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Measurement" });
s.addText("Same decline across models; the gate is not the cause", { placeholder: "title" });
s.addChart(pres.charts.LINE, [
  { name: "Gemma-2-2B, JumpReLU SAE", labels: BITS, values: [100.0, 100.0, 97.2, 71.5, 28.5] },
  { name: "Gemma-2-2B, same encoder, TopK(82) gate", labels: BITS, values: [100.0, 99.9, 95.7, 68.5, 28.0] },
  { name: "Llama-3.2-1B, FaithfulSAE TopK (k = 48)", labels: BITS, values: [99.7, 96.7, 87.8, 57.5, 11.3] },
], baseChart({
  objectName: "cross-model chart", x: M, y: 1.4, w: 7.7, h: 5.3, chartColors: [HEX.accent2, HEX.accent1, HEX.accent3],
  title: "Layer-12 features surviving (%), per-output-channel RTN", valAxisMaxVal: 100, valAxisMinVal: 0,
  lineSize: 3, lineDataSymbol: "circle", lineDataSymbolSize: 8, showLegend: true, legendPos: "b", showValue: false,
}));
noteCard(s, "gate card", 8.65, 1.45, 4.08, 1.4, "Gate swap only", "Same Gemma encoder read through TopK: 97.2% → 95.7% at INT6.");
noteCard(s, "llama card", 8.65, 3.0, 4.08, 1.6, "Llama-3.2-1B is more fragile", "87.8% at INT6, 11.3% at INT4 (14,336-latent TopK SAE, FVU 0.27).");
noteCard(s, "caveat card", 8.65, 4.75, 4.08, 1.95, "Descriptive contrast", "Model, SAE data and depth (13 of 26 vs. 12 of 16 blocks) all differ. Depth is non-monotone: INT4 survival L3 59.8, L12 28.5, L20 35.1.", C.accent3);
s.addNotes("Gemma JumpReLU vs Llama TopK confounds several things at once, so we added a clean gate ablation: the same Gemma layer-12 encoder read through a TopK(82) gate instead of its learned thresholds. Survival barely moves (97.2 to 95.7 at INT6), so the gate is not what makes features fragile. Llama-3.2-1B with seonglae's FaithfulSAE (14,336 latents, k=48, blocks.12.hook_resid_pre) follows the same graded curve but is more fragile; the SAE reconstructs well (FVU 0.27, L0 exactly 48), so this is not a loading artefact. Across Gemma depth, layer 12 is the most fragile of the three layers.");

// ================================================================ 6. Restoration
pres.addSection({ title: "Causal test" });
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Causal test" });
s.addText("Restoring damaged features: small but real", { placeholder: "title" });
card(s, "patch formula", M, 1.45, 5.6, 1.15);
const F = (text, o = {}) => ({ text, options: Object.assign({ fontFace: "Cambria", color: C.text2, fontSize: 20 }, o) });
s.addText([
  { text: "Patch at layer 12 of the INT6 model", options: { color: C.text1, fontSize: 14, breakLine: true } },
  F("x"), F("q", { subscript: true }), F(" + Σ"), F("j∈S", { subscript: true }), F(" (f"), F("FP", { superscript: true }),
  F(" − f"), F("q", { superscript: true }), F(")"), F("j", { subscript: true }), F(" W"), F("dec, j", { subscript: true }),
], T({ objectName: "patch text", x: M + 0.25, y: 1.58, w: 5.1, h: 0.9, valign: "middle", paraSpaceAfter: 2 }));
statCard(s, "ceiling card", M, 2.8, 2.7, 2.15, "27.4%", C.accent2, "of INT6 loss recovered by the whole layer-12 residual");
statCard(s, "check card", M + 2.9, 2.8, 2.7, 2.15, "100%", C.accent2, "recovered in every language when only blocks 0–12 are quantized");
s.addText("Most INT6 loss arises after layer 12. Per-language ceilings range from −6% to 68% (Kannada 68% [46, 95]); too noisy to read one by one.", T({ objectName: "restore note", x: M, y: 5.15, w: 5.6, h: 1.0, fontSize: 14, color: C.text1 }));
s.addChart(pres.charts.BAR, [
  { name: "Non-survived minus matched controls", labels: ["All FLORES", "High-res.", "Mid-res.", "Low-res."], values: [1.6, 0.8, 0.0, 3.0] },
], baseChart({
  objectName: "restoration chart", x: 6.6, y: 1.4, w: 6.15, h: 4.1, barDir: "col", barGapWidthPct: 70,
  chartColors: [HEX.accent1], title: "Extra INT6 loss recovered by the 256 damaged features (points)", valAxisMinVal: 0, valAxisMaxVal: 4,
  showLegend: false, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
}));
s.addText("All FLORES p = 0.03 · Low-resource +3.0 [0.6, 5.5], p = 0.007 (Holm-significant) · Language-selective features: −1.2, p = 0.89", T({ objectName: "restore stats", x: 6.6, y: 5.65, w: 6.15, h: 1.0, fontSize: 14, color: C.accent4 }));
s.addNotes("Causal test: patch the INT6 model at layer 12, splicing back the full-precision value of a feature set S while keeping the SAE error term. Ceiling: restoring the entire layer-12 residual recovers only 27.4% [23.6, 31.0] of the INT6 cross-entropy increase, so about three quarters of the damage is introduced in blocks 13-25. Sanity check: quantizing only blocks 0-12, full restoration recovers exactly 100% in every language. The 256 damaged features (2.8% of active) recover 1.6 points more than rate- and peak-matched controls overall (p = 0.03) and 3.0 points more on low-resource languages (p = 0.007, survives Holm across tiers; also beats damage-energy-matched controls, p = 0.002). Selective features recover nothing beyond random. Effects are small: INT6 raises FLORES CE by only 0.019 nats/token. Per-language ceilings (e.g., Kannada 68%) have wide CIs and are not interpreted individually.");

// ================================================================ 7. RQ1
pres.addSection({ title: "Language findings" });
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Language findings" });
s.addText("RQ1: selective features are not more fragile", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Language-selective", labels: ["INT7", "INT6", "INT5", "INT4"], values: [99.9, 95.6, 70.7, 24.8] },
  { name: "Matched universal (same tokens)", labels: ["INT7", "INT6", "INT5", "INT4"], values: [99.8, 93.7, 57.8, 14.7] },
], baseChart({
  objectName: "rq1 chart", x: M, y: 1.4, w: 7.7, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60,
  chartColors: [HEX.accent1, HEX.accent4], title: "Features surviving (%), 1,953 matched pairs, 27 languages", valAxisMinVal: 0, valAxisMaxVal: 105, valAxisMajorUnit: 20,
  showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
}));
noteCard(s, "h1 card", 8.65, 1.45, 4.08, 1.2, "H1 · INT7: not significant", "3 vs. 1 discordant pairs, McNemar p = 0.63");
noteCard(s, "h2 card", 8.65, 2.8, 4.08, 1.5, "H2 · INT6: significant, reversed", "101 vs. 64 pairs, p = 0.005 (Holm 0.015): selective features survive more", C.accent1);
noteCard(s, "low-bit card", 8.65, 4.45, 4.08, 1.05, "INT5–INT4: robust advantage", "p < 10⁻¹⁹; adjusted odds ratio ≈ 2.1");
noteCard(s, "caveat rq1", 8.65, 5.65, 4.08, 1.05, "Caveat at INT6", "Covariate-adjusted OR 1.38, p = 0.084", C.accent3);
s.addNotes("Design fixes since mid-term: every selective feature is a unit (1,953 pairs, not 5 per language); each is matched to a distinct universal feature on log firing rate and log peak activation (Duan's strongest survival predictor); both are scored on the SAME peak-language devtest tokens, 10k per language. Result: no selective fragility. H1 (INT7) not significant. H2 (INT6) significant, Holm-adjusted p = 0.015, but in the opposite direction: selective features survive MORE. Wilcoxon, Jaccard and active-conditioned Pearson all agree. Honest caveat: residual firing-rate imbalance remains (SMD 0.24); adjusting for rate, peak and mean in a logistic regression, the INT6 odds ratio is 1.38, p = 0.084, so the INT6 effect is small. The advantage is robust at INT5 and INT4 (OR about 2.1).");

// ================================================================ 8. RQ2
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Language findings" });
s.addText("RQ2: low-resource text hurts every feature", { placeholder: "title" });
const tierLabels = ["High", "Mid", "Low"];
[["INT6", [97.1, 97.9, 93.6], [97.1, 95.6, 90.5], 80], ["INT5", [78.7, 79.6, 61.3], [71.7, 63.6, 45.6], 0]].forEach(([b, sel, uni, mn], i) => {
  s.addChart(pres.charts.BAR, [
    { name: "Selective", labels: tierLabels, values: sel },
    { name: "Matched universal", labels: tierLabels, values: uni },
  ], baseChart({
    objectName: `rq2 chart ${b}`, x: M + i * 3.95, y: 1.4, w: 3.8, h: 5.3, barDir: "col", barGrouping: "clustered", barGapWidthPct: 50,
    chartColors: [HEX.accent1, HEX.accent4], title: `${b} survival (%) by tier`, valAxisMinVal: mn, valAxisMaxVal: 100,
    showLegend: true, legendPos: "b", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10,
  }));
});
noteCard(s, "h3 card", 8.65, 1.45, 4.08, 1.35, "H3 · not supported", "The selective-minus-universal gap is no smaller on low-resource languages (p = 0.81).");
noteCard(s, "gap card", 8.65, 2.95, 4.08, 1.2, "Gap is consistent", "Positive in 26 of 27 languages at INT6.");
noteCard(s, "text card", 8.65, 4.3, 4.08, 2.4, "It is the text, not selectivity", "Both features in a pair see the same tokens, and both drop on low-resource text. The fragility belongs to that text's activations, not to language-selective features.", C.accent1);
s.addNotes("RQ2 asks whether the selective-vs-universal gap depends on resource tier. H3 (gap smaller for low-resource languages): permutation test stratified by script, p = 0.81, not supported. The paired gap is positive in 26 of 27 languages. What DOES vary by tier is absolute survival, and it varies for both feature types: at INT6, high 97.1 vs 97.1, mid 97.9 vs 95.6, low 93.6 vs 90.5; at INT5 low-resource falls to 61.3 and 45.6. Because both members of a pair are scored on identical tokens, the lower survival on low-resource text is a property of that text's activation statistics. Note the INT6 chart's y-axis starts at 80% to make the small differences visible.");

// ================================================================ 9. Discussion
pres.addSection({ title: "Wrap-up" });
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up" });
s.addText("The causal chain breaks at the second link", { placeholder: "title" });
const links = [
  ["Compression", "RTN INT8–INT4, Wanda, magnitude", C.background2, C.text2],
  ["Feature damage", "Graded; shared by quantization and pruning", C.background2, C.text2],
  ["Selective loss", "Not observed: selective features are equally or more robust", C.accent3, C.background1],
  ["Uneven degradation", "Real, but via text statistics and blocks after layer 12", C.background2, C.text2],
];
links.forEach(([h, b, fill, col], i) => {
  const x = M + i * 3.12;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `link box ${i}`, x, y: 1.5, w: 2.75, h: 1.6, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" } });
  s.addText([
    { text: h, options: { bold: true, fontSize: 17, breakLine: true } },
    { text: b, options: { fontSize: 14 } },
  ], T({ objectName: `link text ${i}`, x: x + 0.2, y: 1.65, w: 2.35, h: 1.35, color: col, paraSpaceAfter: 4 }));
  if (i < 3) {
    const broken = i === 1;
    s.addShape(pres.shapes.RIGHT_ARROW, { objectName: `link arrow ${i}`, x: x + 2.78, y: 2.12, w: 0.32, h: 0.35, fill: { color: broken ? HEX.accent3 : HEX.accent4 }, line: { type: "none" } });
  }
});
s.addText("✕", T({ objectName: "break mark", x: M + 3.12 + 2.73, y: 1.55, w: 0.42, h: 0.5, fontSize: 24, bold: true, color: C.accent3, align: "center" }));
noteCard(s, "take protocol", M, 3.6, 3.85, 2.6, "Survival rates are protocol-relative", "The same nominal “INT6 RTN” gives 15% to 97% survival depending only on the scale axis. Compare rates only within a fixed quantization layout.", C.text2, 16);
noteCard(s, "take metric", M + 4.1, 3.6, 3.85, 2.6, "Measure two kinds of fidelity", "All-token Pearson says 97% survive INT6; firing-set Jaccard and active-conditioned Pearson show most features shift. Report on/off and magnitude fidelity separately.", C.text2, 16);
noteCard(s, "take where", M + 8.2, 3.6, 3.93, 2.6, "Where multilingual damage lives", "Most INT6 loss arises after layer 12, and low-resource text lowers survival for all features. No claim about tokenization or embeddings: we did not test them.", C.text2, 16);
s.addNotes("Our hypothesised chain: compression, then feature damage, then selective-representation loss, then uneven degradation. Links 1 and 4 hold. Link 2 to 3 breaks: selective features are not preferentially destroyed. Three takeaways. (1) Survival rates are only comparable within a fixed quantization layout: 15% to 97% at the same nominal INT6. (2) The all-token Pearson metric is lenient; report on/off fidelity (Jaccard) and magnitude fidelity separately. (3) Low-resource degradation looks text-driven and largely downstream of layer 12. We deliberately do not claim tokenization or embeddings are the cause, since no experiment isolates them.");

// ================================================================ 10. Limitations
s = CUR = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up" });
s.addText("Limitations and future work", { placeholder: "title" });
s.addText("Limitations", T({ objectName: "lim head", x: M, y: 1.4, w: 7.4, h: 0.45, fontSize: 20, bold: true, color: C.text2 }));
const lims = [
  ["Simulated RTN only", "GPTQ, AWQ, NF4 and activation/KV quantization may differ."],
  ["Duan reconciliation is inferential", "We did not run their code; INT7 gap open; BOS role untested."],
  ["Mandarin alias in re-tagging", "cmn_Hans counted twice in the selectivity denominator. Pairs stay valid (same tokens); corrected rerun pending."],
  ["SAE context bound", "Short chunks only: 2,048-token windows push layer-12/20 FVU above 1.3."],
  ["Small, layer-12-only restoration", "ΔCE ≈ 0.02 nats/token; selectivity defined on FLORES only."],
];
lims.forEach(([h, b], i) => {
  const y = 1.95 + i * 0.98;
  numberDot(s, `lim dot ${i}`, M, y + 0.05, i + 1, C.accent4);
  s.addText([
    { text: h + "  ", options: { bold: true, color: C.text2 } },
    { text: b, options: { color: C.text1 } },
  ], T({ objectName: `lim text ${i}`, x: M + 0.7, y: y - 0.05, w: 6.75, h: 0.7, fontSize: 14, valign: "middle" }));
});
card(s, "future card", 8.35, 1.4, 4.38, 5.3);
s.addText("Future work", T({ objectName: "future head", x: 8.6, y: 1.6, w: 3.9, h: 0.45, fontSize: 20, bold: true, color: C.text2 }));
s.addText([
  { text: "Corrected 27-language re-tagging", options: { bullet: true, breakLine: true } },
  { text: "Restoration at several layers jointly", options: { bullet: true, breakLine: true } },
  { text: "Calibration that protects the shared vulnerable features", options: { bullet: true, breakLine: true } },
  { text: "GPTQ/AWQ, activation and KV-cache quantization", options: { bullet: true, breakLine: true } },
  { text: "Per-language tests with larger samples", options: { bullet: true } },
], T({ objectName: "future list", x: 8.6, y: 2.2, w: 3.9, h: 4.2, fontSize: 15, color: C.text1, paraSpaceAfter: 10 }));
s.addNotes("Be upfront. The reconciliation with Duan is inferential. The selectivity re-tagging used for RQ1/RQ2 counted Mandarin twice through an alias (cmn_Hans and zho_Hans) in our language registry; the code is fixed and refuses aliased reports, but the corrected cluster rerun is still pending. The paired comparison remains valid because both members of each pair are scored on identical tokens; what could change is the exact selective set (1,966 vs 1,996 features). Gemma Scope SAEs were trained at context 1,024; in 2,048-token sliding windows the layer-12/20 SAEs reconstruct worse than the mean (FVU 1.34 / 2.95), so we excluded those read-outs and the runner logs FVU automatically.");

// ================================================================ 11. Conclusion
s = CUR = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Wrap-up" });
s.addText("Contributions", { placeholder: "title" });
const contribs = [
  ["Protocol reconciliation", "Survival is set by the quantization axis: 97.2% / 58.1% / 15.4% at INT6."],
  ["Shared vulnerability", "Quantization and Wanda fail on nested feature sets (J = 0.70 vs. 0.32 chance)."],
  ["Cross-model and gate", "Llama-3.2-1B TopK shows the same decline; the gate alone changes little."],
  ["Causal restoration", "Damaged features recover +3.0 pts of low-resource INT6 loss; most loss is after layer 12."],
  ["Matched 27-language test", "Selective features are not more fragile; low-resource text hurts all features."],
];
contribs.forEach(([h, b], i) => {
  const y = 1.6 + i * 0.95;
  numberDot(s, `contrib dot ${i}`, M, y + 0.15, i + 1, C.accent1);
  s.addText([
    { text: h + "  ", options: { bold: true, color: C.background1 } },
    { text: b, options: { color: C.background2 } },
  ], T({ objectName: `contrib text ${i}`, x: M + 0.75, y, w: 11.4, h: 0.8, fontSize: 17, valign: "middle" }));
});
s.addText([
  { text: "Code, logs and paper: ", options: { color: C.background2 } },
  { text: "github.com/TH4KUR/always-late", options: { color: C.accent1, bold: true, hyperlink: { url: "https://github.com/TH4KUR/always-late" } } },
  { text: "   ·   Thank you, questions welcome", options: { color: C.background2 } },
], T({ objectName: "closing link", x: M, y: 6.6, w: 12, h: 0.45, fontSize: 15 }));
s.addNotes("Five contributions. If asked for one sentence: compression damages SAE features in a graded way that quantization and pruning share, but it does not preferentially destroy language-selective features; low-resource degradation is text-driven and mostly downstream of layer 12. Everything is reproducible from the repo: 51 CPU tests, one sbatch script, every paper table regenerated from the JSON logs.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
