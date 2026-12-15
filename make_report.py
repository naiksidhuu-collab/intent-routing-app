import json
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

m = json.load(open("metrics.json")); v, t = m["validation"], m["test"]
P = lambda x: f"{x*100:.1f}%"
REPO = "https://github.com/naiksidhuu-collab/intent-routing-app"
d = Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
for s in d.sections: s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)

def h(txt, lvl=1): d.add_heading(txt, lvl)
def p(txt, bold=False):
    para = d.add_paragraph(); r = para.add_run(txt); r.bold = bold; return para
def table(rows, widths=None):
    tb = d.add_table(rows=len(rows), cols=len(rows[0])); tb.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            cell = tb.cell(i, j); cell.text = str(c)
            for r in cell.paragraphs[0].runs: r.font.size = Pt(10); r.bold = (i == 0)
    d.add_paragraph()
def fig(path, cap, w=5.6):
    d.add_picture(path, width=Inches(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = d.add_paragraph(cap); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True; c.runs[0].font.size = Pt(9)

t0 = d.add_heading("Customer-Support Intent Routing with Out-of-Scope Detection", 0)
p("CMP020L016 Deep Learning Applications | Project 26 | Milestone 3: Application and Testing", True)
p("Student: Siddu Boda    Student ID: A00105681")
p(f"Code: {REPO}\nModel file: {REPO}/releases/tag/v1")

h("1. Overview")
p("The application takes a customer-support message and decides which of 150 support intents it belongs to. "
  "When the message is not something the bot was built to handle, it declines politely and hands over to a human agent. "
  "It wraps the DistilBERT model fine-tuned in Milestone 2 (CLINC150 Plus, 151 labels including out-of-scope) in a small Flask web app.")
p("Out-of-scope rule: the message is declined when the model's top class is the out-of-scope class, or when its top softmax probability "
  f"is below a threshold. The threshold was swept from 0.50 to 0.90 on the validation set and chosen by out-of-scope F1; the best value was {m['chosen_threshold']}.")

h("2. Design")
table([["Browser page", "Flask /api/route", "Router (predictor.py)", "JSON reply"],
       ["Text box, sample chips,\nconfidence bar", "Validates input:\nstring, non-empty, <= 500 chars", "Tokenizer (max 64 tokens)\n-> DistilBERT -> softmax\n-> threshold test", "intent, confidence,\nrouted, reply"]])
p("The model is loaded once at start-up and runs on CPU, so the app needs no GPU. Weights (about 250 MB) are too large for a normal GitHub file, "
  "so they are published as a release asset. fetch_model.py downloads them and checks a SHA-256 checksum before use.")
p("Files: app.py (routes), predictor.py (model logic), export_model.py (reproduces training on a Colab GPU and writes the model, threshold, metrics and parity samples), "
  "templates/index.html (interface), tests/test_app.py (14 tests), .devcontainer (GitHub Codespaces).")

h("3. How to run")
p("Codespaces: open the repository in a GitHub Codespace. It installs the packages, downloads the model and starts the app on port 5000.")
p("Locally:\n  python -m venv .venv && source .venv/bin/activate\n  pip install -r requirements.txt\n  python fetch_model.py\n  python app.py          (http://localhost:5000)\n  python -m pytest -q -s tests")

h("4. The application")
fig("shots/home.jpg", "Figure 1. Start page with sample messages.", 5.4)
fig("shots/routed.jpg", "Figure 2. An in-scope message is routed. The bar shows confidence; the tick marks the threshold.", 5.4)
fig("shots/oos.jpg", "Figure 3. An out-of-scope message is declined with a polite reply.", 5.4)

h("5. Model results")
p("Training setup (Milestone 2, Experiment 2): DistilBERT, learning rate 3e-5, batch 16, 3 epochs, AdamW, max length 64, seed 42, best checkpoint by validation loss. "
  "export_model.py re-ran this on a T4 GPU to produce the files the app uses.")
table([["Split", "Accuracy", "In-scope acc.", "OOS precision", "OOS recall", "OOS F1"],
       ["Validation", P(v["accuracy"]), P(v["in_scope_accuracy"]), P(v["oos_precision"]), P(v["oos_recall"]), P(v["oos_f1"])],
       ["Test (once)", P(t["accuracy"]), P(t["in_scope_accuracy"]), P(t["oos_precision"]), P(t["oos_recall"]), P(t["oos_f1"])]])
sw = m["validation_sweep"]
table([["Threshold", "Accuracy", "OOS precision", "OOS recall", "OOS F1"]] +
      [[f"{s['threshold']:.2f}", P(s["accuracy"]), P(s["oos_precision"]), P(s["oos_recall"]), P(s["oos_f1"])] for s in sw])
p("Raising the threshold catches more out-of-scope messages but also rejects more valid ones, so accuracy and precision fall. "
  "The best F1 was at the lowest value tested (0.50), so the sweep suggests the model's own out-of-scope class already does most of the work. "
  "Validation precision is low because the validation set has only 100 out-of-scope messages among 3,100; the test set has 1,000, which gives a more reliable picture.")

h("6. Testing")
table([["Test", "What it checks", "Result"],
       ["Parity", "20 validation messages: intent and confidence from the app on CPU match the GPU export (confidence within 0.01)", "Pass"],
       ["Invalid input", "Missing text, empty, spaces only, number, list, null, 501 characters, JSON list, plain string, non-JSON body all return HTTP 400", "Pass (9 + 1)"],
       ["Boundary", "Exactly 500 characters is accepted", "Pass"],
       ["Unseen messages", "3 new in-scope and 3 new out-of-scope messages", "In-scope 3 of 3 routed; out-of-scope 3 of 3 declined"],
       ["CPU speed", "30 requests after warm-up", "Median 18 ms, max 20 ms"]])
p("All 14 tests pass, also from a fresh clone of the repository using the downloaded model. The unseen-message test uses only six messages, so it is a sanity check, not a measurement of accuracy; the test-set numbers in section 5 are the measurement.")

h("7. Limitations")
p("The model only knows the 150 CLINC150 intents (banking, travel, utilities and similar), so real company intents would need new training data. "
  "Out-of-scope messages that look like a known intent (for example 'tell me a joke' is a real intent in this dataset) are routed, not declined. "
  "Confidence scores from a fine-tuned transformer are often over-confident, so a high score is not a guarantee. "
  "Input is limited to 500 characters and the model reads only the first 64 tokens.")

h("8. Use of AI tools")
p("AI assistance (Claude) was used to help write the app code, the tests and a draft of this report. The model training, results and screenshots come from running the code described above. "
  "The student should review and edit this declaration to match their own account of how the work was done.")
d.save("Milestone3_Report_SidduBoda_A00105681.docx")
