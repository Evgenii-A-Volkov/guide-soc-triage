import re, sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

out = sys.argv[1]
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.8))
sec.top_margin, sec.bottom_margin = Inches(0.7), Inches(0.6)

FONT = "Times New Roman"
normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.0

def runs(p, text):
    # **bold**, *italic* and [text](url) markup
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif m := re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", part):
            add_link(p, *m.groups())
        elif part.startswith("*"):
            p.add_run(part[1:-1]).italic = True
        else:
            p.add_run(part)
    return p

def add_link(p, label, url):
    rid = p.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    col = OxmlElement("w:color"); col.set(qn("w:val"), "1F4E9A"); rpr.append(col)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = label; t.set(qn("xml:space"), "preserve"); r.append(t)
    h.append(r)
    p._p.append(h)

def bottom_rule(p):
    ppr = p._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "808080")):
        b.set(qn(f"w:{k}"), v)
    bdr.append(b)
    ppr.append(bdr)

def heading(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.bold = True; r.font.size = Pt(13)
    bottom_rule(p)

def para(text, after=4):
    p = runs(doc.add_paragraph(), text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(after)
    return p

def bullet(text, style="List Bullet"):
    p = runs(doc.add_paragraph(style=style), text)
    p.paragraph_format.space_after = Pt(2)
    return p


t = doc.add_paragraph()
r = t.add_run("Data Science Final Project Proposal"); r.bold = True; r.font.size = Pt(18)
t.paragraph_format.space_after = Pt(2)
para("**Team:** Mainul Kabir, Evgenii Volkov")

heading("1. Project Title")
para("Classifying and Prioritizing Security Incidents for SOC Triage Using the Microsoft GUIDE Dataset")

heading("2. Project Description")
para("Security Operations Center (SOC) analysts must review large numbers of alerts, and most of them turn out "
     "not to be real attacks. In this project, we will build a machine learning pipeline that classifies each security "
     "incident as **TruePositive**, **BenignPositive**, or **FalsePositive** and helps analysts decide which incidents to "
     "handle first.")
para("The raw data is stored at three levels (evidence → alerts → incidents), so our first step is to combine it into "
     "one table with one row per incident (identified by OrgId and IncidentId). We will then clean the data: handling "
     "missing values and placeholder values, and adding missing-value flags where missingness itself may carry meaning. "
     "ActionGrouped and ActionGranular are labels for a different task, so we will exclude them to avoid leakage. In "
     "security data, extreme values are often real attacks, so we will transform skewed features (log transform, "
     "RobustScaler) instead of deleting outliers.")
para("For feature engineering, we will encode high-cardinality ID columns (such as OrgId and DetectorId) using bin "
     "counting, frequency encoding, and feature hashing, and build time-based, alert-behavior, and entity-history "
     "features (how often the same device, account, or file appears in other incidents). EDA will examine class "
     "imbalance, feature distributions, how well features separate the three classes, and drift between train and "
     "test (KS test, PSI).")
para("We will then train and compare supervised models – Logistic Regression (L1/L2), a Decision Tree, Random Forest, "
     "Extra Trees, and Gradient Boosting (LightGBM/XGBoost) – against a simple baseline and an unsupervised Isolation "
     "Forest. Besides the official train/test split, we will test models on held-out organizations and on later time "
     "periods to see how well they generalize to new customers and future data. Models will be tuned with "
     "cross-validation and evaluated with macro-F1, precision, recall, and PR/ROC curves, with bootstrap confidence "
     "intervals and paired tests for model comparison. We will also compare models trained with and without our "
     "engineered features to measure the value of our preprocessing, and explain the best model with permutation "
     "importance and SHAP values.")
para("Finally, we will evaluate the model as a triage tool: check probability calibration, estimate how much of the "
     "queue can be closed automatically as FalsePositive at 99% precision, and compare our ranking with expert queue "
     "priorities.")

heading("3. Dataset(s) We Plan to Use")
para("**Microsoft Security Incident Prediction (GUIDE)** – Kaggle", after=0)
para("[https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction]"
     "(https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction)", after=2)
para("A real-world enterprise security dataset released by Microsoft:", after=2)
bullet("About 13 million evidence records, 1.6 million alerts, and 1 million incidents labeled by SOC analysts")
bullet("Data from 6,100 organizations and 9,100 unique detectors, covering 441 MITRE ATT&CK techniques")
bullet("45 categorical, numerical, and time features, plus labels and IDs")
bullet("Official 70/30 train/test split, stratified by triage grade, OrgId, and DetectorId")
bullet("Expert queue-priority ranks for 9,980 test incidents in 499 organizations")
para("References: Freitas et al., *AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for "
     "Security*, arXiv:2407.09017; Freitas et al., *Adaptive Incident Prioritization for Security Operations at Scale*, "
     "arXiv:2607.16963.", after=0).paragraph_format.space_before = Pt(4)

heading("4. Team Members and Roles")
bullet("**Mainul Kabir:** data aggregation, cleaning, and feature engineering")
bullet("**Evgenii Volkov:** EDA, feature analysis, and model training and evaluation")
bullet("**Both:** review each other’s work and write the final report together")

doc.core_properties.author = "Mainul Kabir, Evgenii Volkov"
doc.core_properties.title = "Data Science Final Project Proposal"
doc.save(out)
print("saved", out)




