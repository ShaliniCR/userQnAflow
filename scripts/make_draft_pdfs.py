"""Generate the three DRAFT review manuscripts in tests/fixtures/pdfs/ used to test the Q&A flow.

They are clearly marked drafts written for this demo (not peer reviewed). DOIs use 10.5555, the
prefix reserved for test and example DOIs, so they never collide with real publications.

    python scripts/make_draft_pdfs.py
"""
import json
from pathlib import Path

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "pdfs"

COMMON = {"pmid": "", "authors": "ResearchOS Demo Team", "journal": "Draft manuscript (not peer reviewed)",
          "year": 2026, "status": "draft"}

DRAFTS = [
    {
        **COMMON,
        "file": "draft_glp1_obesity_review.pdf",
        "title": "GLP-1 Receptor Agonists for Obesity: Mechanisms, Efficacy and Safety",
        "doi": "10.5555/researchos.draft.001",
        "sections": [
            ("Abstract",
             "Glucagon-like peptide-1 (GLP-1) receptor agonists were developed for type 2 diabetes and are now "
             "established treatments for chronic weight management. This draft review summarises how these drugs "
             "reduce body weight, the size of the effect reported in randomised trials of semaglutide and the dual "
             "GIP/GLP-1 receptor agonist tirzepatide, the most common adverse events, and open questions about "
             "weight regain after discontinuation and long-term outcomes."),
            ("1. Introduction",
             "Obesity is a chronic, relapsing disease associated with type 2 diabetes, cardiovascular disease, "
             "fatty liver disease, osteoarthritis and several cancers. Lifestyle intervention typically produces a "
             "mean weight loss of 3 to 5 percent that is difficult to sustain, while bariatric surgery produces "
             "larger and more durable losses but is invasive. Incretin-based drugs have narrowed this gap. GLP-1 is "
             "a gut hormone released after meals that stimulates glucose-dependent insulin secretion, suppresses "
             "glucagon and slows gastric emptying. Native GLP-1 is degraded within minutes by the enzyme "
             "dipeptidyl peptidase-4, so therapeutic agonists are engineered to resist degradation and to bind "
             "albumin, which allows once-weekly injection in the case of semaglutide and tirzepatide."),
            ("2. Mechanisms of weight loss",
             "Weight loss with GLP-1 receptor agonists is driven mainly by reduced energy intake rather than "
             "increased energy expenditure. Receptors in the hypothalamus, particularly the arcuate nucleus, and in "
             "the hindbrain mediate increased satiety and reduced hunger. Patients commonly report fewer food "
             "cravings and a lower preference for energy-dense foods. Delayed gastric emptying contributes to early "
             "satiety, although this effect partly attenuates with continued dosing. Tirzepatide additionally "
             "activates the glucose-dependent insulinotropic polypeptide (GIP) receptor. The contribution of GIP "
             "agonism is still debated, but dual agonism produces greater mean weight loss than GLP-1 agonism alone "
             "in head-to-head and cross-trial comparisons."),
            ("3. Efficacy in randomised trials",
             "In the STEP 1 trial, adults with obesity or overweight without diabetes who received once-weekly "
             "semaglutide 2.4 mg plus lifestyle intervention lost a mean of about 15 percent of body weight over 68 "
             "weeks, compared with about 2.4 percent with placebo. In SURMOUNT-1, tirzepatide at the highest dose "
             "(15 mg) produced a mean weight loss of about 20 percent over 72 weeks. Weight loss is smaller in "
             "people with type 2 diabetes, a pattern seen across incretin trials. Responses vary widely between "
             "individuals: a minority lose less than 5 percent, while others lose more than 25 percent. Blood "
             "pressure, glycaemic control, lipids and markers of liver fat improve alongside weight loss. In the "
             "SELECT cardiovascular outcomes trial, semaglutide reduced major adverse cardiovascular events by about "
             "20 percent in people with established cardiovascular disease and overweight or obesity without "
             "diabetes."),
            ("4. Safety and tolerability",
             "Gastrointestinal adverse events are the most common: nausea, vomiting, diarrhoea and constipation, "
             "usually mild to moderate and concentrated during dose escalation. Slow up-titration over several "
             "months reduces their frequency, and discontinuation because of adverse events typically occurs in "
             "about 4 to 7 percent of trial participants. Gallbladder events, including gallstones, are more "
             "frequent, partly reflecting rapid weight loss. Pancreatitis has been reported but a causal increase "
             "has not been firmly established. A boxed warning about medullary thyroid carcinoma is based on rodent "
             "findings; its relevance to humans remains uncertain. Loss of lean mass accounts for a substantial "
             "fraction of the weight lost, commonly estimated at a quarter to a third, which has prompted interest "
             "in combining treatment with resistance exercise and adequate protein intake, especially in older "
             "adults."),
            ("5. Discontinuation and weight regain",
             "Obesity pharmacotherapy appears to work only while it is taken. In the STEP 1 extension, participants "
             "who stopped semaglutide regained about two thirds of the weight they had lost within one year, and "
             "cardiometabolic improvements largely reversed. Randomised withdrawal designs such as STEP 4 and "
             "SURMOUNT-4 showed that continuing treatment maintained weight loss whereas switching to placebo led "
             "to regain. These findings support viewing these drugs as long-term therapy, which raises questions "
             "about cost, supply, adherence and the optimal maintenance dose."),
            ("6. Open questions and limitations",
             "Most trials lasted under two years and enrolled selected populations, so long-term safety, effects in "
             "adolescents and older adults, and outcomes such as mortality need further study. Real-world adherence "
             "is lower than in trials, and discontinuation is common within the first year. Oral formulations and "
             "newer multi-receptor agonists may increase efficacy further but bring their own tolerability "
             "questions. This draft review relies on published summary results and has not been peer reviewed."),
        ],
    },
    {
        **COMMON,
        "file": "draft_microbiome_immunotherapy_review.pdf",
        "title": "The Gut Microbiome as a Modulator of Immune Checkpoint Inhibitor Response",
        "doi": "10.5555/researchos.draft.002",
        "sections": [
            ("Abstract",
             "Immune checkpoint inhibitors that block PD-1, PD-L1 or CTLA-4 produce durable responses in a subset "
             "of patients with melanoma, lung cancer and other tumours, but most patients do not respond. Growing "
             "preclinical and clinical evidence indicates that the composition of the gut microbiome influences "
             "response. This draft review covers the observational associations, proposed mechanisms, the effect of "
             "antibiotics, and early trials of faecal microbiota transplantation (FMT) in immunotherapy-refractory "
             "melanoma."),
            ("1. Background",
             "Checkpoint inhibitors release inhibitory signals on T cells, allowing an anti-tumour immune response "
             "to proceed. Tumour mutational burden, PD-L1 expression and pre-existing T-cell infiltration explain "
             "part of the variation in response, but a large share remains unexplained. Host factors outside the "
             "tumour, including the gut microbiome, have emerged as candidate modifiers. The intestinal microbiota "
             "shapes systemic immunity through antigen presentation, cytokine signalling and microbial metabolites "
             "that reach the circulation."),
            ("2. Observational associations",
             "Several cohort studies in patients with metastatic melanoma treated with anti-PD-1 therapy found that "
             "responders had higher gut microbial diversity than non-responders and were enriched for particular "
             "taxa, including members of the Ruminococcaceae family, Faecalibacterium, Bifidobacterium species and "
             "Akkermansia muciniphila in different cohorts. In mouse models, transferring stool from responding "
             "patients into germ-free mice improved tumour control under checkpoint blockade, whereas stool from "
             "non-responders did not, supporting a causal contribution. However, the taxa associated with response "
             "differ between studies, likely reflecting geography, diet, sequencing methods and small sample sizes, "
             "so no single microbial signature has been validated as a predictive biomarker."),
            ("3. Proposed mechanisms",
             "Proposed mechanisms include enhanced dendritic cell activation and antigen presentation, increased "
             "infiltration of CD8-positive T cells into tumours, and cross-reactivity between T cells primed "
             "against microbial antigens and tumour antigens. Microbial metabolites are also implicated: short-chain "
             "fatty acids such as butyrate have context-dependent effects. A high-fibre diet was associated with "
             "improved response in one melanoma cohort, while use of over-the-counter probiotic supplements was "
             "associated with lower microbial diversity, cautioning against unselected commercial probiotics."),
            ("4. Antibiotics and response",
             "Retrospective analyses across lung, kidney and bladder cancer have repeatedly associated antibiotic "
             "exposure shortly before or after starting checkpoint inhibitors with shorter progression-free and "
             "overall survival. Meta-analyses support this association, with the strongest effect for exposure in "
             "the weeks around treatment initiation. Confounding is a major limitation, because patients who need "
             "antibiotics are often sicker, so these data cannot establish causation. Nonetheless, they support "
             "antibiotic stewardship in patients about to begin immunotherapy."),
            ("5. Faecal microbiota transplantation trials",
             "Two early-phase trials tested FMT from patients who had responded to anti-PD-1 therapy, given together "
             "with re-challenge of anti-PD-1 in patients whose melanoma had progressed on it. Clinical benefit, "
             "including some objective responses, was observed in a minority of patients, roughly a third in one "
             "study, accompanied by increased intratumoural CD8 T-cell infiltration. A later phase 1 study combined "
             "FMT from healthy donors with first-line anti-PD-1 therapy and reported encouraging response rates. "
             "These trials were small, single arm and lacked placebo controls, so randomised trials are needed "
             "before FMT can be recommended."),
            ("6. Limitations and outlook",
             "Key gaps include reproducible biomarkers, standardised sampling and sequencing, donor selection "
             "criteria for FMT, and the safety of transferring microbiota to immunocompromised patients. Defined "
             "bacterial consortia and dietary interventions are being studied as more controllable alternatives to "
             "whole-stool transplantation. This draft review has not been peer reviewed."),
        ],
    },
    {
        **COMMON,
        "file": "draft_sleep_memory_review.pdf",
        "title": "Sleep and Memory Consolidation: Mechanisms and Effects of Sleep Loss",
        "doi": "10.5555/researchos.draft.003",
        "sections": [
            ("Abstract",
             "Sleep supports the consolidation of newly acquired memories. This draft review summarises behavioural "
             "evidence that sleep after learning improves retention, the roles proposed for slow-wave sleep and "
             "rapid eye movement (REM) sleep, the coordination of slow oscillations, sleep spindles and hippocampal "
             "sharp-wave ripples, and the effects of acute and chronic sleep restriction on learning and attention."),
            ("1. Behavioural evidence",
             "Since early studies comparing retention after sleep with retention after an equal period awake, many "
             "experiments have shown that a night of sleep, or even a daytime nap, after learning improves later "
             "recall of word pairs and other declarative material compared with equivalent time awake. Benefits are "
             "also seen for procedural skills such as finger-tapping sequences, where performance can improve after "
             "sleep without further practice. Effects tend to be larger for weakly encoded material and for "
             "information the learner expects to be tested on, suggesting that consolidation during sleep is "
             "selective rather than uniform."),
            ("2. Slow-wave sleep and active systems consolidation",
             "The active systems consolidation model proposes that memories encoded in the hippocampus are "
             "repeatedly reactivated during slow-wave sleep and gradually integrated into neocortical networks. "
             "Three oscillations are thought to coordinate this dialogue: neocortical slow oscillations below 1 Hz, "
             "thalamocortical sleep spindles at roughly 11 to 16 Hz, and hippocampal sharp-wave ripples. Ripples "
             "nested within spindles, which are in turn nested in the up-states of slow oscillations, are associated "
             "with better overnight retention. Experimentally enhancing slow oscillations with closed-loop auditory "
             "stimulation timed to their up-states has improved word-pair retention in several small studies, "
             "although replication has been mixed."),
            ("3. REM sleep",
             "The role of REM sleep is less settled. It has been linked to emotional memory processing, to the "
             "abstraction of rules and to creative problem solving, and animal studies suggest it supports synaptic "
             "pruning and strengthening of selected connections. Pharmacological suppression of REM sleep with "
             "antidepressants does not clearly impair declarative memory in humans, which argues against a "
             "necessary role for REM sleep in that form of consolidation."),
            ("4. Effects of sleep loss",
             "One night of total sleep deprivation before learning reduces hippocampal activity during encoding and "
             "impairs subsequent recall, in some studies by around 40 percent relative to rested controls. Chronic "
             "restriction to about six hours per night over two weeks produces cumulative deficits in sustained "
             "attention comparable to those after a night of total deprivation, while participants underestimate "
             "how impaired they are. Recovery sleep restores some functions quickly, but full recovery of attention "
             "after prolonged restriction can take several nights."),
            ("5. Practical implications and limitations",
             "Spacing study sessions and sleeping after learning are low-cost ways to improve retention, and later "
             "school start times for adolescents have been associated with longer sleep and better attendance. Many "
             "laboratory studies are small, use young healthy adults and short-term outcomes, and effect sizes vary "
             "considerably across tasks. Ageing reduces slow-wave sleep and spindle density, which may contribute to "
             "age-related memory decline, but causal evidence in humans is limited. This draft review has not been "
             "peer reviewed."),
        ],
    },
]


def build(draft: dict) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10.5, leading=15, alignment=TA_JUSTIFY)
    banner = ParagraphStyle("banner", parent=styles["BodyText"], fontSize=9, textColor="#9a3412")
    story = [
        Paragraph("DRAFT - sample manuscript for the ResearchOS Q&amp;A demo. Not peer reviewed.", banner),
        Spacer(1, 8),
        Paragraph(draft["title"], styles["Title"]),
        Paragraph(f"{draft['authors']} &nbsp;|&nbsp; {draft['journal']} &nbsp;|&nbsp; {draft['year']} "
                  f"&nbsp;|&nbsp; DOI {draft['doi']}", styles["Italic"]),
        Spacer(1, 14),
    ]
    for heading, text in draft["sections"]:
        story += [Paragraph(heading, styles["Heading2"]), Paragraph(text, body), Spacer(1, 6)]
    doc = SimpleDocTemplate(str(OUT / draft["file"]), pagesize=A4, title=draft["title"], author=draft["authors"],
                            leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(story)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    manifest = []
    for d in DRAFTS:
        build(d)
        manifest.append({k: v for k, v in d.items() if k != "sections"})
        print("wrote", OUT / d["file"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
