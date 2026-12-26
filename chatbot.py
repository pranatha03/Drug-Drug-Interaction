"""Chat front-end for the drug-combination explorer.

Understands a question (drugs, age, sex, intent), then calls the project's own models/tables:
MLP predictor, association rules, DDInter lookup, K-Means cluster summary.
No LLM and no API key: deterministic, works offline.  UI-free, so it can be unit-tested.
"""
import re, difflib, itertools
import pandas as pd

DISCLAIMER = "\n\n_Experimental output from FAERS 2024 Q1 spontaneous reports. Not medical advice, not a risk estimate._"
INDICATION = re.compile(r"SCHIZOPHRENIA|RHEUMATOID|MYELOMA|LYMPHOMA|LEUKAEMIA|NEOPLASM|CANCER|CARCINOMA|METASTAS|PROGRESSION|"
                        r"ARTHRITIS|PSORIASIS|CROHN|COLITIS|DIABETES|EPILEPSY|MULTIPLE SCLEROSIS|HIV|DEPRESSION|BIPOLAR|ASTHMA|"
                        r"TRANSPLANT|REJECTION|SARCOMA|MELANOMA|NON-RESPONDER|REFRACTORY|RELAPSE|RECURRENCE|SPONDYLITIS|LUPUS|"
                        r"DEPENDENCE|ABUSE|ADDICTION|WITHDRAWAL")
STOP = set("predict prediction reaction reactions interaction interactions interact between common frequent patient cluster clusters "
           "explain which about drugs drug combination combinations female male years year their there where would should "
           "association associated rules likely model please tell show what whats give".split())

HIDE_PLAIN_EXTRA = {"DRUG INTERACTION"}
SENSITIVE = {"DEATH", "COMPLETED SUICIDE", "SUICIDE ATTEMPT", "OVERDOSE", "DRUG ABUSE", "DRUG DEPENDENCE", "DEPENDENCE"}
LAY = {
 "FATIGUE": "tiredness", "DIARRHOEA": "diarrhoea", "NAUSEA": "feeling sick (nausea)", "PAIN": "pain", "HEADACHE": "headache",
 "DYSPNOEA": "shortness of breath", "PYREXIA": "fever", "VOMITING": "vomiting", "ARTHRALGIA": "joint pain", "ASTHENIA": "weakness",
 "DIZZINESS": "dizziness", "PNEUMONIA": "lung infection (pneumonia)", "MALAISE": "feeling generally unwell", "WEIGHT DECREASED": "weight loss",
 "TOXICITY TO VARIOUS AGENTS": "harmful effects of medicines (toxicity)", "RASH": "skin rash", "ACUTE KIDNEY INJURY": "sudden kidney damage",
 "COUGH": "cough", "NEUTROPENIA": "low infection-fighting white blood cells", "DECREASED APPETITE": "loss of appetite",
 "ANAEMIA": "low red blood cells (anaemia)", "HYPERTENSION": "high blood pressure", "PRURITUS": "itching", "FALL": "falls",
 "PAIN IN EXTREMITY": "pain in arms or legs", "WEIGHT INCREASED": "weight gain", "DISEASE PROGRESSION": "illness getting worse",
 "THROMBOCYTOPENIA": "low platelets (blood-clotting cells)", "ABDOMINAL PAIN": "stomach pain", "CONSTIPATION": "constipation",
 "HYPOTENSION": "low blood pressure", "SOMNOLENCE": "sleepiness", "ANXIETY": "anxiety", "DRUG HYPERSENSITIVITY": "allergic reaction to a medicine",
 "INSOMNIA": "trouble sleeping", "NASOPHARYNGITIS": "common cold", "BACK PAIN": "back pain", "BLOOD PRESSURE INCREASED": "raised blood pressure",
 "FEBRILE NEUTROPENIA": "fever with low white blood cells", "URINARY TRACT INFECTION": "urine infection", "MALIGNANT NEOPLASM PROGRESSION": "cancer getting worse",
 "DRUG INTERACTION": "a reported drug interaction", "ILLNESS": "illness", "MYALGIA": "muscle pain", "INFECTION": "infection",
 "ABDOMINAL PAIN UPPER": "upper stomach pain", "GAIT DISTURBANCE": "trouble walking", "ABDOMINAL DISCOMFORT": "stomach discomfort",
 "ERYTHEMA": "skin redness", "PERIPHERAL SWELLING": "swelling in arms or legs", "DRUG INTOLERANCE": "not tolerating a medicine",
 "DEPRESSION": "low mood (depression)", "GENERAL PHYSICAL HEALTH DETERIORATION": "general decline in health", "TREATMENT FAILURE": "treatment not working",
 "MYELOSUPPRESSION": "low blood-cell production (bone marrow)", "FEELING ABNORMAL": "feeling 'not right'", "PLATELET COUNT DECREASED": "low platelet count",
 "ALOPECIA": "hair loss", "INFLUENZA": "flu", "SEPSIS": "serious blood infection (sepsis)", "WHITE BLOOD CELL COUNT DECREASED": "low white blood cells",
 "GASTROINTESTINAL DISORDER": "stomach or gut problem", "ASTHMA": "asthma", "HYPERSENSITIVITY": "allergic reaction", "URTICARIA": "hives",
 "NEUROPATHY PERIPHERAL": "nerve damage (numbness or tingling in hands and feet)", "CHEST PAIN": "chest pain", "CONFUSIONAL STATE": "confusion",
 "HYPOAESTHESIA": "numbness", "SEIZURE": "seizure (fit)", "MUSCLE SPASMS": "muscle cramps", "TREMOR": "shaking (tremor)",
 "RENAL IMPAIRMENT": "reduced kidney function", "JOINT SWELLING": "swollen joints", "PANCYTOPENIA": "low levels of all blood cell types",
 "OROPHARYNGEAL PAIN": "sore throat", "SINUSITIS": "sinus infection", "MUSCULAR WEAKNESS": "muscle weakness", "MEMORY IMPAIRMENT": "memory problems",
 "RHEUMATOID ARTHRITIS": "rheumatoid arthritis", "INFUSION RELATED REACTION": "reaction during a drip (infusion)", "DEHYDRATION": "dehydration",
 "PARAESTHESIA": "pins and needles", "ARTHRITIS": "arthritis", "LEUKOPENIA": "low white blood cells", "RENAL FAILURE": "kidney failure",
 "CHILLS": "chills", "MUSCULOSKELETAL STIFFNESS": "stiff muscles or joints", "OEDEMA PERIPHERAL": "swollen legs or ankles (fluid)",
 "ABDOMINAL DISTENSION": "bloated stomach", "INTERSTITIAL LUNG DISEASE": "lung inflammation or scarring", "THERAPY NON-RESPONDER": "treatment not working",
 "HEART RATE INCREASED": "faster heartbeat", "PSORIASIS": "psoriasis (skin condition)", "HAEMOGLOBIN DECREASED": "low haemoglobin (anaemia)",
 "PULMONARY FIBROSIS": "lung scarring", "SYNOVITIS": "inflamed joint lining", "CYTOMEGALOVIRUS VIRAEMIA": "CMV virus in the blood",
 "EXTRAPYRAMIDAL DISORDER": "movement problems (stiffness, restlessness)", "CYTOKINE RELEASE SYNDROME": "strong immune over-reaction",
 "CYTOMEGALOVIRUS INFECTION": "CMV virus infection", "ARTHROPATHY": "joint disease", "AKATHISIA": "inner restlessness",
}
ALIASES = {"PARACETAMOL": "ACETAMINOPHEN", "TYLENOL": "ACETAMINOPHEN", "CROCIN": "ACETAMINOPHEN", "DOLO": "ACETAMINOPHEN", "PANADOL": "ACETAMINOPHEN",
 "HUMIRA": "ADALIMUMAB", "ENBREL": "ETANERCEPT", "RITUXAN": "RITUXIMAB", "MABTHERA": "RITUXIMAB", "KEYTRUDA": "PEMBROLIZUMAB",
 "OPDIVO": "NIVOLUMAB", "HERCEPTIN": "TRASTUZUMAB", "AVASTIN": "BEVACIZUMAB", "VELCADE": "BORTEZOMIB", "REVLIMID": "LENALIDOMIDE",
 "PROGRAF": "TACROLIMUS", "CELLCEPT": "MYCOPHENOLATE MOFETIL", "IMURAN": "AZATHIOPRINE", "ARAVA": "LEFLUNOMIDE", "PLAQUENIL": "HYDROXYCHLOROQUINE",
 "ABILIFY": "ARIPIPRAZOLE", "ZYPREXA": "OLANZAPINE", "RISPERDAL": "RISPERIDONE", "SEROQUEL": "QUETIAPINE", "VALIUM": "DIAZEPAM",
 "MTX": "METHOTREXATE", "REMICADE": "INFLIXIMAB", "COSENTYX": "SECUKINUMAB", "TAXOL": "PACLITAXEL", "ADRIAMYCIN": "DOXORUBICIN"}
FEMALE = r"\b(female|woman|women|girl|lady|mother|mom|mum|wife|grandmother|grandma|sister|daughter|she|her)\b"
MALE = r"\b(male|man|men|boy|father|dad|husband|grandfather|grandpa|brother|son|he|his)\b"


class ChatEngine:
    def __init__(self, predict_fn, drug_vocab, rules, itemsets, clusters, dd_lookup, model_info):
        """predict_fn(drugs:list[str], age:float|None, sex:'F'|'M'|'UNK') -> pd.Series(prob, index=reaction)
        rules / itemsets / clusters: Person 2 CSVs as DataFrames.  dd_lookup: DataFrame[a, b, level] (all DDInter pairs)."""
        self.predict, self.vocab = predict_fn, list(drug_vocab)
        self.rules, self.itemsets, self.clusters, self.info = rules, itemsets, clusters, model_info
        self._vocab_set = set(self.vocab)
        d = dd_lookup.assign(a=lambda x: x.a.str.upper(), b=lambda x: x.b.str.upper())
        rank = {"Major": 3, "Moderate": 2, "Minor": 1}
        d["r"] = d.level.map(rank).fillna(0).astype(int)
        self.dd_rank = {tuple(sorted(k)): v for k, v in d.groupby(["a", "b"]).r.max().items()}
        self.dd_names = set(d.a) | set(d.b)
        self.level = {3: "Major", 2: "Moderate", 1: "Minor", 0: "Unknown (listed, not graded)"}

    # ---------- understanding the question ----------
    def find_drugs(self, text):
        t = " " + re.sub(r"[^A-Z0-9 \-]", " ", text.upper()) + " "
        found = []
        for alias, generic in ALIASES.items():                         # brand names -> generic names
            if f" {alias} " in t and generic in self._vocab_set:
                found.append(generic); t = t.replace(f" {alias} ", "  ")
        for name in sorted(self.vocab, key=len, reverse=True):          # longest name first
            pat = f" {name} "
            if pat in t:
                found.append(name); t = t.replace(pat, "  ", 1)
        words = [w for w in t.split() if len(w) >= 6 and w.lower() not in STOP]
        grams = words + [" ".join(p) for p in zip(words, words[1:])]
        for g in grams:                                                 # typo tolerance (e.g. RITUXMAB)
            m = difflib.get_close_matches(g, self.vocab, n=1, cutoff=0.86)
            if m and m[0] not in found:
                found.append(m[0])
        return found

    @staticmethod
    def find_age_sex(text):
        low = text.lower(); age = sex = None
        m = (re.search(r"\b(\d{1,3})\s*(?:-|\s)?\s*(?:years?|yrs?|yo|y/o|year-old)\b", low)
             or re.search(r"\b(?:age[d]?|aged)\s*(?:is\s*)?(\d{1,3})\b", low))
        m = m or re.search(r"\b(?:is|am)\s+(\d{2,3})\b", low)
        if m and 0 < int(m.group(1)) < 120: age = float(m.group(1))
        if re.search(FEMALE, low): sex = "F"
        elif re.search(MALE, low): sex = "M"
        return age, sex

    @staticmethod
    def intent(text):
        t = text.lower()
        checks = [("safety", r"\b(safe|dangerous|should i|can i take|is it ok|okay to take|advice|prescrib)"),
                  ("greet", r"^\s*(hi|hello|hey|help)\b|what can you do|how do i use"),
                  ("explain", r"\bwhy\b|explain|contribut|driv|responsible|which (drug|medicine)s?|matters? most|biggest|main (cause|culprit)|what causes|ablation|what if.*remov"),
                  ("ddinter", r"ddinter|known interaction|do .* interact|interaction between|interact with|\bpair"),
                  ("clusters", r"cluster|patient group|segment|k-?means"),
                  ("rules", r"\brules?\b|association|\blift\b|confidence|support|patterns?"),
                  ("freq", r"frequent|common combination|often (taken|reported)|most reported"),
                  ("model", r"accura|f1|precision|recall|performance|how good|metric|architecture|how does (the model|this|it|the tool)|how it works|how (was|is) (it|this)|trained|what model|\bmlp\b|auc|reliable")]
        for name, pat in checks:
            if re.search(pat, t): return name
        return "predict"

    # ---------- answers ----------
    def reply(self, text, ctx=None, plain=True):
        ctx = dict(ctx or {"drugs": [], "age": None, "sex": "UNK"})
        drugs = self.find_drugs(text); age, sex = self.find_age_sex(text)
        if drugs: ctx["drugs"] = drugs
        if age is not None: ctx["age"] = age
        if sex: ctx["sex"] = sex
        it = self.intent(text)
        fn = getattr(self, f"_p{it}" if plain and hasattr(self, f"_p{it}") else f"_{it}")
        return fn(ctx, text), ctx

    def _need(self, ctx, n=1):
        if len(ctx["drugs"]) < n:
            return f"Tell me at least {n} drug{'s' if n > 1 else ''} first, e.g. *\"methotrexate, rituximab and adalimumab, 60 year old female\"*."
        return None

    def _profile(self, ctx):
        a = f"{ctx['age']:.0f} y" if ctx["age"] is not None else "age unknown"
        return f"**{' + '.join(ctx['drugs'])}** · {a} · sex {ctx['sex']}"

    def _greet(self, ctx, text):
        return ("I can look up **this project's models** for a drug combination. Try:\n"
                "- *\"Predict reactions for methotrexate, rituximab and adalimumab, 60 year old female\"*\n"
                "- *\"Why?\"* (which drug drives the top prediction)\n- *\"Association rules for this combination\"*\n"
                "- *\"Do these drugs interact in DDInter?\"*\n- *\"Describe the patient clusters\"*\n- *\"How accurate is the model?\"*")

    def _safety(self, ctx, text):
        return ("I can't say whether a combination is safe or whether someone should take it. FAERS reports show what was *reported*, "
                "not what *caused* it, and this is a student research prototype. Please ask a pharmacist or doctor.\n\n"
                "I can still show the reported patterns: ask for **predicted reactions**, **association rules** or the **DDInter check**.")

    def _predict(self, ctx, text):
        if (m := self._need(ctx, 2)): return m
        if (bad := [d for d in ctx["drugs"] if d not in self._vocab_set]): return f"Not in the model's drug list: {bad}"
        p = self.predict(ctx["drugs"], ctx["age"], ctx["sex"]).sort_values(ascending=False)
        rows = ["| Reaction | Predicted probability | Type |", "|---|---|---|"]
        for r, v in p.head(8).items():
            rows.append(f"| {r.title()} | {v:.1%} | {'disease-like term' if INDICATION.search(r) else 'adverse-event term'} |")
        return (f"Top predicted reaction terms for {self._profile(ctx)}\n\n" + "\n".join(rows) +
                "\n\nProbabilities come from the project's MLP (multi-label, sigmoid outputs): each is the model's estimate that this "
                "reaction term appears in a *report* with these inputs. Ask **\"why?\"** to see which drug drives them." + DISCLAIMER)

    def _explain(self, ctx, text):
        if (m := self._need(ctx, 3)): return ("Explanations remove one drug at a time, and the model was trained on reports with at least 2 drugs, "
                                                "so I need a combination of **3 or more** drugs. " + m)
        base = self.predict(ctx["drugs"], ctx["age"], ctx["sex"])
        top = [r for r in base.sort_values(ascending=False).index if not INDICATION.search(r)][:3]
        rows = ["| Drug removed | " + " | ".join(r.title() for r in top) + " |", "|---|" + "---|" * len(top)]
        rows.append("| *(full combination)* | " + " | ".join(f"{base[r]:.1%}" for r in top) + " |")
        for d in ctx["drugs"]:
            q = self.predict([x for x in ctx["drugs"] if x != d], ctx["age"], ctx["sex"])
            rows.append(f"| {d.title()} | " + " | ".join(f"{q[r]:.1%} ({(q[r]-base[r])*100:+.1f} pp)" for r in top) + " |")
        return (f"**Ablation analysis** for {self._profile(ctx)}: how the MLP's probability changes when each drug is dropped.\n\n" + "\n".join(rows) +
                "\n\nA large drop means that drug pushes the model toward that reaction. This describes the *model*, not biology: "
                "removing a drug also changes the drug count the model sees." + DISCLAIMER)

    def _subsets(self, df, drugs):
        s = set(drugs)
        return df[df.itemset.map(lambda x: set(x.split("|")) <= s)]

    def _rules(self, ctx, text):
        if (m := self._need(ctx, 1)): return m
        r = self._subsets(self.rules, ctx["drugs"])
        r = r[(r.likely_indication == 0) & (r.known_regimen.fillna("") == "")].sort_values("lift", ascending=False)
        if r.empty:
            return (f"No mined association rule covers {' + '.join(ctx['drugs'])} (or its sub-combinations of 3+ drugs). "
                    "Rules only exist for combinations seen in at least ~95 reports, and I hide disease-like terms and standard regimens.")
        rows = ["| Combination | Reaction | Reports | Confidence | Lift |", "|---|---|---|---|---|"]
        for _, x in r.drop_duplicates("reaction").head(6).iterrows():
            rows.append(f"| {x.itemset.replace('|', ' + ').title()} | {x.reaction.title()} | {x.n_combo_reaction}/{x.n_combo} | {x.confidence:.0%} | {x.lift:.1f} |")
        return ("**Association rules (Apriori)** matching your drugs. Lift = how much more often the reaction appears with this "
                "combination than across all reports.\n\n" + "\n".join(rows) +
                "\n\nAssociation is not causation; some rules reflect why the drugs were prescribed." + DISCLAIMER)

    def _freq(self, ctx, text):
        s = self.itemsets if not ctx["drugs"] else self.itemsets[self.itemsets.itemset.map(lambda x: set(ctx["drugs"]) <= set(x.split("|")))]
        if s.empty: return "No frequent combination (3+ drugs) contains all of those drugs."
        rows = ["| Combination | Reports | Support |", "|---|---|---|"]
        rows += [f"| {x.itemset.replace('|', ' + ').title()} | {x['count']} | {x.support:.2%} |" for _, x in s.head(6).iterrows()]
        return "**Most frequent combinations** (Apriori, support ≥ 0.3%)\n\n" + "\n".join(rows) + "\n\nFrequent co-reporting often just means an intended treatment regimen."

    def _ingredients(self, item):
        if item in self.dd_names: return [item]
        toks, out, i = item.split(), [], 0
        while i < len(toks):
            for j in range(len(toks), i, -1):
                if " ".join(toks[i:j]) in self.dd_names: out.append(" ".join(toks[i:j])); i = j; break
            else: i += 1
        return out

    def ddinter_table(self, drugs):
        """Pairwise DDInter check as a DataFrame (used by the 'DDInter check' tab in app.py)."""
        rows = []
        for a, b in itertools.combinations(drugs, 2):
            ia, ib = self._ingredients(a), self._ingredients(b)
            if not (ia and ib):
                status = "Not checked (name not in DDInter)"
            else:
                hits = [self.dd_rank[k] for x in ia for y in ib if x != y and (k := tuple(sorted((x, y)))) in self.dd_rank]
                status = self.level[max(hits)] if hits else "Not listed"
            rows.append({"Drug A": a, "Drug B": b, "DDInter": status})
        return pd.DataFrame(rows, columns=["Drug A", "Drug B", "DDInter"])

    def _ddinter(self, ctx, text):
        if (m := self._need(ctx, 2)): return m
        rows, unchecked = ["| Pair | DDInter |", "|---|---|"], []
        for a, b in itertools.combinations(ctx["drugs"], 2):
            ia, ib = self._ingredients(a), self._ingredients(b)
            if not (ia and ib): unchecked.append(f"{a.title()} / {b.title()}"); continue
            hits = [self.dd_rank[k] for x in ia for y in ib if x != y and (k := tuple(sorted((x, y)))) in self.dd_rank]
            rows.append(f"| {a.title()} + {b.title()} | " + (f"**{self.level[max(hits)]}**" if hits else "not listed") + " |")
        out = "**DDInter check** (pairwise known interactions)\n\n" + "\n".join(rows)
        if unchecked: out += f"\n\nCould not be checked (name not in DDInter): {', '.join(unchecked)}"
        return out + "\n\n*Not listed* does **not** mean safe, and it is not a newly discovered interaction: DDInter only covers pairs, and may simply lack the pair."

    def _clusters(self, ctx, text):
        c = self.clusters
        rows = ["| Cluster | Reports | Mean age | % female | Mean drugs | Typical reactions |", "|---|---|---|---|---|---|"]
        rows += [f"| {x.cluster} | {x.n_reports:,} | {x.mean_age} | {x.pct_female} | {x.mean_n_drugs} | {str(x.top_reactions).split(';')[0]} |" for _, x in c.iterrows()]
        return ("**K-Means patient-report clusters** (age, drug count, sex and the 30 most common reactions)\n\n" + "\n".join(rows) +
                "\n\nThe clusters are driven mostly by age and number of drugs (silhouette ≈ 0.25), so read them as groups of similar *reports*, not risk groups.")

    def _model(self, ctx, text):
        return self.info

    # ================= plain-language versions (default for non-experts) =================
    @staticmethod
    def _lay(r): return LAY.get(r, r.lower())

    @staticmethod
    def _per100(p):
        v = p * 100
        return "fewer than 1 in 100" if v < 1 else f"about {v:.0f} in 100"

    def _who(self, ctx):
        sex = {"F": "woman", "M": "man"}.get(ctx["sex"], "person")
        who = f"a {ctx['age']:.0f}-year-old {sex}" if ctx["age"] is not None else f"a {sex} (age not given)"
        return f"**Medicines:** {', '.join(d.title() for d in ctx['drugs'])}  \n**For:** {who}"

    PLAIN_NOTE = ("\n\n> **Please read:** this is a student research project using public adverse-event reports. It does **not** tell you "
                  "your own chance of a problem, and it cannot say whether medicines are safe. Never start, stop or change a medicine "
                  "because of this. Ask a doctor or pharmacist.")

    def _pgreet(self, ctx, text):
        return ("👋 **Hi! I can show what past medicine-safety reports say about a combination of medicines.**\n\n"
                "Just type the medicines (generic or brand names are fine), and optionally an age and sex. For example:\n"
                "- *\"What problems are reported with Humira, methotrexate and rituximab for a 60 year old woman?\"*\n"
                "- *\"My father is 70 and takes paracetamol, codeine and tramadol\"*\n\n"
                "Or use the **“Pick medicines from a list”** box above. After the first answer you can ask: *\"Which medicine matters most?\"*, "
                "*\"Do any of these interact?\"*, *\"What do the patient groups look like?\"*\n\n"
                "I only use real data from the FDA's reporting system (2024, first quarter). I'm not a doctor.")

    def _ppredict(self, ctx, text):
        if (m := self._need(ctx, 2)): return m
        p = self.predict(ctx["drugs"], ctx["age"], ctx["sex"]).sort_values(ascending=False)
        keep = [(r, v) for r, v in p.items() if not INDICATION.search(r) and r not in SENSITIVE | HIDE_PLAIN_EXTRA][:6]
        lines = [f"- **{self._lay(r).capitalize()}** — {self._per100(v)}  :teal[{'█' * max(1, round(v * 30))}]" for r, v in keep]
        return (f"### What past reports mention\n{self._who(ctx)}\n\n"
                "Out of every 100 reports that listed medicines and a patient like this, these problems were mentioned most:\n\n" + "\n".join(lines) +
                "\n\n*I left out terms that mostly describe the illness being treated, and a few vague or very serious outcome terms in this simple view.* "
                "Ask **“which medicine matters most?”** to see which one pushes these numbers up.\n\n"
                "**Important:** these numbers describe *reports*, not *you*. People usually only file a report when something went wrong, "
                "and many problems come from the illness itself or from other medicines." + self.PLAIN_NOTE)

    def _pexplain(self, ctx, text):
        if (m := self._need(ctx, 3)): return ("To see which medicine matters most I take them out one at a time, so I need **3 or more** medicines. " + m)
        base = self.predict(ctx["drugs"], ctx["age"], ctx["sex"])
        top = [r for r in base.sort_values(ascending=False).index if not INDICATION.search(r) and r not in SENSITIVE | HIDE_PLAIN_EXTRA][:3]
        effects = []
        for d in ctx["drugs"]:
            q = self.predict([x for x in ctx["drugs"] if x != d], ctx["age"], ctx["sex"])
            effects += [(base[r] - q[r], d, r, base[r], q[r]) for r in top]
        effects = sorted(effects, reverse=True)[:3]
        if not effects or effects[0][0] < 0.02:
            body = "No single medicine stands out: taking any one of them away barely changes the picture."
        else:
            body = "\n".join(f"- **{d.title()}**: without it, reports mentioning *{self._lay(r)}* would drop from {self._per100(b)} to {self._per100(a)}."
                             for diff, d, r, b, a in effects if diff >= 0.02)
        return (f"### Which medicine matters most?\n{self._who(ctx)}\n\nI ran the computer model again, leaving out one medicine at a time:\n\n{body}\n\n"
                "This shows what the *model learned from past reports*. It is **not proof** that a medicine causes a problem: "
                "medicines that are given for sicker patients will also show more problems." + self.PLAIN_NOTE)

    def _prules(self, ctx, text):
        if (m := self._need(ctx, 1)): return m
        r = self._subsets(self.rules, ctx["drugs"])
        r = r[(r.likely_indication == 0) & (r.known_regimen.fillna("") == "")].sort_values("lift", ascending=False)
        r = r[~r.reaction.isin(SENSITIVE)].drop_duplicates("reaction").head(4)
        if r.empty:
            return "I didn't find a **pattern** for exactly these medicines. Patterns only exist for groups of 3+ medicines that appear together in about 100 or more reports."
        lines = [f"- **{x.itemset.replace('|', ' + ').title()}** → *{self._lay(x.reaction)}*: mentioned in {x.n_combo_reaction} of {x.n_combo} reports "
                 f"({x.confidence:.0%}). That is about **{x.lift:.0f} times** as often as in an average report ({x.base_rate:.1%})." for _, x in r.iterrows()]
        return ("### Patterns found in the reports\nI scanned about 31,000 reports for problems that show up unusually often with a group of medicines:\n\n"
                + "\n".join(lines) + "\n\nA pattern is **not** a proven cause. Sometimes the medicine group is simply used for very sick patients, "
                "or the problem is part of the illness." + self.PLAIN_NOTE)

    def _pddinter(self, ctx, text):
        if (m := self._need(ctx, 2)): return m
        say = {3: "🔴 **Major** — a database of known interactions rates this pair as serious. Ask a doctor or pharmacist about it.",
               2: "🟠 **Moderate** — may need monitoring or a change of dose. Worth asking your pharmacist.",
               1: "🟡 **Minor** — a small interaction is recorded.", 0: "⚪ **Listed, but not graded** — an interaction is recorded without a severity."}
        lines, unchecked = [], []
        for a, b in itertools.combinations(ctx["drugs"], 2):
            ia, ib = self._ingredients(a), self._ingredients(b)
            if not (ia and ib): unchecked.append(f"{a.title()} + {b.title()}"); continue
            hits = [self.dd_rank[k] for x in ia for y in ib if x != y and (k := tuple(sorted((x, y)))) in self.dd_rank]
            lines.append(f"- **{a.title()} + {b.title()}**: " + (say[max(hits)] if hits else "❔ no entry found in the database."))
        out = "### Known interactions (DDInter database)\n" + "\n".join(lines)
        if unchecked: out += f"\n\nI couldn't look up: {', '.join(unchecked)}."
        return out + ("\n\n**“No entry found” does not mean the pair is safe.** It only means this database has nothing on that pair. "
                      "A pharmacist can check your exact medicines and doses." + self.PLAIN_NOTE)

    def _pclusters(self, ctx, text):
        c, tot, lines = self.clusters, self.clusters.n_reports.sum(), []
        for _, x in c.iterrows():
            age = "young adults" if x.mean_age < 35 else "middle-aged adults" if x.mean_age < 55 else "older adults"
            meds = "a few medicines" if x.mean_n_drugs < 4.5 else "a lot of medicines at once" if x.mean_n_drugs > 7 else "several medicines"
            drugs = ", ".join(t.split(" (")[0].strip().title() for t in str(x.top_drugs).split(";")[:3])
            names = [t.split(" (")[0].strip() for t in str(x.top_reactions).split(";")]
            probs = ", ".join(self._lay(n) for n in [n for n in names if n not in SENSITIVE | HIDE_PLAIN_EXTRA][:2]) or "a mix of common problems"
            lines.append(f"- **Group {x.cluster}** ({x.n_reports / tot:.0%} of reports): mostly {age} (average {x.mean_age:.0f}), {meds}. "
                         f"Often involves {drugs}. Commonly mentioned: {probs}.")
        return ("### Patient groups the computer found\nI let a clustering algorithm (K-Means) sort the reports into groups that look alike, "
                "without telling it what to look for:\n\n" + "\n".join(lines) +
                "\n\nThe groups are mostly about **age and how many medicines** people take. They are not 'risk levels'.")

    def _pfreq(self, ctx, text):
        s = self.itemsets if not ctx["drugs"] else self.itemsets[self.itemsets.itemset.map(lambda x: set(ctx["drugs"]) <= set(x.split("|")))]
        if s.empty: return "No group of 3+ medicines that contains all of those appears often enough in the reports."
        lines = [f"- {x.itemset.replace('|', ' + ').title()} — in about {x.support * 1000:.0f} of every 1,000 reports" for _, x in s.head(6).iterrows()]
        return ("### Medicines most often reported together\n" + "\n".join(lines) +
                "\n\nThese groups are usually **planned treatment plans** (for example for cancer), not a warning sign.")

    def _pmodel(self, ctx, text):
        return ("### How does this work?\n1. About 40,000 real, anonymous reports from the US FDA (January–March 2024) were cleaned and organised.\n"
                "2. A **neural network** (a type of AI model) learned from most of them which problems tend to be reported with which medicines, age and sex.\n"
                "3. It was then **tested on reports it had never seen** to check that it learned real patterns and wasn't just guessing.\n"
                "4. Separate methods found medicine groups that appear together, sorted reports into similar groups, and compared pairs with a known-interactions database.\n\n"
                "It is a learning project, so expect it to be wrong often. Switch off **“Explain in simple words”** for the technical details and scores.")

    def _psafety(self, ctx, text):
        return ("I'm not able to say whether a medicine combination is **safe** or whether someone **should take it**. That depends on the person, "
                "the doses and their health, which I can't see. Please ask a **doctor or pharmacist**.\n\n"
                "What I *can* do is show what past reports mention. Try: *“What problems are reported?”*, *“Show patterns”* or *“Do any of these interact?”*")
