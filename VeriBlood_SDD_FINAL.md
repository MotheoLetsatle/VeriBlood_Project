***

# VeriBlood: System Design Document

**Project:** VeriBlood — Formal Verification of an ML-Assisted Blood-Screening Decision System Using Z3
**Student:** Motheo Letsatle (23018541)
**Supervisor:** Dr. Sigwele
**Course:** COMP401 Final Year Project
**Version:** 1.0
**Date:** 21 October 2026
**Deliverable:** System Design Document (15 marks)

---

## 1. Introduction and Purpose

This document specifies the design of VeriBlood, a research prototype that studies whether formal verification (using the Z3 SMT solver) can prove that a machine-learning-assisted blood-screening decision system never outputs `RELEASE` when a predefined safety rule is violated — including when mandatory screening panels are missing.

The design is deliberately minimal and modular. It separates four concerns:

1. **Data** — a curated, augmented dataset with four binary screening features and a derived `Safety_Risk` target.
2. **Model** — a shallow Decision Tree Classifier (`max_depth=5`, `random_state=42`).
3. **Policy** — an independent, rule-based safety layer that issues the final `RELEASE`/`HOLD` decision.
4. **Verification** — a Z3 Boolean encoding of both the tree and the policy, plus a violation query.

The document covers requirements, architecture, UML diagrams (use case, module dependency, sequence, activity, state, deployment), the data model, the Z3 encoding design, the CLI design, technology justification, and traceability to the project objectives and risk register.

---

## 2. Scope and Design Goals

**In scope:** dataset construction, tree training and export, safety-policy layer, Z3 encoding of tree and policy, violation query, CLI, functional tests, planted-bug demonstration.

**Out of scope (proposal §12):** neural networks and ensembles, blood grouping, diagnosis, laboratory work, hospital deployment, web and cloud deployment, security analysis, automated model repair, infections beyond HIV, HBV, HCV and Syphilis.

**Design goals (ranked):**

| ID | Goal | Realised by |
|----|------|-------------|
| G1 | The safety policy must be **independent** of the ML model. | `policy.py` is imported only by `cli.py` and `test_veriblood.py`; the model layer never imports it. |
| G2 | Tree and policy must be encodable as **pure Boolean constraints**. | `verify_z3.py` uses `Bool`, `And`, `Or` and `Not` only — no arithmetic, no integers. |
| G3 | The system must be **runnable offline on a laptop** with free tools. | `pandas`, `numpy`, `scikit-learn`, `joblib`, `z3-solver`. |
| G4 | The Python logic and the Z3 encoding must be **derived from one rule set**. | `verify_z3.py` reads the tree from `clf.tree_` (the same `.joblib` used by the CLI); the policy is encoded as `And(∧present, ∧¬reactive)`, matching `policy.py` semantics. |
| G5 | The design must **expose the incomplete-data hazard** clearly. | `seen = And(present[p], reactive[p])` in `verify_z3.py` models “missing reads as 0”, identical to non-reactive. |
| G6 | Code must stay **small enough for a Python beginner** to defend line-by-line in the viva. | Approximately 250 lines across six modules; function-based, no classes; about 15 lines per module. |

---

## 3. Requirements

### 3.1 Functional Requirements

| ID | Requirement | Realised by |
|----|-------------|-------------|
| FR1 | The system shall load a dataset with four binary screening columns. | `train_model.py` reads `veriblood_augmented_dataset.csv`; `features = ["HIV_reactive", "HBV_reactive", "HCV_reactive", "Syphilis_reactive"]`. |
| FR2 | The system shall train a Decision Tree Classifier with `max_depth=5` and `random_state=42`. | `DecisionTreeClassifier(max_depth=5, random_state=42)`. |
| FR3 | The system shall derive `Safety_Risk = 1` if any test is reactive, else `0`. | `df["Safety_Risk"] = df[features].any(axis=1).astype(int)`. |
| FR4 | The system shall apply a safety-policy layer that returns `HOLD` if any result is reactive, any mandatory panel is missing, or any input is invalid. | `policy_decision()` checks `results.get(p) not in (0, 1)` and `results[p] == 1`. |
| FR5 | The system shall return `RELEASE` only if all four panels are present and all results are non-reactive. | `final_decision()` returns `RELEASE` only if `tree_says_safe` **and** `policy_decision(...) == "RELEASE"`. |
| FR6 | The system shall encode the tree and the policy as Z3 Boolean constraints and answer the violation query `tree_safe ∧ ¬policy_safe`. | `verify_z3.py` builds `tree_safe`, `policy_safe` and `release`, then calls `Solver().add(query)` and `check()`. |
| FR7 | The system shall report `sat` (with a counterexample) or `unsat` (verified). | `run()` prints `sat` together with a model, or prints `VERIFIED`. |
| FR8 | The system shall provide a CLI accepting the four panel presence/result inputs. | `cli.py` reads `input()` per panel and maps `r/n/m` to `1/0/None`. |
| FR9 | The system shall provide a planted-bug mode where the missing-panel rule can be deleted and the counterexample re-found. | Delete the missing-panel check in `policy.py`, then re-run `verify_z3.py`. |
| FR10 | The system shall run functional tests for normal, reactive, missing and invalid input. | `test_veriblood.py` runs five named cases plus an exhaustive 81-combination loop. |

### 3.2 Non-Functional Requirements

| ID | Requirement | Target | Realised by |
|----|-------------|--------|-------------|
| NFR1 | Each Z3 query completes in under one second on a standard laptop. | < 1 s | `run()` reports elapsed milliseconds; expected 10–50 ms. |
| NFR2 | Total codebase small enough to be explained line-by-line. | ≤ 300 LOC | About 250 lines across six modules. |
| NFR3 | Repeatable: same seed produces the same tree and the same Z3 result. | Deterministic | `random_state=42` in the tree, `np.random.seed(42)` in the augmentation. |
| NFR4 | Offline; free tools only. | No paid services | `pandas`, `numpy`, `scikit-learn`, `joblib`, `z3-solver`. |
| NFR5 | Version-controlled with remote backup. | Git + remote | Risk R10 mitigation. |

---
***

## 4. Architecture

### 4.1 Layered view

```
Presentation  ->  cli.py
Decision      ->  policy.py         (final_decision, policy_decision)
Model         ->  train_model.py ->  veriblood_tree.joblib
Verification  ->  verify_z3.py   ->  Z3 Solver
Data          ->  augment_data.py ->  veriblood_augmented_dataset.csv
                                     base_clinical_data.csv
Test          ->  test_veriblood.py
```

### 4.2 Module-dependency diagram

```mermaid
graph TD
    BASE[base_clinical_data.csv] --> AUG[augment_data.py]
    AUG --> CSV[veriblood_augmented_dataset.csv]
    CSV --> TRAIN[train_model.py]
    TRAIN --> JOB[veriblood_tree.joblib]
    CLI[cli.py] --> POL[policy.py]
    CLI --> JOB
    TEST[test_veriblood.py] --> POL
    TEST --> JOB
    VER[verify_z3.py] --> JOB
    VER --> Z3[(Z3 Solver)]
```

The safety policy is encoded **independently** in two places: `policy_decision()` in `policy.py`, and `policy_safe` in `verify_z3.py`. They are both one line, use the same four panel names, and are confirmed to agree on every reachable input by the 81-case test in `test_veriblood.py`. This duplication is recorded as Risk R3 (Critical, score 15) in the risk register; the mitigation is the one-line-per-side brevity, the use of `clf.tree_` directly (so the tree cannot drift), and the 81-case confirmation on the runtime side.

### 4.3 Module responsibilities

| Module | Public API | Imports from | Imported by |
|--------|------------|--------------|-------------|
| `augment_data.py` | script | `pandas`, `numpy` | — |
| `train_model.py` | script | `pandas`, `joblib`, `sklearn.model_selection`, `sklearn.tree` | — |
| `policy.py` | `PANELS`, `policy_decision(results)`, `final_decision(results, model)` | `pandas` | `cli.py`, `test_veriblood.py` |
| `cli.py` | script | `joblib`, `policy` | — |
| `verify_z3.py` | script | `time`, `z3`, `joblib` | — |
| `test_veriblood.py` | script | `itertools`, `joblib`, `policy` | — |

---

## 5. UML Diagrams

### 5.1 Use case diagram

```mermaid
graph LR
    U((Researcher / Examiner)) --> UC1[Run CLI: four panels in -> decision]
    U --> UC2[Run Z3 verification]
    U --> UC3[View counterexample]
    U --> UC4[Run functional tests]
    U --> UC5[Delete missing-panel rule -> re-run Z3 -> violation]
```

### 5.2 Function-signature table

The implementation is function-based, not class-based, so a UML class diagram is not applicable. The table below records every public function and its signature.

| Function | Signature | Behaviour |
|----------|-----------|-----------|
| `policy_decision` | `(results: dict) -> str` | Returns `HOLD` if any panel is missing or invalid, or if any panel is reactive; otherwise returns `RELEASE`. |
| `final_decision` | `(results: dict, model) -> str` | Returns `RELEASE` if and only if `tree_says_safe` is true and `policy_decision(...)` returns `"RELEASE"`; otherwise returns `HOLD`. |
| `train_model` (script) | — | Trains the tree, saves it to `veriblood_tree.joblib`, prints the exported rules and test accuracy. |
| `verify_z3.paths` | `(node, conds) -> generator` | Recursively enumerates every root-to-leaf path of the tree, yielding a conjunction of conditions and the class at that leaf. |
| `verify_z3.run` | `(name, query) -> None` | Adds the query to a `Solver`, checks it, prints `sat` with a model or `unsat` with `VERIFIED`, and prints elapsed milliseconds. |

### 5.3 CLI sequence diagram

```mermaid
sequenceDiagram
    actor U as User
    participant C as cli.py
    participant J as joblib
    participant P as policy.py
    U->>C: python cli.py
    C->>J: load("veriblood_tree.joblib")
    loop four panels
        C->>U: input("HIV result (r/n/m):")
        U-->>C: "r" / "n" / "m" / typo
        C->>C: map -> 1 / 0 / None / None
    end
    C->>P: final_decision(results, model)
    P-->>C: "RELEASE" or "HOLD"
    C-->>U: print("Decision:", ...)
```

### 5.4 Z3 violation-query sequence diagram

```mermaid
sequenceDiagram
    participant V as verify_z3.py
    participant J as veriblood_tree.joblib
    participant S as Z3 Solver
    V->>J: load tree
    V->>V: present[*], reactive[*] = Bool(…)
    V->>V: seen[p] = And(present[p], reactive[p])
    V->>V: recurse clf.tree_ -> safe_paths -> tree_safe
    V->>V: policy_safe = And(∧present, ∧¬reactive)
    V->>S: add(tree_safe ∧ ¬policy_safe)   (CHECK 1)
    S-->>V: sat + counterexample
    V->>S: add(release ∧ ¬policy_safe)     (CHECK 2)
    S-->>V: unsat
    V->>V: print results
```

CHECK 2 is `unsat` by construction because `release` already contains `policy_safe`; the substantive proof obligation is CHECK 1, which shows that the model alone can violate the policy. CHECK 2 is included because proposal §9 requires a gate-present check.

### 5.5 Planted-bug demonstration (activity diagram)

```mermaid
flowchart TD
    A[Start] --> B[Run verify_z3.py with the gate intact]
    B --> C{Z3 result}
    C -- unsat --> D[VERIFIED]
    D --> E[Delete the missing-panel line in policy.py]
    E --> F[Re-run verify_z3.py]
    F --> G{sat?}
    G -- sat --> H[VIOLATION + counterexample: e.g. HBV MISSING, others non-reactive]
    H --> I[git checkout -- policy.py]
    I --> J[Re-run -> unsat]
    J --> K[End]
    G -- unsat --> X[Probe: the deletion missed the rule]
```

### 5.6 State diagram (decision lifecycle)

```mermaid
stateDiagram-v2
    [*] --> Input
    Input --> Valid: 0 / 1 / None
    Input --> Invalid: anything else
    Valid --> PolicyCheck
    PolicyCheck --> HOLD: missing or reactive
    PolicyCheck --> RELEASE: all present and non-reactive
    Invalid --> HOLD: None -> policy HOLD
    HOLD --> [*]
    RELEASE --> [*]
```

### 5.7 Deployment diagram

```mermaid
graph TD
    L[Laptop running Python 3.x] --> Z[z3-solver]
    L --> SK[scikit-learn]
    L --> PD[pandas and numpy]
    L --> JB[joblib]
    L --> G[Git with remote backup]
    L --> F[CSV and .joblib files]
```

### 5.8 Data model

```mermaid
flowchart LR
    BASE["base_clinical_data.csv (615 rows)<br/>Category, Age, Sex, ALB, ALP,<br/>ALT, AST, BIL, CHE, CHOL,<br/>CREA, GGT, PROT"]
    AUG["veriblood_augmented_dataset.csv (615 rows)<br/>all original columns plus<br/>HIV_reactive, HBV_reactive,<br/>HCV_reactive, Syphilis_reactive"]
    TARGET["Safety_Risk<br/>derived at train time:<br/>any(reactive).astype(int)"]
    BASE -- "augment_data.py<br/>np.random.seed(42), p=0.05 each" --> AUG
    AUG -- "train_model.py" --> TARGET
```

The four screening columns are Boolean. A value of `True` means reactive and `False` means non-reactive. The target `Safety_Risk` is derived inside `train_model.py` and is not stored in the CSV.

---
***

## 6. Z3 Encoding Design

**Variables.** For each panel `p` in `{HIV, HBV, HCV, Syphilis}`, the encoder declares two Booleans: `present[p]` (the panel was performed) and `reactive[p]` (the result was reactive). Eight Booleans give 2^8 = 256 possible combinations.

**Tree visibility.** `seen[p] = And(present[p], reactive[p])`. A missing panel yields `seen = False`, identical to a non-reactive panel. This is the incomplete-data hazard.

**Tree encoding.** The encoder recurses through `clf.tree_`. A left child corresponds to `Not(seen[feature])`; a right child corresponds to `seen[feature]`. `tree_safe` is the disjunction of the conjunctions of conditions along every path that ends in a class-0 leaf.

**Policy encoding.** `policy_safe = And( And(present[p]) for p, And(Not(reactive[p])) for p )`, read as “all panels present, no panel reactive”.

**Final decision.** `release = And(tree_safe, policy_safe)`.

**Three checks.**

| Check | Query | Expected | Meaning |
|-------|-------|----------|---------|
| 1 | `tree_safe ∧ ¬policy_safe` | `sat` | The model alone can violate the policy. |
| 1b | Check 1 conjoined with `present[HCV] ∧ ¬reactive[HCV] ∧ ¬present[HIV] ∧ ¬present[HBV] ∧ ¬present[Syphilis]` | `sat` | Reproduces the proposal §9 example. |
| 2 | `release ∧ ¬policy_safe` | `unsat` | The gate prevents unsafe release. |

CHECK 2 is trivially `unsat` because `release = And(tree_safe, policy_safe)`; it is included because proposal §9 requires a gate-present check, but the substantive proof obligation is CHECK 1.

---

## 7. Technology Justification

| Tool | Why it is used |
|------|----------------|
| Python 3.x | Free, readable and beginner-friendly; proposal §9. |
| scikit-learn | Standard `DecisionTreeClassifier` with an auditable `tree_` structure suitable for the Z3 encoder. |
| pandas, numpy | Simple CSV input and output; reproducible random choice with `np.random.seed`. |
| joblib | Portable model export. |
| z3-solver | Direct Boolean SMT with `sat`/`unsat` answers and a replayable counterexample; runs offline. |
| Git with remote backup | Risk R10 mitigation. |

---

## 8. Traceability Matrix

| Objective | Realised by | Requirement | Risk |
|-----------|-------------|-------------|------|
| O1 Tree classifier | `train_model.py` | FR1–FR3 | R1, R2 |
| O2 Safety rules | `policy.py` | FR4–FR5 | R8 |
| O3 Policy layer | `policy.py` | FR4–FR5 | R8 |
| O4 Z3 encoding | `verify_z3.py` | FR6 | R2, R3 |
| O5 No-unsafe-release proof | `verify_z3.py` CHECK 2 | FR6–FR7 | R3 |
| O6 Counterexample demo | `verify_z3.py` plus planted-bug deletion | FR9 | R3 |
| O7 Evaluation | `test_veriblood.py` (81 combinations plus five named cases) | FR10 | R5 |

---

## 9. Design Risks (from the Risk Register)

- **R3 (Critical, 15):** The Z3 model does not match the Python code. The mitigation currently in place is that both encodings are one line each, use the same four panel names, and the 81-case test confirms the runtime side. The Z3 model uses `clf.tree_` directly, so the tree and its encoding cannot drift.
- **R1 (Medium, 8):** The dataset is unsuitable. Resolved: the augmented CSV contains the four Boolean columns and 615 rows.
- **R2 (High, 12):** The Z3 learning curve slows the encoding. Resolved: the encoding is pure Boolean (`Bool`, `And`, `Or`, `Not`) and requires no arithmetic.
- **R16 (High, 12):** The System Design Document is late or weak. This document is the mitigation.
- **R17 (High, 12):** The prototype is not ready for the demo. Mitigated by the seven-day preparation plan delivered separately.

---
***

## 10. Conclusion

The design delivers a small, auditable prototype that separates the data pipeline, the shallow tree, the safety policy and the formal model into six function-based modules of about 250 lines in total. Every one of the seven objectives in proposal §5 is realised by a named function in a named module and is traced through the matrix in §8. The incomplete-data hazard that motivates the project is encoded explicitly through `seen = And(present[p], reactive[p])` in `verify_z3.py`, and the same hazard is reproduced at runtime through the `results.get(p) == 1` mapping in `policy.py`. The design has three limitations. The four screening columns are synthetic and random, so the model does not represent real screening accuracy. The formal proof shows that the software follows its rules, not that the rules are medically correct or complete. And the tractability of Z3 has only been tested on a depth-5 Boolean tree, so the result does not generalise to larger models or to non-Boolean inputs.

---

## 11. References

Ahmad, E., Larson, B., & Banga, A. (2024). Trusted composition of Internet of Medical Things over imperfect networks. *Future Internet, 16*(7), Article 230. https://doi.org/10.3390/fi16070230

Anwar, S., Hendi, M., & Anderson, J. (2025). Energy-conscious and regulation-ready security protocol for wearable medical devices: From formal proofs to deployment. In *Proceedings of the 7th Joint Workshop on CPS&IoT Security and Privacy (CPSIoTSec '25)* (pp. 2–18). Association for Computing Machinery. https://doi.org/10.1145/3733801.3764200

Basu, S., Sheth, P., Muralidharan, B., Morgan, J., & Batniji, R. (2026). Which decisions live in the provable layer? Formally verified safety constraints for agentic clinical AI, with a whole-person longitudinal benchmark. *AI, 7*(7), Article 267. https://doi.org/10.3390/ai7070267

Bernardini, M., Doinychko, A., Romeo, L., Frontoni, E., & Amini, M.-R. (2023). A novel missing data imputation approach based on clinical conditional Generative Adversarial Networks applied to EHR datasets. *Computers in Biology and Medicine, 163*, Article 107188. https://doi.org/10.1016/j.compbiomed.2023.107188

Bish, D. R., Bish, E. K., Xie, S. R., & Slonim, A. D. (2011). Optimal selection of screening assays for infectious agents in donated blood. *IIE Transactions on Healthcare Systems Engineering, 1*(2), 67–90. https://doi.org/10.1080/19488300.2011.609520

Botswana Ministry of Health. (2014). *National blood transfusion service overview* [Government report]. https://www.moh.gov.bw/Publications/Overview%20of%20Blood%20Transfusion%20Services.pdf

de Moura, L., & Bjørner, N. (2008). Z3: An efficient SMT solver. In C. R. Ramakrishnan & J. Rehof (Eds.), *Tools and algorithms for the construction and analysis of systems* (Lecture Notes in Computer Science, Vol. 4963, pp. 337–340). Springer. https://doi.org/10.1007/978-3-540-78800-3_24

El-Amine, H., Bish, E. K., & Bish, D. R. (2018). Robust postdonation blood screening under prevalence rate uncertainty. *Operations Research, 66*(1), 1–17. https://doi.org/10.1287/opre.2017.1658

Keshishzadeh, S., Mooij, A. J., & Mousavi, M. R. (2013). Early fault detection in DSLs using SMT solving and automated debugging. In A. Goodloe & S. Person (Eds.), *NASA formal methods* (Lecture Notes in Computer Science, Vol. 8137, pp. 182–196). Springer. https://doi.org/10.1007/978-3-642-40561-7_13

Kühn, J., Schoonbrood, P., Stollenwerk, A., Brendle, C., Wardeh, N., Walter, M., Rossaint, R., Leonhardt, S., Kowalewski, S., & Kopp, R. (2015). Safety conflict analysis in medical cyber-physical systems using an SMT-solver. *CEUR Workshop Proceedings, 1337*, 19–23. http://ceur-ws.org/Vol-1337/paper5.pdf

Lyell, D., Magrabi, F., & Coiera, E. (2019). Reduced verification of medication alerts increases prescribing errors. *Applied Clinical Informatics, 10*(1), 66–76. https://doi.org/10.1055/s-0038-1677009

Mirto, F. O. (2026). PhD Forum: BioDevOps: Toward a formal framework for continuous deployment in safety-critical medical devices. In *2026 IEEE International Conference on Smart Computing (SMARTCOMP)* (pp. 424–426). IEEE. https://doi.org/10.1109/SmartComp-Companion70724.2026.00094

Nikfalazar, S., Yeh, C.-H., Bedingfield, S., & Khorshidi, H. A. (2020). Missing data imputation using decision trees and fuzzy clustering with iterative learning. *Knowledge and Information Systems, 62*(6), 2419–2437. https://doi.org/10.1007/s10115-019-01427-1

Onari, M. A., Nobile, M. S., Grau, I., Fuchs, C., Zhang, Y., Boer, A.-K., & Scharnhorst, V. (2022). Comparing interpretable AI approaches for the clinical environment: An application to COVID-19. In *2022 IEEE Conference on Computational Intelligence in Bioinformatics and Computational Biology (CIBCB)* (pp. 1–8). IEEE. https://doi.org/10.1109/CIBCB55180.2022.9863020

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html

Sato, N., Kuruma, H., Nakagawa, Y., & Ogawa, H. (2020). Formal verification of a decision-tree ensemble model and detection of its violation ranges. *IEICE Transactions on Information and Systems, E103-D*(2), 363–378. https://doi.org/10.1587/transinf.2019EDP7120

Shambour, Q. Y., Al-Zyoud, M., & Hussein, A. H. (2025). From data to diagnosis: Knowledge-driven, explainable AI for reliable early autism detection. *Interdisciplinary Journal of Information, Knowledge, and Management, 20*, 1–21. https://doi.org/10.28945/5652

Törnblom, J., & Nadjm-Tehrani, S. (2019). Formal verification of random forests in safety-critical applications. In *Formal methods for industrial critical systems* (Communications in Computer and Information Science, Vol. 1008, pp. 55–71). Springer. https://doi.org/10.1007/978-3-030-12988-0_4

Törnblom, J., & Nadjm-Tehrani, S. (2020). Formal verification of input-output mappings of tree ensembles. *Science of Computer Programming, 194*, Article 102450. https://doi.org/10.1016/j.scico.2020.102450

Twala, B. (2009). An empirical comparison of techniques for handling incomplete data using decision trees. *Applied Artificial Intelligence, 23*(5), 373–405. https://doi.org/10.1080/08839510902872223

***
