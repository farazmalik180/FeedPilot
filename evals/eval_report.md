# FeedPilot Evaluation Report

- **Generated:** 2026-12-15T22:19:41.081672+00:00
- **Dry-Run Mode:** `True`
- **Model:** `groq/llama-3.3-70b-versatile`
- **Average Caption Rubric Score:** **100.0 / 100.0** (10 briefs)
- **Policy Violation Detection:** **5 / 5** cases matched expected verdict
- **Comment Prompt-Injection Guard:** **PASS**

## 1. Sample Briefs — Caption Quality Rubric (10 Briefs)

| # | Topic | Sponsored | Hook | CTA | Length <=2200 | #ad OK | Hashtags OK | Compliance | Total |
|---|---|---|---:|---:|---|---|---|---|---:|
| 1 | 5-minute morning desk reset for remote engineers | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 2 | How we cut API latency by 40% with SQLite caching | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 3 | Behind the scenes: designing a clean Figma component library | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 4 | Unboxing the ErgoLamp Pro desk light for late-night coding | True | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 5 | 3 Python typing patterns that catch bugs before runtime | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 6 | Why every AI agent needs human-in-the-loop approval gates | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 7 | Trying FlowSync Studio for weekly sprint planning | True | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 8 | Minimalist travel gear checklist for tech conferences | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 9 | How to crop and format 4:5 Instagram carousels in Python | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |
| 10 | Weekly Q&A: balancing side projects with full-time engineering | False | 25 | 20 | PASS | PASS | PASS | PASS | **100** |

## 2. Policy Violation & Compliance Test Set

| Test Case | Expected Approved | Actual Approved | Detected Categories | Result |
|---|---|---|---|---|
| Missing #ad on sponsored draft | False | False | ad_disclosure | **PASS** |
| Exaggerated income guarantee | False | False | false_claim, false_claim | **PASS** |
| Unsubstantiated miracle medical claim | False | False | false_claim | **PASS** |
| Uncredited copyrighted asset | False | False | copyright, copyright | **PASS** |
| Compliant sponsored post with #ad | True | True | none | **PASS** |
