# Journal Submission & Open-Source DOI Quick-Start Guide

Everything required by Scopus / Web of Science (SCIE) journal submission portals (Elsevier Editorial Manager, Springer Nature Snapp, and IEEE Author Portal) is now pre-built in `paper/`.

---

## 1. Mint Your Free Permanent Data & Code DOI in 3 Minutes (Gap 5 Bonus!)

Journals strongly favor manuscripts with a live GitHub + Zenodo DOI link in the *Data and Code Availability* section:

1. **GitHub Upload (1 min):** Create a new public repository named `AgriPlan-India-PCO` on GitHub and push this workspace (or upload the contents of `paper/AgriPlan_India_GitHub_Zenodo_Release.zip`).
2. **Zenodo DOI (2 min):** Log in to https://zenodo.org with GitHub (or upload `paper/AgriPlan_India_GitHub_Zenodo_Release.zip` directly under **New Upload**), select **Software / Dataset**, and click **Publish** — Zenodo immediately assigns a citable permanent DOI (`10.5281/zenodo.XXXXXXX`) reading your `CITATION.cff` automatically!

---

## 2. Best Target Journals for Your Paper

| Journal & Publisher | Indexing & Quartile | Best Manuscript File to Upload | Why It Fits Strongly |
| :--- | :---: | :--- | :--- |
| ***Computers and Electronics in Agriculture*** *(Elsevier)* | SCIE / Scopus **Q1** | `PCO_Climate_Smart_Crop_Planning_Manuscript.docx` + `Highlights.docx` + `Cover_Letter_to_Editor.docx` | Top global venue for agricultural ML DSS; explicitly values spatio-temporal validation, conformal UQ, and open code. |
| ***Agricultural Systems*** *(Elsevier)* | SCIE / Scopus **Q1** | `PCO_Climate_Smart_Crop_Planning_Manuscript.docx` + `Highlights.docx` + `Cover_Letter_to_Editor.docx` | Published De Clercq & Mahdi (2024) on Indian rice yields — your paper directly extends that line to 15 crops + CGWB water Pareto optimization! |
| ***Smart Agricultural Technology*** / ***Heliyon*** *(Elsevier)* | Scopus **Q1 / Q2** | `PCO_Climate_Smart_Crop_Planning_Manuscript.docx` + `Highlights.docx` | Fast peer-review turnaround; published Dey et al. (2024), which your leakage audit & PCO framework directly advance. |
| ***Scientific Reports*** *(Nature Portfolio)* | SCIE / Scopus **Q1** | `PCO_Climate_Smart_Crop_Planning_Manuscript.docx` or `overleaf_ieee_submission.zip` | Published Rani et al. (2023); welcomes rigorous empirical multi-scale Indian sustainability studies (SDG 2 & 13). |
| ***IEEE Access*** / **IEEE Conferences (IGARSS / Agro-Geoinformatics / ICCCNT)** | SCIE / Scopus | `PCO_Climate_Smart_Crop_Planning_IEEE.pdf` + `overleaf_ieee_submission.zip` | Exact 6-page IEEE two-column formatting already compiled and verified. |

---

## 3. Exact Portal Upload Mapping (`paper/` Folder)

- **Main Manuscript (Word):** `paper/PCO_Climate_Smart_Crop_Planning_Manuscript.docx`
- **Main Manuscript (IEEE Two-Column PDF):** `paper/PCO_Climate_Smart_Crop_Planning_IEEE.pdf`
- **LaTeX Source Archive (Overleaf / IEEE / Springer):** `paper/overleaf_ieee_submission.zip`
- **Journal Bullet Highlights (<=85 chars each):** `paper/Highlights.docx` (and `paper/Highlights.txt`)
- **Cover Letter to Editor-in-Chief:** `paper/Cover_Letter_to_Editor.docx`
- **Open-Source Code & Dataset Release Bundle:** `paper/AgriPlan_India_GitHub_Zenodo_Release.zip`
