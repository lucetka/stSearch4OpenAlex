# stAlexSmart — Bibliometric Intelligence & Portfolio Analytics for OpenAlex

**stAlexSmart** is an interactive Streamlit web application for querying, analyzing, and visualizing scholarly literature from [OpenAlex](https://openalex.org). Built for editors, researchers, and portfolio strategists, it combines flexible OpenAlex API querying with bibliometric growth modeling, BCG-style strategic portfolio matrices, semantic clustering, AI-assisted topic synthesis and more. I continue to develop the app.

> **Live App:** https://alexsmart.streamlit.app/
> If it says it is sleeping, click the button to wake it up. If you see any errors such as 429, forbidden URLs and similar, please use your OpenAlex API key.
---

## Key Features

### 1. 🔍 Flexible OpenAlex Querying & Filtering
* **Multi-dimensional search:** Query by keywords alongside filters for **Publication Year**, **Journal / Venue** (with live OpenAlex source lookup), **Domain / Field / Subfield**, **Primary Topic**, **Work Type** (articles, reviews, preprints, etc.), and **Author Country**.
* **Smart pagination & API credit tracking:** Supports standard page-number pagination (up to 10,000 works without an API key) and automatic cursor pagination for larger datasets when an OpenAlex API key is provided, with live session credit usage tracking.
* **Data quality toggles:** Optional filters for requiring abstracts, requiring DOIs, and including OpenAlex expansion pack (`xpac`) works.

### 2. 🎯 Strategic BCG-Style Portfolio Matrix
* **4-Quadrant Portfolio Mapping:** Classifies topics, subfields, or journals into **Stars**, **Impact Pillars (Cash Cows)**, **Emerging / Question Marks**, and **Mature / Niche** based on growth vs. citation impact.
* **Multiple Growth Metrics (X-axis):** Switch between smoothed **CAGR**, **Share Slope** (% points/year via OLS linear regression), and **Volume Slope** (papers/year via OLS linear regression).
* **Dual Impact Benchmarks (Y-axis):**
  * **Global FWCI:** OpenAlex's field-weighted citation impact benchmarked against the global Subfield + Publication Year + Document Type mean (`1.0` = world average).
  * **Dataset-Relative Impact:** Internal cohort benchmark normalizing each paper's citations against the annual average *within your downloaded dataset*—ideal for differentiating titles within homogeneous or high-impact journal portfolios.

### 3. 🌱 Topic Growth, Impact & Emerging Trend Detection
* **Growth Treemaps & Tables:** Tracks annual volume changes (`Delta`), smoothed `CAGR`, and multi-year linear regression `SlopePerYear` across topics, subfields, or journals.
* **Impact Treemaps & Tables:** All time impact and specific IF window.

### 4. 🤖 More analytics & AI Synthesis
* **Over-Representation Profiling:** Compares a selected focus cohort (e.g., a **country** or **journal**) against the rest of the dataset across **Topics, Subfields, or Journals** to uncover distinct thematic strengths and specialization patterns.
* **TF-IDF + K-Means Clustering & 2D Embedding Map:** Automatically groups papers by title/abstract similarity, extracts top cluster keywords, and projects documents onto a 2D PCA/SVD semantic map.
* **Keyword & Topic Co-occurrence Network:** Builds interactive network graphs (`NetworkX` + `Plotly`) showing how author keywords or OpenAlex topics co-occur across the literature.
* **Optional OpenAI Synthesis:** Integrates with OpenAI models (using your own API key) to summarize research clusters, identify emerging themes, and synthesize literature landscapes.

### 5. Data Export
* Download the full enriched dataset—including reconstructed abstracts, FWCI, citation percentiles, primary/secondary topics, and country codes—as **CSV** or **Excel (`.xlsx`)**.

### 6. ...and more

---
## Planned Features
In no particular order:
* descriptive analysis/viz for each BCG quadrant
* add simply impact instead of FWCI to y axis choice?
* comparison mode
* journal-centricmode
* geographic analysis, collaborations, choropleth world maps and top-country rankings
* institution analytics
* temporal trends, new topic detection, burst detection
* keyword heatmaps
* preprint analysis, preprint conversion...
* papermill burst pattern, cooc retraction-topic
* more AI packages and dashboards for AI input
* scenario dashboards
* integration with CATALEX and other tools
* ...more

---
## Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd stSearch4OpenAlex
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```bash
   streamlit run stAlexSmart.py
   ```

---

## Configuration (Optional API Keys)

* **OpenAlex API Key & Email (`mailto`):** Enter in the app sidebar for higher rate limits, polite-pool routing, and cursor pagination beyond 10,000 records. *(Basic searches up to 10,000 records work without an API key.)*
* **OpenAI API Key:** Optional; only required if you want to run the AI cluster summarization / synthesis features.

---

## Repository Structure

* `stAlexSmart.py` — Main production Streamlit application.
* `requirements.txt` — Python package dependencies (`streamlit`, `pandas`, `numpy`, `requests`, `plotly`, `scikit-learn`, `networkx`, `openpyxl`, etc.).
* `search4OpenAlex.py` / `sandbox4OpenAlex.py` / `moldybread.py` — Earlier prototypes and legacy versions.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
