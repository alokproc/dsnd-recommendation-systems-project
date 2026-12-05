# Recommendations with IBM – Article Recommendation System

Udacity Data Scientist Nanodegree – Course 5 project (Unsupervised Machine Learning and Recommendation Systems).

This project analyses how users interact with articles on the IBM Watson Studio community platform and builds several
recommendation engines that suggest new articles a user is likely to read. All of the data is in
`data/user-item-interactions.csv` (45,993 interactions between 5,149 users and 714 articles; each row records that a user
viewed an article, with the article title).

## What is in the notebook

| Part | Method | Highlights |
|------|--------|-----------|
| I. Exploratory data analysis | Descriptive statistics | 17 interactions without an email are treated as one `unknown_user`; the median user viewed 3 articles, the most active 364; article 1429 is the most viewed (937 views). |
| II. Rank-based recommendations | Most interactions | `get_top_articles` / `get_top_article_ids` – used for brand-new users. |
| III. User-user collaborative filtering | Cosine similarity on a binary user-item matrix | `find_similar_users`, `user_user_recs`, and an improved `user_user_recs_part2` that breaks ties by the neighbours' activity and the articles' popularity. |
| IV. Content-based recommendations | TF-IDF on titles → LSA (TruncatedSVD, 50 dims) → K-means (50 clusters) | `make_content_recs` recommends the most popular articles from the same topic cluster; k chosen with the elbow plot and silhouette scores. |
| V. Matrix factorisation | SVD of the user-item matrix | Discussion of how many latent features to keep (accuracy is misleading because only 0.9% of the matrix is 1; recall is used instead, ~200 features), article-to-article recommendations by cosine similarity of the latent vectors, and a plan for offline evaluation and an online A/B test. |

All of the project's built-in tests pass (`project_tests.py` and the asserts in the notebook).

## Files

| Path | Description |
|------|-------------|
| `Recommendations_with_IBM.ipynb` | The completed, executed notebook |
| `Recommendations_with_IBM.html` | HTML export of the notebook |
| `data/user-item-interactions.csv` | User-article interaction data |
| `project_tests.py`, `top_5.p`, `top_10.p`, `top_20.p` | Test helpers and expected results provided by Udacity |
| `requirements.txt` | Python dependencies |

## Running it

```bash
git clone https://github.com/alokproc/dsnd-recommendation-systems-project.git
cd dsnd-recommendation-systems-project
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Recommendations_with_IBM.ipynb   # Kernel -> Restart & Run All
```

## Built with

pandas, NumPy, scikit-learn (TfidfVectorizer, TruncatedSVD, KMeans, cosine_similarity), matplotlib, Jupyter.

## Acknowledgements

Data provided by IBM Watson Studio through Udacity.
