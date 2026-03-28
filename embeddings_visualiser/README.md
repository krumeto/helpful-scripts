## Embeddings Visualiser

Interactive Streamlit app for exploring text datasets with embeddings, UMAP projection, and nearest-neighbor lookup using Apple Embedding Atlas.

### What it does

- Uploads tabular data from `.csv`, `.parquet`, or `.xlsx` files.
- Lets you choose which column contains text.
- Cleans the selected column by dropping null or blank rows.
- Computes embeddings with a configurable `model2vec` model.
- Projects embeddings to 2D with UMAP.
- Computes cosine-similarity nearest neighbors per row.
- Renders an interactive atlas view and table.
- Exports an enriched parquet file with atlas metadata.

### Output columns

The exported parquet includes your original columns plus:

- `atlas_x`: X coordinate of the 2D UMAP projection.
- `atlas_y`: Y coordinate of the 2D UMAP projection.
- `atlas_neighbors`: nearest neighbors for each row in the form:
	- `ids`: list of neighbor row indices.
	- `distances`: list of cosine distances to those neighbors.

### Run

From the repository root:

```bash
cd embeddings_visualiser
uv run atlas_embeddings.py
```

Then open the local Streamlit URL shown in the terminal (usually `http://localhost:8501`).

### App workflow

1. Upload a file (`.csv`, `.parquet`, or `.xlsx`).
2. If the file is Excel with multiple sheets, select a sheet.
3. Choose the text column.
4. Optionally adjust advanced settings in the sidebar.
5. Click **Generate atlas**.
6. Explore the visualization and optionally download the enriched parquet output.

### Advanced settings

- `Model`: embedding model name (default: `minishlab/potion-base-32M`).
- `Batch size`: embedding batch size.
- `UMAP neighbors`: neighborhood size for UMAP.
- `UMAP min_dist`: minimum distance in UMAP projection.
- `KNN neighbors`: number of nearest neighbors to store per row.
- `Random state`: seed for deterministic projection.

### Notes

- The app requires at least 2 non-empty text rows after cleaning.
- Rows with null/blank text values are skipped and reported in the UI.
- Uploads are processed in memory; use the download button to keep generated output.