#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "embedding-atlas>=0.19.1",
#   "model2vec",
#   "numpy",
#   "openpyxl",
#   "pandas",
#   "pyarrow",
#   "scikit-learn",
#   "streamlit",
#   "umap-learn",
# ]
# ///

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import streamlit as st
import umap
from model2vec import StaticModel
from sklearn.neighbors import NearestNeighbors


DEFAULT_MODEL = "minishlab/potion-base-32M"
ATLAS_X_COLUMN = "atlas_x"
ATLAS_Y_COLUMN = "atlas_y"
ATLAS_NEIGHBORS_COLUMN = "atlas_neighbors"
SUPPORTED_EXTENSIONS = (".csv", ".parquet", ".xlsx")


@dataclass(frozen=True)
class AtlasSettings:
    model: str = DEFAULT_MODEL
    batch_size: int = 256
    umap_neighbors: int = 15
    umap_min_dist: float = 0.1
    knn_neighbors: int = 15
    random_state: int = 42


def _suffix_from_name(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {supported}")
    return suffix


def _resolve_suffix(source: str | Path | bytes | BinaryIO, file_name: str | None) -> str:
    if file_name is not None:
        return _suffix_from_name(file_name)
    if isinstance(source, (str, Path)):
        return _suffix_from_name(Path(source).name)
    raise ValueError("file_name is required when loading uploaded bytes.")


def _read_uploaded_bytes(source: bytes | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if hasattr(source, "getvalue"):
        return source.getvalue()
    data = source.read()
    if isinstance(data, str):
        return data.encode("utf-8")
    return data


def list_excel_sheets(source: str | Path | bytes | BinaryIO, file_name: str | None = None) -> list[str]:
    suffix = _resolve_suffix(source, file_name)
    if suffix != ".xlsx":
        return []

    if isinstance(source, (str, Path)):
        workbook = pd.ExcelFile(source)
    else:
        workbook = pd.ExcelFile(BytesIO(_read_uploaded_bytes(source)))
    return workbook.sheet_names


def load_input(
    source: str | Path | bytes | BinaryIO,
    *,
    file_name: str | None = None,
    sheet_name: str | int | None = None,
) -> pd.DataFrame:
    suffix = _resolve_suffix(source, file_name)

    if isinstance(source, (str, Path)):
        reader = source
    else:
        reader = BytesIO(_read_uploaded_bytes(source))

    if suffix == ".csv":
        return pd.read_csv(reader)
    if suffix == ".parquet":
        return pd.read_parquet(reader)
    if suffix == ".xlsx":
        resolved_sheet = 0 if sheet_name is None else sheet_name
        return pd.read_excel(reader, sheet_name=resolved_sheet)

    supported = ", ".join(SUPPORTED_EXTENSIONS)
    raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {supported}")


def choose_default_text_column(df: pd.DataFrame) -> str | None:
    if "question" in df.columns:
        return "question"

    string_like_columns = [
        column
        for column in df.columns
        if pd.api.types.is_string_dtype(df[column])
        or pd.api.types.is_object_dtype(df[column])
    ]
    if string_like_columns:
        return str(string_like_columns[0])

    if len(df.columns) == 0:
        return None

    return str(df.columns[0])


def normalize_text_column(df: pd.DataFrame, text_column: str) -> tuple[pd.DataFrame, int]:
    if text_column not in df.columns:
        cols = ", ".join(map(str, df.columns))
        raise ValueError(f"Column '{text_column}' not found. Available columns: {cols}")

    normalized = df.copy()
    non_null_mask = normalized[text_column].notna()
    normalized = normalized.loc[non_null_mask].copy()
    normalized[text_column] = normalized[text_column].astype(str)
    non_blank_mask = normalized[text_column].str.strip().ne("")
    normalized = normalized.loc[non_blank_mask].copy()

    skipped_rows = int(len(df) - len(normalized))
    if len(normalized) < 2:
        raise ValueError(
            f"Column '{text_column}' must contain at least 2 non-empty values after cleaning."
        )

    normalized.reset_index(drop=True, inplace=True)
    return normalized, skipped_rows


@lru_cache(maxsize=4)
def load_model(model_name: str) -> StaticModel:
    return StaticModel.from_pretrained(model_name)


def compute_embeddings(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    model = load_model(model_name)
    embeddings = model.encode(texts, batch_size=batch_size)
    return np.asarray(embeddings, dtype=np.float32)


def compute_umap_projection(
    embeddings: np.ndarray,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
) -> np.ndarray:
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="cosine",
        random_state=random_state,
    )
    coords = reducer.fit_transform(embeddings)
    return np.asarray(coords, dtype=np.float32)


def compute_neighbors(
    embeddings: np.ndarray,
    n_neighbors: int,
) -> list[dict[str, list[int] | list[float]]]:
    n_rows = embeddings.shape[0]
    if n_rows <= 1:
        return [{"ids": [], "distances": []} for _ in range(n_rows)]

    effective_k = min(n_neighbors + 1, n_rows)
    knn = NearestNeighbors(n_neighbors=effective_k, metric="cosine")
    knn.fit(embeddings)
    distances, indices = knn.kneighbors(embeddings)

    result: list[dict[str, list[int] | list[float]]] = []
    for row_idx, (row_ids, row_distances) in enumerate(zip(indices, distances)):
        ids: list[int] = []
        dists: list[float] = []

        for neighbor_id, distance in zip(row_ids.tolist(), row_distances.tolist()):
            if neighbor_id == row_idx:
                continue
            ids.append(int(neighbor_id))
            dists.append(float(distance))
            if len(ids) == n_neighbors:
                break

        result.append({"ids": ids, "distances": dists})

    return result


def build_atlas_dataframe(df: pd.DataFrame, text_column: str, settings: AtlasSettings) -> pd.DataFrame:
    prepared_df, _ = normalize_text_column(df, text_column)
    texts = prepared_df[text_column].tolist()

    embeddings = compute_embeddings(
        texts=texts,
        model_name=settings.model,
        batch_size=settings.batch_size,
    )
    coords = compute_umap_projection(
        embeddings=embeddings,
        n_neighbors=settings.umap_neighbors,
        min_dist=settings.umap_min_dist,
        random_state=settings.random_state,
    )
    neighbors = compute_neighbors(
        embeddings=embeddings,
        n_neighbors=settings.knn_neighbors,
    )

    enriched_df = prepared_df.copy()
    enriched_df[ATLAS_X_COLUMN] = coords[:, 0]
    enriched_df[ATLAS_Y_COLUMN] = coords[:, 1]
    enriched_df[ATLAS_NEIGHBORS_COLUMN] = neighbors
    return enriched_df


def dataframe_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()


@st.cache_resource(show_spinner=False)
def warm_model(model_name: str):
    return load_model(model_name)


@st.cache_data(show_spinner=False)
def load_uploaded_dataframe(
    file_bytes: bytes,
    file_name: str,
    sheet_name: str | None,
) -> pd.DataFrame:
    return load_input(file_bytes, file_name=file_name, sheet_name=sheet_name)


@st.cache_data(show_spinner=False)
def load_excel_sheet_names(file_bytes: bytes, file_name: str) -> list[str]:
    return list_excel_sheets(file_bytes, file_name=file_name)


def build_result_key(
    file_name: str,
    file_bytes: bytes,
    sheet_name: str | None,
    text_column: str,
    settings: AtlasSettings,
) -> tuple[Any, ...]:
    return (
        file_name,
        sha256(file_bytes).hexdigest(),
        sheet_name,
        text_column,
        settings.model,
        settings.batch_size,
        settings.umap_neighbors,
        settings.umap_min_dist,
        settings.knn_neighbors,
        settings.random_state,
    )


def build_component_key(result_key: tuple[Any, ...]) -> str:
    return "embedding-atlas-" + sha256(repr(result_key).encode("utf-8")).hexdigest()


def initialize_session_state() -> None:
    st.session_state.setdefault("result_key", None)
    st.session_state.setdefault("atlas_df", None)
    st.session_state.setdefault("skipped_rows", 0)
    st.session_state.setdefault("parquet_bytes", None)
    st.session_state.setdefault("error", None)


def render_sidebar() -> AtlasSettings:
    with st.sidebar:
        st.header("Settings")
        with st.expander("Advanced settings", expanded=False):
            model = st.text_input("Model", value=AtlasSettings.model)
            batch_size = st.number_input("Batch size", min_value=1, value=AtlasSettings.batch_size)
            umap_neighbors = st.number_input(
                "UMAP neighbors",
                min_value=2,
                value=AtlasSettings.umap_neighbors,
            )
            umap_min_dist = st.number_input(
                "UMAP min_dist",
                min_value=0.0,
                max_value=1.0,
                value=AtlasSettings.umap_min_dist,
                step=0.05,
            )
            knn_neighbors = st.number_input(
                "KNN neighbors",
                min_value=1,
                value=AtlasSettings.knn_neighbors,
            )
            random_state = st.number_input("Random state", value=AtlasSettings.random_state)

    return AtlasSettings(
        model=model.strip() or AtlasSettings.model,
        batch_size=int(batch_size),
        umap_neighbors=int(umap_neighbors),
        umap_min_dist=float(umap_min_dist),
        knn_neighbors=int(knn_neighbors),
        random_state=int(random_state),
    )


def resolve_sheet_name(file_bytes: bytes, file_name: str) -> str | None:
    if not file_name.lower().endswith(".xlsx"):
        return None

    sheet_names = load_excel_sheet_names(file_bytes, file_name)
    if len(sheet_names) <= 1:
        return sheet_names[0] if sheet_names else None

    return st.selectbox("Excel sheet", options=sheet_names)


def render_text_column_selector(df: pd.DataFrame) -> str | None:
    column_names = [str(column) for column in df.columns]
    if not column_names:
        return None

    default_text_column = choose_default_text_column(df)
    default_index = 0
    if default_text_column in column_names:
        default_index = column_names.index(default_text_column)

    return st.selectbox(
        "Text column",
        options=column_names,
        index=default_index,
        help="The selected column will be converted to strings before embedding.",
    )


def render_download(atlas_df: pd.DataFrame, original_file_name: str) -> None:
    output_name = f"{original_file_name.rsplit('.', 1)[0]}_atlas.parquet"
    st.download_button(
        "Download enriched parquet",
        data=st.session_state["parquet_bytes"],
        file_name=output_name,
        mime="application/octet-stream",
    )
    st.caption(
        f"Generated {len(atlas_df):,} rows with columns "
        f"`{ATLAS_X_COLUMN}`, `{ATLAS_Y_COLUMN}`, and `{ATLAS_NEIGHBORS_COLUMN}`."
    )



def render_app() -> None:
    from embedding_atlas.streamlit import embedding_atlas
    st.set_page_config(page_title="Atlas Upload App", layout="wide")
    initialize_session_state()
    settings = render_sidebar()

    st.title("Atlas Upload App")
    st.write(
        "Upload a CSV, Parquet, or Excel file, choose the text column to embed, "
        "and explore it with Apple Embedding Atlas."
    )
    st.caption("Uploads are not stored by the app. You can download the enriched parquet output.")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["csv", "parquet", "xlsx"],
        help="Supported formats: .csv, .parquet, .xlsx",
    )

    if uploaded_file is None:
        st.info("Upload a file to get started.")
        return

    file_bytes = uploaded_file.getvalue()
    sheet_name = resolve_sheet_name(file_bytes, uploaded_file.name)
    try:
        df = load_uploaded_dataframe(file_bytes, uploaded_file.name, sheet_name)
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        return

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    text_column = render_text_column_selector(df)
    if text_column is None:
        st.error("This file does not contain any columns to use as text.")
        return

    current_result_key = build_result_key(
        uploaded_file.name,
        file_bytes,
        sheet_name,
        text_column,
        settings,
    )

    with st.form("generate-atlas-form"):
        st.write("When you generate the atlas, blank and null rows in the selected column will be dropped.")
        submitted = st.form_submit_button("Generate atlas", type="primary")

    if submitted:
        if (
            st.session_state["result_key"] != current_result_key
            or st.session_state["atlas_df"] is None
            or st.session_state["error"] is not None
        ):
            try:
                warm_model(settings.model)
                with st.spinner("Computing embeddings and atlas projection..."):
                    _, skipped_rows = normalize_text_column(df, text_column)
                    atlas_df = build_atlas_dataframe(df, text_column, settings)
                st.session_state["atlas_df"] = atlas_df
                st.session_state["parquet_bytes"] = dataframe_to_parquet_bytes(atlas_df)
                st.session_state["skipped_rows"] = skipped_rows
                st.session_state["result_key"] = current_result_key
                st.session_state["error"] = None
            except Exception as exc:
                st.session_state["error"] = str(exc)
                st.session_state["atlas_df"] = None
                st.session_state["parquet_bytes"] = None

    if st.session_state["result_key"] != current_result_key:
        st.info("Click `Generate atlas` to refresh the visualization for the current file and settings.")
        return

    if st.session_state["error"]:
        st.error(st.session_state["error"])
        return

    atlas_df = st.session_state["atlas_df"]
    if atlas_df is None:
        return

    if st.session_state["skipped_rows"]:
        st.warning(f"Skipped {st.session_state['skipped_rows']} rows with null or blank text values.")
    else:
        st.success("All rows were included in the atlas.")

    render_download(atlas_df, uploaded_file.name)

    st.subheader("Embedding Atlas")
    embedding_atlas(
        atlas_df,
        key=build_component_key(current_result_key),
        text=text_column,
        x=ATLAS_X_COLUMN,
        y=ATLAS_Y_COLUMN,
        neighbors=ATLAS_NEIGHBORS_COLUMN,
        show_table=True,
    )


def launch() -> None:
    from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

    if get_script_run_ctx() is not None:
        render_app()
        return

    from streamlit.web import bootstrap

    bootstrap.run(str(Path(__file__).resolve()), is_hello=False, args=[], flag_options={})


if __name__ == "__main__":
    launch()
