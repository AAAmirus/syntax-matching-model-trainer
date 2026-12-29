from __future__ import annotations

import importlib.util
import json
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st

if TYPE_CHECKING:
    from trainer.ml.inference import TirePredictor

BOTO3_AVAILABLE = importlib.util.find_spec("boto3") is not None

VERSIONS_DIR = Path("versions")
UPLOAD_DIR = Path("uploads")
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

S3_CONFIG_FILE = Path(".s3_config.json")


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime_ns: int) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_json(path: Path) -> dict[str, Any] | None:
    """Load JSON with automatic cache invalidation on file modification."""
    if not path.is_file():
        return None
    return _load_json_cached(str(path), path.stat().st_mtime_ns)


def load_s3_config() -> dict[str, str]:
    """Load S3 credentials from a local hidden file."""
    if S3_CONFIG_FILE.is_file():
        try:
            return json.loads(S3_CONFIG_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_s3_config(config: dict[str, str]) -> None:
    """Persist S3 credentials locally."""
    S3_CONFIG_FILE.write_text(json.dumps(config, indent=4), encoding="utf-8")


def upload_to_s3(file_path: Path, config: dict[str, str], target_key: str) -> None:
    """Execute file upload to S3-compatible storage (e.g., Yandex Cloud)."""
    if not BOTO3_AVAILABLE:
        raise ImportError("boto3 is required but not installed.")

    import boto3

    session = boto3.session.Session()
    client = session.client(
        service_name="s3",
        endpoint_url=config.get("endpoint_url", "https://storage.yandexcloud.net"),
        aws_access_key_id=config.get("access_key"),
        aws_secret_access_key=config.get("secret_key"),
        region_name=config.get("region", "ru-central1"),
    )
    client.upload_file(str(file_path), config.get("bucket"), target_key)


def find_version_archive(version_dir: Path) -> Path | None:
    """Locate the packaged archive corresponding to a version directory."""
    for ext in (".zip", ".tar", ".tar.gz"):
        potential_path = version_dir.parent / f"{version_dir.name}{ext}"
        if potential_path.is_file():
            return potential_path
    return None


@st.cache_resource(show_spinner=False)
def get_cached_predictor(model_dir_str: str) -> TirePredictor:
    """Cache model instance to prevent VRAM reallocation."""
    from trainer.ml.inference import TirePredictor

    return TirePredictor(Path(model_dir_str))


def _downsample_xy(xs: list[float], ys: list[float], max_points: int = 500) -> tuple[list[float], list[float]]:
    """Keep chart payloads small while preserving curve endpoints."""
    n = len(xs)
    if n <= max_points:
        return xs, ys
    step = max(1, n // max_points)
    dx, dy = xs[::step], ys[::step]
    if dx[-1] != xs[-1] or dy[-1] != ys[-1]:
        dx.append(xs[-1])
        dy.append(ys[-1])
    return dx, dy


def render_training_dynamics(history: dict[str, Any]) -> None:
    """Plot Training Dynamics (Loss) to identify overfitting points."""
    if not history or not history.get("full_log"):
        st.info("No training history available for this version.")
        return

    import plotly.graph_objects as go

    # Парсим напрямую без импорта pandas
    train_x, train_y = [], []
    eval_x, eval_y = [], []
    for entry in history["full_log"]:
        step = entry.get("step")
        if step is None:
            continue
        if entry.get("loss") is not None:
            train_x.append(step)
            train_y.append(entry["loss"])
        if entry.get("eval_loss") is not None:
            eval_x.append(step)
            eval_y.append(entry["eval_loss"])

    fig = go.Figure()
    if train_x:
        fig.add_trace(go.Scatter(
            x=train_x,
            y=train_y,
            mode="lines",
            name="Train Loss",
            line={"color": "#3B82F6", "width": 2},
            connectgaps=True,
        ))
    if eval_x:
        fig.add_trace(go.Scatter(
            x=eval_x,
            y=eval_y,
            mode="lines+markers",
            name="Eval Loss",
            line={"color": "#EF4444", "width": 2},
            marker={"size": 8},
            connectgaps=True,
        ))

    fig.update_layout(
        title="Training vs Validation Loss",
        xaxis_title="Steps",
        yaxis_title="Loss",
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        height=350,
    )
    st.plotly_chart(fig, width="stretch")


@st.cache_data(ttl=3600, show_spinner=False)
def search_huggingface_models(query: str) -> list[str]:
    if len(query) < 3:
        return []
    url = f"https://huggingface.co/api/models?search={query}&limit=10"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 trainer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            return [model["modelId"] for model in data]
    except Exception as e:  # noqa: BLE001
        st.warning(f"Hugging Face API Error: {e}")
        return []


def render_evaluation_curves(curves: dict[str, Any]) -> None:
    import plotly.graph_objects as go

    c1, c2 = st.columns(2)
    roc, pr = curves.get("roc", {}), curves.get("precision_recall", {})

    fpr, tpr = _downsample_xy(roc.get("fpr", []), roc.get("tpr", []))
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name="ROC", line={"color": "#10B981"}))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line={"dash": "dash", "color": "#6B7280"}))
    fig_roc.update_layout(title="ROC Curve", margin={"l": 0, "r": 0, "t": 30, "b": 0}, height=300)
    c1.plotly_chart(fig_roc, width="stretch")

    recall, precision = _downsample_xy(pr.get("recall", []), pr.get("precision", []))
    fig_pr = go.Figure()
    fig_pr.add_trace(go.Scatter(x=recall, y=precision, name="PR", line={"color": "#F59E0B"}))
    fig_pr.update_layout(title="PR Curve", margin={"l": 0, "r": 0, "t": 30, "b": 0}, height=300)
    c2.plotly_chart(fig_pr, width="stretch")


def create_streamlit_callback(progress_container: Any, log_container: Any) -> Any:
    """Lazily construct a Hugging Face TrainerCallback bound to Streamlit widgets."""
    from transformers import TrainerCallback

    class StreamlitTrainingCallback(TrainerCallback):
        """Stream training progress and logs to the UI."""

        def __init__(self, progress: Any, logs: Any) -> None:
            self.progress_container = progress
            self.log_container = logs
            self.log_history: list[str] = []

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if state.max_steps > 0:
                pct = min(state.global_step / state.max_steps, 1.0)
                self.progress_container.progress(pct, text=f"Training: step {state.global_step} of {state.max_steps}")

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if logs:
                clean_logs = {k: round(v, 4) if isinstance(v, float) else v for k, v in logs.items()}
                self.log_history.append(f"Step {state.global_step}: {clean_logs}")
                self.log_container.code("\n".join(self.log_history[-12:]), language="json")

    return StreamlitTrainingCallback(progress_container, log_container)