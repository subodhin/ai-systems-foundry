from contextlib import nullcontext

from components.embedding_lab import ui
from components.embedding_lab.embedding_service import EmbeddingServiceError


class FakeStreamlit:
    def __init__(self):
        self.session_state = {}
        self.buttons = {}

    def __getattr__(self, name):
        if name in ("header", "write", "subheader", "caption", "metric", "code",
                    "table", "markdown", "info", "error"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def text_area(self, label, key=None):
        return {"embedding_compare_a": "alpha", "embedding_compare_b": "beta"}.get(key, "")

    def button(self, label, **kwargs):
        return self.buttons.get(label, False)

    def checkbox(self, *args, **kwargs):
        return False

    def columns(self, count):
        return [self] * count

    def expander(self, *args, **kwargs):
        return nullcontext()


def test_comparison_state_survives_rerun_and_failed_attempt_clears_old_result(monkeypatch):
    fake_st = FakeStreamlit()

    class FakeService:
        should_fail = False

        def __init__(self):
            pass

        def embed_text(self, text):
            return [1.0], {"model": "fake", "dimensions": 1, "latency_seconds": 0.0}

        def embed_texts(self, texts):
            if self.should_fail:
                raise EmbeddingServiceError("offline")
            return [[1.0, 0.0], [0.0, 1.0]], {
                "model": "fake", "dimensions": 2, "latency_seconds": 0.0,
            }

    monkeypatch.setattr(ui, "st", fake_st)
    monkeypatch.setattr(ui, "OllamaEmbeddingService", FakeService)
    compare_label = "Generate embeddings and compare metrics"

    fake_st.buttons[compare_label] = True
    ui.render_embedding_lab()
    first_result = fake_st.session_state["embedding_similarity_result"]

    fake_st.buttons[compare_label] = False
    ui.render_embedding_lab()
    assert fake_st.session_state["embedding_similarity_result"] is first_result

    FakeService.should_fail = True
    fake_st.buttons[compare_label] = True
    ui.render_embedding_lab()
    assert "embedding_similarity_result" not in fake_st.session_state
