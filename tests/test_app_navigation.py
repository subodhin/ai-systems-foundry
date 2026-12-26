"""Streamlit route smoke tests that do not require live AI services."""

from streamlit.testing.v1 import AppTest

import components.vector_database_lab.ui as qdrant_ui


class EmptyFoundryStore:
    def health(self):
        return {"connected": True, "collections": 0}

    def collection_names(self):
        return []


def test_navigation_loads_chunking_and_qdrant_routes_without_live_services(monkeypatch):
    monkeypatch.setattr(qdrant_ui, "_store", lambda url: EmptyFoundryStore())
    app = AppTest.from_file("app.py").run()

    app.selectbox[0].select("Chunking").run()
    assert not app.exception
    assert "PDF Ingestion and Chunking Lab" in app.header[0].value

    app.selectbox[0].select("Vector Database").run()
    assert not app.exception
    assert "Qdrant Vector Database Lab" in app.header[0].value
    assert app.get("file_uploader")[0].label == "Upload an Employee Handbook PDF"
    assert any("Create a collection" in item.value for item in app.info)
