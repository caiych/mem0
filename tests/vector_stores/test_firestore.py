import builtins
import sys
from enum import Enum
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from pydantic import ValidationError

from mem0.configs.vector_stores.firestore import FirestoreConfig
from mem0.utils.factory import VectorStoreFactory
from mem0.vector_stores import firestore as firestore_module
from mem0.vector_stores.configs import VectorStoreConfig
from mem0.vector_stores.firestore import Firestore, OutputData


class FakeVector:
    def __init__(self, value):
        self._value = list(value)

    def to_map_value(self):
        return self._value

    def __eq__(self, other):
        return isinstance(other, FakeVector) and self._value == other._value

    def __repr__(self):
        return f"FakeVector({self._value!r})"


class FakeDistanceMeasure(Enum):
    EUCLIDEAN = 1
    COSINE = 2
    DOT_PRODUCT = 3


class FakeFieldFilter:
    def __init__(self, field_path, op_string, value=None):
        self.field_path = field_path
        self.op_string = op_string
        self.value = value

    def __eq__(self, other):
        return (
            isinstance(other, FakeFieldFilter)
            and self.field_path == other.field_path
            and self.op_string == other.op_string
            and self.value == other.value
        )

    def __repr__(self):
        return f"FakeFieldFilter({self.field_path!r}, {self.op_string!r}, {self.value!r})"


class FakeAnd:
    def __init__(self, filters):
        self.filters = list(filters)

    def __eq__(self, other):
        return isinstance(other, FakeAnd) and self.filters == other.filters


class FakeOr:
    def __init__(self, filters):
        self.filters = list(filters)

    def __eq__(self, other):
        return isinstance(other, FakeOr) and self.filters == other.filters


class FailedPrecondition(Exception):
    """Simulated google.api_core.exceptions.FailedPrecondition."""


class NotFound(Exception):
    """Simulated google.api_core.exceptions.NotFound."""


def _make_doc_snapshot(doc_id: str, data: dict, exists: bool = True):
    doc = MagicMock()
    doc.id = doc_id
    doc.exists = exists
    doc.to_dict.return_value = data
    doc.reference = MagicMock(name=f"doc_ref_{doc_id}")
    return doc


@pytest.fixture
def mock_firestore_sdk(monkeypatch):
    """Patch firestore module dependencies so tests run 100% offline without google-cloud-firestore."""
    fake_gcp_exceptions = SimpleNamespace(
        FailedPrecondition=FailedPrecondition,
        NotFound=NotFound,
    )
    fake_firestore_mod = MagicMock(name="google.cloud.firestore")

    monkeypatch.setattr(firestore_module, "firestore", fake_firestore_mod)
    monkeypatch.setattr(firestore_module, "Vector", FakeVector)
    monkeypatch.setattr(firestore_module, "DistanceMeasure", FakeDistanceMeasure)
    monkeypatch.setattr(firestore_module, "FieldFilter", FakeFieldFilter)
    monkeypatch.setattr(firestore_module, "And", FakeAnd)
    monkeypatch.setattr(firestore_module, "Or", FakeOr)
    monkeypatch.setattr(firestore_module, "gcp_exceptions", fake_gcp_exceptions)

    return fake_firestore_mod


@pytest.fixture
def firestore_store(mock_firestore_sdk):
    """Create a Firestore vector store backed by a mocked Firestore client."""
    mock_client = MagicMock(name="FirestoreClient")
    mock_client.project = "test-gcp-project"
    mock_collection = MagicMock(name="CollectionReference")
    mock_client.collection.return_value = mock_collection

    # Allow chaining query.where(...) and query.limit(...) back to a query mock
    mock_collection.where.return_value = mock_collection
    mock_collection.limit.return_value = mock_collection

    store = Firestore(
        collection_name="test_memories",
        project_id="test-gcp-project",
        database="(default)",
        client=mock_client,
        embedding_model_dims=4,
        vector_field="embedding",
        distance_measure="COSINE",
    )
    return store, mock_client, mock_collection


# ---------------------------------------------------------------------------
# Config & Validation Tests
# ---------------------------------------------------------------------------


class TestFirestoreConfig:
    def test_defaults(self):
        cfg = FirestoreConfig()
        assert cfg.collection_name == "mem0"
        assert cfg.project_id is None
        assert cfg.database == "(default)"
        assert cfg.credentials_path is None
        assert cfg.client is None
        assert cfg.embedding_model_dims == 1536
        assert cfg.vector_field == "embedding"
        assert cfg.distance_measure == "COSINE"
        assert cfg.distance_threshold is None

    def test_custom_fields(self):
        mock_client = MagicMock()
        cfg = FirestoreConfig(
            collection_name="custom_col",
            project_id="my-project",
            database="my-db",
            credentials_path="/path/to/sa.json",
            client=mock_client,
            embedding_model_dims=768,
            vector_field="vec",
            distance_measure="euclidean",
            distance_threshold=0.4,
        )
        assert cfg.collection_name == "custom_col"
        assert cfg.project_id == "my-project"
        assert cfg.database == "my-db"
        assert cfg.credentials_path == "/path/to/sa.json"
        assert cfg.client is mock_client
        assert cfg.embedding_model_dims == 768
        assert cfg.vector_field == "vec"
        assert cfg.distance_measure == "EUCLIDEAN"
        assert cfg.distance_threshold == 0.4

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("cosine", "COSINE"),
            ("COSINE", "COSINE"),
            ("Euclidean", "EUCLIDEAN"),
            (" dot_product ", "DOT_PRODUCT"),
        ],
    )
    def test_distance_measure_case_insensitive(self, raw, expected):
        cfg = FirestoreConfig(distance_measure=raw)
        assert cfg.distance_measure == expected

    def test_invalid_distance_measure(self):
        with pytest.raises(ValidationError, match="Unsupported distance_measure"):
            FirestoreConfig(distance_measure="MANHATTAN")

    @pytest.mark.parametrize("dims", [1, 768, 1536, 2048])
    def test_valid_embedding_model_dims_boundaries(self, dims):
        cfg = FirestoreConfig(embedding_model_dims=dims)
        assert cfg.embedding_model_dims == dims

    @pytest.mark.parametrize("dims", [2049, 3072, 4096])
    def test_embedding_model_dims_exceeds_2048(self, dims):
        with pytest.raises(ValidationError, match="2048"):
            FirestoreConfig(embedding_model_dims=dims)

    @pytest.mark.parametrize("dims", [0, -1, -1536])
    def test_embedding_model_dims_non_positive(self, dims):
        with pytest.raises(ValidationError, match="between 1 and 2048"):
            FirestoreConfig(embedding_model_dims=dims)

    def test_extra_fields_forbidden(self):
        with pytest.raises(ValidationError, match="Extra fields not allowed"):
            FirestoreConfig(unknown_param="value")

    @pytest.mark.parametrize("field_name", ["collection_name", "database", "vector_field"])
    def test_empty_string_fields_rejected(self, field_name):
        with pytest.raises(ValidationError, match="non-empty string"):
            FirestoreConfig(**{field_name: "   "})


# ---------------------------------------------------------------------------
# Registration, Factory & Initialization Tests
# ---------------------------------------------------------------------------


class TestFactoryAndInit:
    def test_vector_store_config_registers_firestore(self):
        vs_config = VectorStoreConfig(
            provider="firestore",
            config={"collection_name": "memories", "project_id": "proj-1", "embedding_model_dims": 768},
        )
        assert isinstance(vs_config.config, FirestoreConfig)
        assert vs_config.config.collection_name == "memories"
        assert vs_config.config.project_id == "proj-1"
        assert vs_config.config.embedding_model_dims == 768

    def test_vector_store_config_defaults(self):
        vs_config = VectorStoreConfig(provider="firestore")
        assert isinstance(vs_config.config, FirestoreConfig)
        assert vs_config.config.collection_name == "mem0"

    def test_factory_create_with_config_object(self, mock_firestore_sdk):
        mock_client = Mock()
        vs_config = VectorStoreConfig(
            provider="firestore",
            config={"collection_name": "factory_col", "client": mock_client, "embedding_model_dims": 256},
        )
        store = VectorStoreFactory.create("firestore", vs_config.config)
        assert isinstance(store, Firestore)
        assert store.collection_name == "factory_col"
        assert store.embedding_model_dims == 256
        assert store.client is mock_client

    def test_factory_create_with_dict(self, mock_firestore_sdk):
        mock_client = MagicMock()
        store = VectorStoreFactory.create(
            "firestore",
            {"collection_name": "dict_col", "client": mock_client, "distance_measure": "dot_product"},
        )
        assert isinstance(store, Firestore)
        assert store.distance_measure == "DOT_PRODUCT"
        assert store._distance_measure_enum == FakeDistanceMeasure.DOT_PRODUCT

    def test_init_with_adc_client(self, mock_firestore_sdk):
        store = Firestore(collection_name="mem0", project_id="my-proj", database="custom-db")
        mock_firestore_sdk.Client.assert_called_once_with(database="custom-db", project="my-proj")
        assert store.client is mock_firestore_sdk.Client.return_value

    def test_init_with_adc_no_project_id(self, mock_firestore_sdk):
        Firestore(collection_name="mem0")
        mock_firestore_sdk.Client.assert_called_once_with(database="(default)")

    def test_init_with_credentials_path(self, mock_firestore_sdk):
        store = Firestore(
            collection_name="mem0",
            project_id="sa-proj",
            database="sa-db",
            credentials_path="/tmp/fake-sa.json",
        )
        mock_firestore_sdk.Client.from_service_account_json.assert_called_once_with(
            "/tmp/fake-sa.json",
            database="sa-db",
            project="sa-proj",
        )
        assert store.client is mock_firestore_sdk.Client.from_service_account_json.return_value

    def test_missing_dependency_raises_clear_import_error(self, monkeypatch):
        monkeypatch.setattr(firestore_module, "firestore", None)
        monkeypatch.setattr(firestore_module, "Vector", None)
        monkeypatch.setattr(firestore_module, "DistanceMeasure", None)
        monkeypatch.setattr(firestore_module, "FieldFilter", None)
        monkeypatch.setattr(firestore_module, "And", None)
        monkeypatch.setattr(firestore_module, "Or", None)
        monkeypatch.setattr(firestore_module, "gcp_exceptions", None)

        real_import = builtins.__import__

        def blocking_import(name, *args, **kwargs):
            if name == "google" or name.startswith("google."):
                raise ImportError("No module named 'google.cloud.firestore'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocking_import)
        for mod_name in list(sys.modules):
            if mod_name == "google" or mod_name.startswith("google."):
                monkeypatch.delitem(sys.modules, mod_name, raising=False)

        with pytest.raises(ImportError, match="pip install google-cloud-firestore"):
            Firestore(collection_name="mem0")


# ---------------------------------------------------------------------------
# create_col Tests
# ---------------------------------------------------------------------------


class TestCreateCol:
    def test_create_col_updates_active_collection_and_settings(self, firestore_store):
        store, mock_client, _ = firestore_store
        new_col_ref = MagicMock(name="NewCollectionRef")
        mock_client.collection.return_value = new_col_ref

        store.create_col("new_col", vector_size=768, distance="euclidean")

        assert store.collection_name == "new_col"
        assert store.embedding_model_dims == 768
        assert store.distance_measure == "EUCLIDEAN"
        assert store._distance_measure_enum == FakeDistanceMeasure.EUCLIDEAN
        assert store.collection is new_col_ref
        mock_client.collection.assert_called_with("new_col")

    def test_create_col_accepts_distance_enum(self, firestore_store):
        store, _, _ = firestore_store
        store.create_col(distance=FakeDistanceMeasure.DOT_PRODUCT)
        assert store.distance_measure == "DOT_PRODUCT"
        assert store._distance_measure_enum == FakeDistanceMeasure.DOT_PRODUCT

    def test_create_col_rejects_dims_over_2048(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="2048"):
            store.create_col("col", vector_size=2049, distance="COSINE")

    def test_create_col_rejects_non_positive_dims(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="between 1 and 2048"):
            store.create_col("col", vector_size=0, distance="COSINE")

    def test_create_col_rejects_invalid_distance(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="Unsupported distance_measure"):
            store.create_col("col", vector_size=128, distance="INVALID")


# ---------------------------------------------------------------------------
# insert Tests
# ---------------------------------------------------------------------------


class TestInsert:
    def test_insert_single_vector(self, firestore_store):
        store, mock_client, mock_collection = firestore_store
        mock_batch = MagicMock()
        mock_client.batch.return_value = mock_batch
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref

        store.insert(
            vectors=[[0.1, 0.2, 0.3, 0.4]],
            payloads=[{"user_id": "alice", "data": "likes coffee"}],
            ids=["doc-1"],
        )

        mock_collection.document.assert_called_once_with("doc-1")
        mock_batch.set.assert_called_once_with(
            mock_doc_ref,
            {
                "embedding": FakeVector([0.1, 0.2, 0.3, 0.4]),
                "payload": {"user_id": "alice", "data": "likes coffee"},
            },
        )
        mock_batch.commit.assert_called_once()

    def test_insert_multiple_vectors_auto_ids_and_default_payloads(self, firestore_store):
        store, mock_client, mock_collection = firestore_store
        mock_batch = MagicMock()
        mock_client.batch.return_value = mock_batch

        store.insert(vectors=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

        assert mock_collection.document.call_count == 2
        doc_ids = [call.args[0] for call in mock_collection.document.call_args_list]
        assert len(set(doc_ids)) == 2
        assert all(isinstance(d, str) and len(d) > 0 for d in doc_ids)
        assert mock_batch.set.call_count == 2
        for call in mock_batch.set.call_args_list:
            assert call.args[1]["payload"] == {}
        mock_batch.commit.assert_called_once()

    def test_insert_batch_chunking_over_500(self, firestore_store):
        store, mock_client, _ = firestore_store
        batches = []

        def make_batch():
            b = MagicMock()
            batches.append(b)
            return b

        mock_client.batch.side_effect = make_batch

        count = 1120
        vectors = [[0.1, 0.2, 0.3, 0.4]] * count
        ids = [f"id-{i}" for i in range(count)]
        payloads = [{"idx": i} for i in range(count)]

        store.insert(vectors=vectors, payloads=payloads, ids=ids)

        assert len(batches) == 3
        assert batches[0].set.call_count == 500
        assert batches[1].set.call_count == 500
        assert batches[2].set.call_count == 120
        for b in batches:
            b.commit.assert_called_once()

    def test_insert_empty_is_noop(self, firestore_store):
        store, mock_client, _ = firestore_store
        store.insert(vectors=[])
        mock_client.batch.assert_not_called()

    def test_insert_rejects_vector_exceeding_2048_dims(self, firestore_store):
        store, mock_client, _ = firestore_store
        with pytest.raises(ValueError, match="2048"):
            store.insert(vectors=[[0.1] * 2049], ids=["bad"])
        mock_client.batch.assert_not_called()

    def test_insert_rejects_dimension_mismatch_no_partial_write(self, firestore_store):
        store, mock_client, _ = firestore_store
        with pytest.raises(ValueError, match="does not match configured embedding_model_dims=4"):
            store.insert(
                vectors=[[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3]],
                ids=["ok", "bad"],
            )
        mock_client.batch.assert_not_called()

    def test_insert_rejects_mismatched_lengths(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="Payload count"):
            store.insert(vectors=[[0.1, 0.2, 0.3, 0.4]], payloads=[{}, {}])
        with pytest.raises(ValueError, match="ID count"):
            store.insert(vectors=[[0.1, 0.2, 0.3, 0.4]], ids=["a", "b"])


# ---------------------------------------------------------------------------
# search Tests
# ---------------------------------------------------------------------------


class TestSearch:
    def test_search_cosine_distance_to_score(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vector_query = MagicMock()
        mock_collection.find_nearest.return_value = mock_vector_query
        mock_vector_query.get.return_value = [
            _make_doc_snapshot("id1", {"payload": {"data": "close"}, "_mem0_vector_distance": 0.05}),
            _make_doc_snapshot("id2", {"payload": {"data": "mid"}, "_mem0_vector_distance": 0.4}),
            _make_doc_snapshot("id3", {"payload": {"data": "opposite"}, "_mem0_vector_distance": 1.6}),
        ]

        results = store.search(query="hello", vectors=[0.1, 0.2, 0.3, 0.4], top_k=3)

        mock_collection.find_nearest.assert_called_once_with(
            vector_field="embedding",
            query_vector=FakeVector([0.1, 0.2, 0.3, 0.4]),
            distance_measure=FakeDistanceMeasure.COSINE,
            limit=3,
            distance_result_field="_mem0_vector_distance",
        )
        assert len(results) == 3
        assert isinstance(results[0], OutputData)
        assert results[0].id == "id1"
        assert results[0].score == pytest.approx(0.95)
        assert results[0].payload == {"data": "close"}
        assert results[1].id == "id2"
        assert results[1].score == pytest.approx(0.60)
        assert results[1].payload == {"data": "mid"}
        assert results[2].id == "id3"
        assert results[2].score == pytest.approx(0.0)
        assert results[2].payload == {"data": "opposite"}
        assert results[0].score > results[1].score > results[2].score

    def test_search_euclidean_distance_to_score(self, mock_firestore_sdk):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.collection.return_value = mock_collection

        store = Firestore(
            collection_name="euc_col",
            client=mock_client,
            embedding_model_dims=3,
            distance_measure="EUCLIDEAN",
        )
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = [
            _make_doc_snapshot("a", {"payload": {"k": 1}, "_mem0_vector_distance": 0.0}),
            _make_doc_snapshot("b", {"payload": {"k": 2}, "_mem0_vector_distance": 1.0}),
            _make_doc_snapshot("c", {"payload": {"k": 3}, "_mem0_vector_distance": 3.0}),
        ]

        results = store.search(query="q", vectors=[1.0, 0.0, 0.0], top_k=3)

        assert mock_collection.find_nearest.call_args.kwargs["distance_measure"] == FakeDistanceMeasure.EUCLIDEAN
        assert results[0].score == pytest.approx(1.0)
        assert results[1].score == pytest.approx(0.5)
        assert results[2].score == pytest.approx(0.25)

    def test_search_dot_product_score(self, mock_firestore_sdk):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_client.collection.return_value = mock_collection

        store = Firestore(
            collection_name="dot_col",
            client=mock_client,
            embedding_model_dims=3,
            distance_measure="DOT_PRODUCT",
            distance_threshold=0.5,
        )
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = [
            _make_doc_snapshot("a", {"payload": {"k": 1}, "_mem0_vector_distance": 0.92}),
            _make_doc_snapshot("b", {"payload": {"k": 2}, "_mem0_vector_distance": 0.61}),
        ]

        results = store.search(query="q", vectors=[1.0, 0.0, 0.0], top_k=2)

        assert mock_collection.find_nearest.call_args.kwargs["distance_measure"] == FakeDistanceMeasure.DOT_PRODUCT
        assert mock_collection.find_nearest.call_args.kwargs["distance_threshold"] == 0.5
        assert results[0].score == pytest.approx(0.92)
        assert results[1].score == pytest.approx(0.61)

    def test_search_with_single_and_multi_filters(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = []

        store.search(
            query="q",
            vectors=[0.1, 0.2, 0.3, 0.4],
            top_k=5,
            filters={"user_id": "alice", "agent_id": "bot1"},
        )

        applied = [call.kwargs["filter"] for call in mock_collection.where.call_args_list]
        assert applied == [
            FakeFieldFilter("payload.user_id", "==", "alice"),
            FakeFieldFilter("payload.agent_id", "==", "bot1"),
        ]

    def test_search_with_operator_and_list_filters(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = []

        store.search(
            query="q",
            vectors=[0.1, 0.2, 0.3, 0.4],
            top_k=5,
            filters={
                "user_id": ["alice", "bob"],
                "priority": {"gte": 2, "lt": 10},
                "status": {"ne": "archived"},
                "category": {"nin": ["spam", "trash"]},
                "tag": {"eq": "work"},
                "any_field": "*",
            },
        )

        applied = [call.kwargs["filter"] for call in mock_collection.where.call_args_list]
        assert applied == [
            FakeFieldFilter("payload.user_id", "in", ["alice", "bob"]),
            FakeFieldFilter("payload.priority", ">=", 2),
            FakeFieldFilter("payload.priority", "<", 10),
            FakeFieldFilter("payload.status", "!=", "archived"),
            FakeFieldFilter("payload.category", "not-in", ["spam", "trash"]),
            FakeFieldFilter("payload.tag", "==", "work"),
        ]

    def test_search_with_logical_or_and_dedup(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = []

        store.search(
            query="q",
            vectors=[0.1, 0.2, 0.3, 0.4],
            top_k=5,
            filters={
                "user_id": "alice",
                "OR": [{"category": "work"}, {"priority": {"gt": 5}, "active": True}],
                "$or": [{"category": "work"}, {"priority": {"gt": 5}, "active": True}],
            },
        )

        applied = [call.kwargs["filter"] for call in mock_collection.where.call_args_list]
        assert applied == [
            FakeFieldFilter("payload.user_id", "==", "alice"),
            FakeOr(
                [
                    FakeFieldFilter("payload.category", "==", "work"),
                    FakeAnd(
                        [
                            FakeFieldFilter("payload.priority", ">", 5),
                            FakeFieldFilter("payload.active", "==", True),
                        ]
                    ),
                ]
            ),
        ]

    def test_search_rejects_unsupported_filter_operators(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="Unsupported Firestore filter operator"):
            store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], filters={"text": {"contains": "abc"}})
        with pytest.raises(ValueError, match="does not support logical 'NOT'"):
            store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], filters={"NOT": [{"user_id": "alice"}]})

    def test_search_top_k_limit_validation(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        mock_vq.get.return_value = []

        # Boundary: 1000 is allowed
        store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], top_k=1000)
        assert mock_collection.find_nearest.call_args.kwargs["limit"] == 1000

        with pytest.raises(ValueError, match="1000"):
            store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], top_k=1001)

        with pytest.raises(ValueError, match="between 1 and 1000"):
            store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], top_k=0)

    def test_search_rejects_invalid_query_vector(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="2048"):
            store.search(query="q", vectors=[0.1] * 2049)
        with pytest.raises(ValueError, match="does not match configured embedding_model_dims=4"):
            store.search(query="q", vectors=[0.1, 0.2])

    def test_search_missing_index_failed_precondition_unfiltered(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        original_err = FailedPrecondition("400 Missing vector index configuration")
        mock_vq.get.side_effect = original_err

        with pytest.raises(RuntimeError) as exc_info:
            store.search(query="q", vectors=[0.1, 0.2, 0.3, 0.4], top_k=5)

        assert exc_info.value.__cause__ is original_err
        msg = str(exc_info.value)
        assert "Missing vector index configuration" in msg
        assert "gcloud firestore indexes composite create" in msg
        assert "--collection-group='test_memories'" in msg
        assert "--database='(default)'" in msg
        assert "--project='test-gcp-project'" in msg
        assert "field-path=embedding" in msg
        assert '"dimension\\":\\"4\\"' in msg

    def test_search_missing_index_failed_precondition_with_filters(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_vq = MagicMock()
        mock_collection.find_nearest.return_value = mock_vq
        original_err = FailedPrecondition("400 The query requires a composite vector index")
        mock_vq.get.side_effect = original_err

        with pytest.raises(RuntimeError) as exc_info:
            store.search(
                query="q",
                vectors=[0.1, 0.2, 0.3, 0.4],
                top_k=5,
                filters={"user_id": "alice", "agent_id": "bot1"},
            )

        assert exc_info.value.__cause__ is original_err
        msg = str(exc_info.value)
        assert "gcloud firestore indexes composite create" in msg
        assert "--field-config=order=ASCENDING,field-path='payload.agent_id'" in msg
        assert "--field-config=order=ASCENDING,field-path='payload.user_id'" in msg
        assert "field-path=embedding" in msg


# ---------------------------------------------------------------------------
# get, update, delete Tests
# ---------------------------------------------------------------------------


class TestCrudOperations:
    def test_get_found(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref
        mock_doc_ref.get.return_value = _make_doc_snapshot(
            "vec-1",
            {"embedding": FakeVector([0.1, 0.2, 0.3, 0.4]), "payload": {"data": "hello", "user_id": "u1"}},
            exists=True,
        )

        result = store.get("vec-1")

        mock_collection.document.assert_called_once_with("vec-1")
        assert result == OutputData(id="vec-1", score=None, payload={"data": "hello", "user_id": "u1"})

    def test_get_not_found(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref
        mock_doc_ref.get.return_value = _make_doc_snapshot("missing", {}, exists=False)

        assert store.get("missing") is None

    def test_update_vector_only(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref

        updated = store.update("vec-1", vector=[0.5, 0.5, 0.5, 0.5])

        assert updated is True
        mock_collection.document.assert_called_once_with("vec-1")
        mock_doc_ref.update.assert_called_once_with({"embedding": FakeVector([0.5, 0.5, 0.5, 0.5])})

    def test_update_payload_only(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref

        updated = store.update("vec-1", payload={"data": "updated"})

        assert updated is True
        mock_doc_ref.update.assert_called_once_with({"payload": {"data": "updated"}})

    def test_update_vector_and_payload(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref

        updated = store.update("vec-1", vector=[1.0, 0.0, 0.0, 0.0], payload={"data": "both"})

        assert updated is True
        mock_doc_ref.update.assert_called_once_with(
            {
                "embedding": FakeVector([1.0, 0.0, 0.0, 0.0]),
                "payload": {"data": "both"},
            }
        )

    def test_update_noop_when_nothing_provided(self, firestore_store):
        store, _, mock_collection = firestore_store
        assert store.update("vec-1") is None
        mock_collection.document.assert_not_called()

    def test_update_missing_document_returns_false(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref
        mock_doc_ref.update.side_effect = NotFound("No document to update")

        assert store.update("missing-id", payload={"data": "x"}) is False

    def test_update_invalid_vector_dims_raises(self, firestore_store):
        store, _, mock_collection = firestore_store
        with pytest.raises(ValueError, match="does not match configured embedding_model_dims=4"):
            store.update("vec-1", vector=[0.1, 0.2])
        mock_collection.document.assert_not_called()

    def test_delete(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_doc_ref = MagicMock()
        mock_collection.document.return_value = mock_doc_ref

        store.delete("vec-1")

        mock_collection.document.assert_called_once_with("vec-1")
        mock_doc_ref.delete.assert_called_once_with()


# ---------------------------------------------------------------------------
# list, list_cols, delete_col, col_info, reset Tests
# ---------------------------------------------------------------------------


class TestCollectionOperations:
    def test_list_without_filters(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_collection.stream.return_value = [
            _make_doc_snapshot("id1", {"payload": {"data": "one"}}),
            _make_doc_snapshot("id2", {"payload": {"data": "two"}}),
        ]

        result = store.list()

        mock_collection.limit.assert_called_once_with(100)
        assert isinstance(result, list) and len(result) == 1
        assert result[0] == [
            OutputData(id="id1", score=None, payload={"data": "one"}),
            OutputData(id="id2", score=None, payload={"data": "two"}),
        ]

    def test_list_with_filters_and_top_k(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_collection.stream.return_value = [
            _make_doc_snapshot("id1", {"payload": {"user_id": "alice", "data": "one"}}),
        ]

        result = store.list(filters={"user_id": "alice"}, top_k=10)

        mock_collection.where.assert_called_once_with(filter=FakeFieldFilter("payload.user_id", "==", "alice"))
        mock_collection.limit.assert_called_once_with(10)
        assert result == [[OutputData(id="id1", score=None, payload={"user_id": "alice", "data": "one"})]]

    def test_list_with_top_k_none_omits_limit(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_collection.stream.return_value = []

        result = store.list(top_k=None)

        mock_collection.limit.assert_not_called()
        assert result == [[]]

    def test_list_rejects_non_positive_top_k(self, firestore_store):
        store, _, _ = firestore_store
        with pytest.raises(ValueError, match="positive integer"):
            store.list(top_k=0)

    def test_list_cols(self, firestore_store):
        store, mock_client, _ = firestore_store
        mock_client.collections.return_value = [
            SimpleNamespace(id="mem0"),
            SimpleNamespace(id="test_memories"),
        ]

        assert store.list_cols() == ["mem0", "test_memories"]

    def test_delete_col_multi_batch(self, firestore_store):
        store, mock_client, mock_collection = firestore_store
        batch1_docs = [_make_doc_snapshot(f"a-{i}", {}) for i in range(500)]
        batch2_docs = [_make_doc_snapshot(f"b-{i}", {}) for i in range(500)]
        batch3_docs = [_make_doc_snapshot(f"c-{i}", {}) for i in range(120)]
        mock_collection.stream.side_effect = [batch1_docs, batch2_docs, batch3_docs]

        batches = []

        def make_batch():
            b = MagicMock()
            batches.append(b)
            return b

        mock_client.batch.side_effect = make_batch

        store.delete_col()

        assert len(batches) == 3
        assert batches[0].delete.call_count == 500
        assert batches[1].delete.call_count == 500
        assert batches[2].delete.call_count == 120
        for b in batches:
            b.commit.assert_called_once()

    def test_delete_col_empty_collection(self, firestore_store):
        store, mock_client, mock_collection = firestore_store
        mock_collection.stream.return_value = []

        store.delete_col()

        mock_client.batch.assert_not_called()

    def test_col_info_uses_count_aggregation(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_count_query = MagicMock()
        mock_collection.count.return_value = mock_count_query
        mock_count_query.get.return_value = [[SimpleNamespace(alias="field_1", value=42)]]

        info = store.col_info()

        assert info == {
            "name": "test_memories",
            "database": "(default)",
            "project_id": "test-gcp-project",
            "vector_field": "embedding",
            "embedding_model_dims": 4,
            "distance_measure": "COSINE",
            "document_count": 42,
        }

    def test_col_info_falls_back_to_stream_on_count_error(self, firestore_store):
        store, _, mock_collection = firestore_store
        mock_collection.count.side_effect = RuntimeError("aggregation unsupported")
        mock_collection.stream.return_value = [
            _make_doc_snapshot("1", {}),
            _make_doc_snapshot("2", {}),
            _make_doc_snapshot("3", {}),
        ]

        info = store.col_info()

        assert info["document_count"] == 3

    def test_reset_deletes_and_reconfigures(self, firestore_store):
        store, mock_client, mock_collection = firestore_store
        mock_collection.stream.return_value = [_make_doc_snapshot("1", {})]
        mock_batch = MagicMock()
        mock_client.batch.return_value = mock_batch

        store.reset()

        mock_batch.delete.assert_called_once()
        mock_batch.commit.assert_called_once()
        assert store.collection_name == "test_memories"
        assert store.embedding_model_dims == 4
        assert store.distance_measure == "COSINE"
