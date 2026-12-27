import logging
import uuid
from typing import Any, Dict, List, Optional, Sequence, Union

from pydantic import BaseModel

from mem0.configs.vector_stores.firestore import (
    MAX_FIRESTORE_VECTOR_DIMS,
    VALID_DISTANCE_MEASURES,
    FirestoreConfig,
)
from mem0.vector_stores.base import VectorStoreBase

try:
    from google.api_core import exceptions as gcp_exceptions
    from google.cloud import firestore
    from google.cloud.firestore_v1.base_query import And, FieldFilter, Or
    from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
    from google.cloud.firestore_v1.vector import Vector
except ImportError:
    firestore = None
    Vector = None
    DistanceMeasure = None
    FieldFilter = None
    And = None
    Or = None
    gcp_exceptions = None

logger = logging.getLogger(__name__)

_INSTALL_ERROR_MESSAGE = (
    "The 'google-cloud-firestore' library is required to use the Firestore vector store. "
    "Please install it using 'pip install google-cloud-firestore'."
)


class OutputData(BaseModel):
    id: Optional[str]
    score: Optional[float]
    payload: Optional[Dict[str, Any]]


def _ensure_firestore_imported(require_client_module: bool = True) -> None:
    """Lazily import google-cloud-firestore dependencies or raise a clear ImportError."""
    global firestore, Vector, DistanceMeasure, FieldFilter, And, Or, gcp_exceptions

    missing_core = any(dep is None for dep in (Vector, DistanceMeasure, FieldFilter))
    missing_client = require_client_module and firestore is None

    if not missing_core and not missing_client:
        return

    try:
        from google.api_core import exceptions as _gcp_exceptions
        from google.cloud import firestore as _firestore
        from google.cloud.firestore_v1.base_query import (
            And as _And,
            FieldFilter as _FieldFilter,
            Or as _Or,
        )
        from google.cloud.firestore_v1.base_vector_query import (
            DistanceMeasure as _DistanceMeasure,
        )
        from google.cloud.firestore_v1.vector import Vector as _Vector
    except ImportError as exc:
        raise ImportError(_INSTALL_ERROR_MESSAGE) from exc

    if firestore is None:
        firestore = _firestore
    if Vector is None:
        Vector = _Vector
    if DistanceMeasure is None:
        DistanceMeasure = _DistanceMeasure
    if FieldFilter is None:
        FieldFilter = _FieldFilter
    if And is None:
        And = _And
    if Or is None:
        Or = _Or
    if gcp_exceptions is None:
        gcp_exceptions = _gcp_exceptions


def _is_failed_precondition(exc: Exception) -> bool:
    """Return True if exc is a Firestore FailedPrecondition error."""
    if gcp_exceptions is not None and isinstance(exc, gcp_exceptions.FailedPrecondition):
        return True
    return type(exc).__name__ == "FailedPrecondition"


def _is_not_found(exc: Exception) -> bool:
    """Return True if exc is a Firestore NotFound error."""
    if gcp_exceptions is not None and isinstance(exc, gcp_exceptions.NotFound):
        return True
    return type(exc).__name__ == "NotFound"


class Firestore(VectorStoreBase):
    """Google Cloud Firestore native vector store backend using find_nearest()."""

    MAX_VECTOR_DIMS = MAX_FIRESTORE_VECTOR_DIMS
    MAX_BATCH_SIZE = 500
    MAX_SEARCH_LIMIT = 1000
    DISTANCE_RESULT_FIELD = "_mem0_vector_distance"

    _OPERATOR_MAP: Dict[str, str] = {
        "eq": "==",
        "ne": "!=",
        "gt": ">",
        "gte": ">=",
        "lt": "<",
        "lte": "<=",
        "in": "in",
        "nin": "not-in",
    }

    def __init__(
        self,
        collection_name: str = "mem0",
        project_id: Optional[str] = None,
        database: str = "(default)",
        credentials_path: Optional[str] = None,
        client: Optional[Any] = None,
        embedding_model_dims: int = 1536,
        vector_field: str = "embedding",
        distance_measure: str = "COSINE",
        distance_threshold: Optional[float] = None,
    ):
        """Initialize the Google Cloud Firestore vector store.

        Args:
            collection_name: Name of the Firestore collection. Defaults to "mem0".
            project_id: Google Cloud project ID. Defaults to None (uses ADC / service account project).
            database: Firestore database ID. Defaults to "(default)".
            credentials_path: Optional path to a GCP service account JSON file.
            client: Optional pre-initialized ``google.cloud.firestore.Client`` instance.
            embedding_model_dims: Dimensions of the embedding vectors (1..2048). Defaults to 1536.
            vector_field: Document field name storing the Firestore Vector. Defaults to "embedding".
            distance_measure: Distance measure ("COSINE", "EUCLIDEAN", or "DOT_PRODUCT"). Defaults to "COSINE".
            distance_threshold: Optional distance threshold passed to ``find_nearest()``.
        """
        config = FirestoreConfig(
            collection_name=collection_name,
            project_id=project_id,
            database=database,
            credentials_path=credentials_path,
            client=client,
            embedding_model_dims=embedding_model_dims,
            vector_field=vector_field,
            distance_measure=distance_measure,
            distance_threshold=distance_threshold,
        )

        _ensure_firestore_imported(require_client_module=config.client is None)

        self.collection_name = config.collection_name
        self.project_id = config.project_id
        self.database = config.database
        self.credentials_path = config.credentials_path
        self.embedding_model_dims = config.embedding_model_dims
        self.vector_field = config.vector_field
        self.distance_measure = config.distance_measure
        self.distance_threshold = config.distance_threshold
        self._distance_measure_enum = self._resolve_distance_measure(self.distance_measure)

        if config.client is not None:
            self.client = config.client
        elif config.credentials_path:
            client_kwargs: Dict[str, Any] = {"database": self.database}
            if self.project_id:
                client_kwargs["project"] = self.project_id
            self.client = firestore.Client.from_service_account_json(
                config.credentials_path,
                **client_kwargs,
            )
        else:
            client_kwargs = {"database": self.database}
            if self.project_id:
                client_kwargs["project"] = self.project_id
            self.client = firestore.Client(**client_kwargs)

        self.collection = self.client.collection(self.collection_name)

    @staticmethod
    def _resolve_distance_measure(distance: Union[str, Any]) -> Any:
        """Resolve a distance measure string or DistanceMeasure enum to a DistanceMeasure enum."""
        if DistanceMeasure is not None and isinstance(distance, DistanceMeasure):
            return distance
        if not isinstance(distance, str):
            raise ValueError(
                f"Unsupported distance_measure '{distance}'. Must be one of: {', '.join(VALID_DISTANCE_MEASURES)}."
            )
        normalized = distance.strip().upper()
        if normalized not in VALID_DISTANCE_MEASURES:
            raise ValueError(
                f"Unsupported distance_measure '{distance}'. Must be one of: {', '.join(VALID_DISTANCE_MEASURES)}."
            )
        return getattr(DistanceMeasure, normalized)

    def _validate_vector(self, vector: Sequence[float]) -> List[float]:
        """Validate a vector's dimensions and convert its elements to floats."""
        if isinstance(vector, (str, bytes)) or not hasattr(vector, "__len__"):
            raise ValueError("Vector must be a non-empty sequence of numbers.")
        dims = len(vector)
        if dims == 0:
            raise ValueError("Vector cannot be empty.")
        if dims > self.MAX_VECTOR_DIMS:
            raise ValueError(
                f"Vector dimension {dims} exceeds Google Cloud Firestore's maximum limit of "
                f"{self.MAX_VECTOR_DIMS} dimensions."
            )
        if self.embedding_model_dims is not None and dims != self.embedding_model_dims:
            raise ValueError(
                f"Vector dimension {dims} does not match configured embedding_model_dims={self.embedding_model_dims}."
            )
        return [float(x) for x in vector]

    def _distance_to_score(self, raw_distance: Optional[float]) -> Optional[float]:
        """Convert Firestore vector distance to Mem0 similarity score (higher = better)."""
        if raw_distance is None:
            return None
        distance = float(raw_distance)
        if self.distance_measure == "COSINE":
            return max(0.0, min(1.0, 1.0 - distance))
        if self.distance_measure == "EUCLIDEAN":
            return 1.0 / (1.0 + max(0.0, distance))
        if self.distance_measure == "DOT_PRODUCT":
            # Firestore DOT_PRODUCT increases with similarity (already higher = better).
            return distance
        raise ValueError(f"Unsupported distance measure: {self.distance_measure}")

    def _build_field_filters(self, key: str, value: Any) -> List[Any]:
        """Convert a single field filter specification into Firestore FieldFilter objects."""
        field_path = f"payload.{key}"

        if not isinstance(value, dict):
            if value == "*":
                return []
            if isinstance(value, (list, tuple)):
                if not value:
                    raise ValueError(f"Filter list for field '{key}' must not be empty.")
                return [FieldFilter(field_path, "in", list(value))]
            return [FieldFilter(field_path, "==", value)]

        if not value:
            raise ValueError(f"Operator filter for field '{key}' must not be empty.")

        filters: List[Any] = []
        for op, operand in value.items():
            firestore_op = self._OPERATOR_MAP.get(op)
            if firestore_op is None:
                raise ValueError(
                    f"Unsupported Firestore filter operator '{op}' for field '{key}'. "
                    f"Supported operators: {', '.join(sorted(self._OPERATOR_MAP))}."
                )
            if op in ("in", "nin"):
                if not isinstance(operand, (list, tuple)) or not operand:
                    raise ValueError(f"Firestore filter operator '{op}' for field '{key}' requires a non-empty list.")
                operand = list(operand)
            filters.append(FieldFilter(field_path, firestore_op, operand))
        return filters

    def _build_filter_nodes(self, filters: Dict[str, Any]) -> List[Any]:
        """Recursively translate Mem0 filter dicts into Firestore filter objects."""
        if not filters:
            return []

        key_map = {"$and": "AND", "$or": "OR", "$not": "NOT"}
        normalized: Dict[str, Any] = {}
        for key, value in filters.items():
            norm_key = key_map.get(key, key)
            if norm_key not in normalized:
                normalized[norm_key] = value

        nodes: List[Any] = []
        for key, value in normalized.items():
            if key == "AND":
                if not isinstance(value, list):
                    raise ValueError(f"AND filter value must be a list of filter dicts, got {type(value).__name__}.")
                for sub in value:
                    if not isinstance(sub, dict):
                        raise ValueError("AND filter items must be dictionaries.")
                    nodes.extend(self._build_filter_nodes(sub))
            elif key == "OR":
                if not isinstance(value, list) or not value:
                    raise ValueError("OR filter value must be a non-empty list of filter dicts.")
                if Or is None:
                    raise ImportError(_INSTALL_ERROR_MESSAGE)
                or_branches: List[Any] = []
                for sub in value:
                    if not isinstance(sub, dict):
                        raise ValueError("OR filter items must be dictionaries.")
                    sub_nodes = self._build_filter_nodes(sub)
                    if len(sub_nodes) == 1:
                        or_branches.append(sub_nodes[0])
                    elif len(sub_nodes) > 1:
                        if And is None:
                            raise ImportError(_INSTALL_ERROR_MESSAGE)
                        or_branches.append(And(filters=sub_nodes))
                if len(or_branches) == 1:
                    nodes.append(or_branches[0])
                elif len(or_branches) > 1:
                    nodes.append(Or(filters=or_branches))
            elif key == "NOT":
                raise ValueError(
                    "Firestore does not support logical 'NOT' composite filters; "
                    "use 'ne' or 'nin' operators on individual fields instead."
                )
            elif key.startswith("$"):
                raise ValueError(f"Unsupported Firestore logical filter operator: '{key}'.")
            else:
                nodes.extend(self._build_field_filters(key, value))

        return nodes

    def _apply_filters(self, base_query: Any, filters: Optional[Dict[str, Any]]) -> Any:
        """Apply Mem0 metadata filters to a Firestore CollectionReference or Query."""
        if not filters:
            return base_query
        filter_nodes = self._build_filter_nodes(filters)
        query = base_query
        for node in filter_nodes:
            query = query.where(filter=node)
        return query

    @classmethod
    def _extract_filter_keys(cls, filters: Optional[Dict[str, Any]]) -> List[str]:
        """Extract unique metadata field names from a Mem0 filter dict for index guidance."""
        if not filters:
            return []
        keys: List[str] = []
        logical = {"AND", "OR", "NOT", "$and", "$or", "$not"}
        for key, value in filters.items():
            if key in logical and isinstance(value, list):
                for sub in value:
                    if isinstance(sub, dict):
                        keys.extend(cls._extract_filter_keys(sub))
            elif not key.startswith("$") and value != "*":
                keys.append(key)
        return sorted(set(keys))

    def _build_missing_index_message(self, exc: Exception, filters: Optional[Dict[str, Any]] = None) -> str:
        """Build an actionable error message with gcloud index creation command."""
        project_flag = f" --project='{self.project_id}'" if self.project_id else ""
        filter_keys = self._extract_filter_keys(filters)
        field_configs = [f"--field-config=order=ASCENDING,field-path='payload.{field}'" for field in filter_keys]
        vector_config = (
            f"""--field-config="field-path={self.vector_field},"""
            f"""vector-config='{{\\"dimension\\":\\"{self.embedding_model_dims}\\", \\"flat\\": \\"{{}}\\"}}'" """
        ).strip()
        field_configs.append(vector_config)

        gcloud_cmd = (
            f"gcloud firestore indexes composite create{project_flag} "
            f"--collection-group='{self.collection_name}' "
            f"--database='{self.database}' "
            f"--query-scope=COLLECTION " + " ".join(field_configs)
        )
        return (
            f"Firestore vector search failed due to a missing vector index or precondition error: {exc}\n"
            f"Create the required Firestore vector index with:\n"
            f"  {gcloud_cmd}"
        )

    def create_col(
        self,
        name: Optional[str] = None,
        vector_size: Optional[int] = None,
        distance: Optional[Union[str, Any]] = None,
    ) -> None:
        """Configure the active Firestore collection.

        Firestore creates collections lazily on first document write, so this updates
        the active collection reference and validates vector dimensions and distance measure.

        Args:
            name: Optional new collection name.
            vector_size: Optional vector dimension size (1..2048).
            distance: Optional distance measure ("COSINE", "EUCLIDEAN", "DOT_PRODUCT", or DistanceMeasure).
        """
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Collection name must be a non-empty string.")
            self.collection_name = name.strip()
            self.collection = self.client.collection(self.collection_name)

        if vector_size is not None:
            if isinstance(vector_size, bool) or not isinstance(vector_size, int) or vector_size <= 0:
                raise ValueError(
                    f"vector_size must be an integer between 1 and {self.MAX_VECTOR_DIMS}, got {vector_size}."
                )
            if vector_size > self.MAX_VECTOR_DIMS:
                raise ValueError(
                    f"vector_size={vector_size} exceeds Google Cloud Firestore's maximum vector dimension "
                    f"limit of {self.MAX_VECTOR_DIMS}."
                )
            self.embedding_model_dims = vector_size

        if distance is not None:
            resolved_enum = self._resolve_distance_measure(distance)
            self._distance_measure_enum = resolved_enum
            self.distance_measure = (
                resolved_enum.name if hasattr(resolved_enum, "name") else str(distance).strip().upper()
            )

        logger.info(
            "Configured Firestore collection '%s' (database='%s', dims=%d, distance_measure=%s). "
            "Firestore creates collections lazily on first write.",
            self.collection_name,
            self.database,
            self.embedding_model_dims,
            self.distance_measure,
        )

    def insert(
        self,
        vectors: List[List[float]],
        payloads: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> None:
        """Insert vectors and payloads into Firestore in WriteBatch chunks of <= 500.

        Args:
            vectors: List of embedding vectors to insert.
            payloads: Optional list of metadata payload dictionaries.
            ids: Optional list of document IDs (auto-generated UUIDs if omitted).
        """
        if not vectors:
            return

        if payloads is not None and len(payloads) != len(vectors):
            raise ValueError(f"Payload count ({len(payloads)}) must match vector count ({len(vectors)}).")
        if ids is not None and len(ids) != len(vectors):
            raise ValueError(f"ID count ({len(ids)}) must match vector count ({len(vectors)}).")

        resolved_ids = [str(doc_id) for doc_id in ids] if ids is not None else [str(uuid.uuid4()) for _ in vectors]
        resolved_payloads = payloads if payloads is not None else [{} for _ in vectors]

        prepared_docs = []
        for doc_id, vec, payload in zip(resolved_ids, vectors, resolved_payloads):
            if not doc_id.strip() or "/" in doc_id:
                raise ValueError(f"Invalid Firestore document ID '{doc_id}': must be non-empty and not contain '/'.")
            validated_vec = self._validate_vector(vec)
            doc_data = {
                self.vector_field: Vector(validated_vec),
                "payload": dict(payload) if payload is not None else {},
            }
            prepared_docs.append((doc_id, doc_data))

        logger.info("Inserting %d vectors into Firestore collection '%s'.", len(prepared_docs), self.collection_name)

        for start in range(0, len(prepared_docs), self.MAX_BATCH_SIZE):
            chunk = prepared_docs[start : start + self.MAX_BATCH_SIZE]
            batch = self.client.batch()
            for doc_id, doc_data in chunk:
                doc_ref = self.collection.document(doc_id)
                batch.set(doc_ref, doc_data)
            batch.commit()

    def search(
        self,
        query: str,
        vectors: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[OutputData]:
        """Search for similar vectors using Firestore native find_nearest().

        Args:
            query: Query string (unused directly by vector search, kept for interface parity).
            vectors: Query embedding vector.
            top_k: Maximum number of nearest neighbors to return (1..1000). Defaults to 5.
            filters: Optional metadata pre-filters applied via Firestore FieldFilter.

        Returns:
            List of OutputData ordered by similarity (higher score = more similar).
        """
        validated_vec = self._validate_vector(vectors)

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be an integer between 1 and {self.MAX_SEARCH_LIMIT}, got {top_k}.")
        if top_k > self.MAX_SEARCH_LIMIT:
            raise ValueError(
                f"top_k={top_k} exceeds Google Cloud Firestore's find_nearest() limit of "
                f"{self.MAX_SEARCH_LIMIT}. Please use top_k <= {self.MAX_SEARCH_LIMIT}."
            )

        base_query = self._apply_filters(self.collection, filters)

        find_nearest_kwargs: Dict[str, Any] = {
            "vector_field": self.vector_field,
            "query_vector": Vector(validated_vec),
            "distance_measure": self._distance_measure_enum,
            "limit": top_k,
            "distance_result_field": self.DISTANCE_RESULT_FIELD,
        }
        if self.distance_threshold is not None:
            find_nearest_kwargs["distance_threshold"] = self.distance_threshold

        vector_query = base_query.find_nearest(**find_nearest_kwargs)

        try:
            docs = vector_query.get()
        except Exception as exc:
            if _is_failed_precondition(exc):
                raise RuntimeError(self._build_missing_index_message(exc, filters)) from exc
            raise

        results: List[OutputData] = []
        for doc in docs:
            data = doc.to_dict() or {}
            raw_distance = data.get(self.DISTANCE_RESULT_FIELD)
            score = self._distance_to_score(raw_distance)
            payload = data.get("payload")
            results.append(
                OutputData(
                    id=str(doc.id),
                    score=score,
                    payload=payload if isinstance(payload, dict) else {},
                )
            )
        return results

    def delete(self, vector_id: str) -> None:
        """Delete a vector document by ID.

        Args:
            vector_id: Document ID to delete.
        """
        self.collection.document(str(vector_id)).delete()

    def update(
        self,
        vector_id: str,
        vector: Optional[List[float]] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Optional[bool]:
        """Update an existing vector and/or its payload without creating a new document.

        Args:
            vector_id: Document ID to update.
            vector: Optional replacement embedding vector.
            payload: Optional replacement payload dictionary.

        Returns:
            True if updated, False if no document with vector_id exists, None if nothing to update.
        """
        if vector is None and payload is None:
            return None

        update_fields: Dict[str, Any] = {}
        if vector is not None:
            validated_vec = self._validate_vector(vector)
            update_fields[self.vector_field] = Vector(validated_vec)
        if payload is not None:
            update_fields["payload"] = dict(payload)

        try:
            self.collection.document(str(vector_id)).update(update_fields)
            return True
        except Exception as exc:
            if _is_not_found(exc):
                logger.warning(
                    "No document found with ID '%s' to update in collection '%s'.", vector_id, self.collection_name
                )
                return False
            raise

    def get(self, vector_id: str) -> Optional[OutputData]:
        """Retrieve a vector document by ID.

        Args:
            vector_id: Document ID to retrieve.

        Returns:
            OutputData if found, otherwise None.
        """
        doc = self.collection.document(str(vector_id)).get()
        if not getattr(doc, "exists", False):
            return None
        data = doc.to_dict() or {}
        payload = data.get("payload")
        return OutputData(
            id=str(doc.id),
            score=None,
            payload=payload if isinstance(payload, dict) else {},
        )

    def list_cols(self) -> List[str]:
        """List all top-level collection IDs in the Firestore database."""
        return [col.id for col in self.client.collections()]

    def delete_col(self) -> None:
        """Batch-delete all documents in the active collection (<= 500 per WriteBatch)."""
        deleted_total = 0
        while True:
            docs = list(self.collection.limit(self.MAX_BATCH_SIZE).stream())
            if not docs:
                break
            batch = self.client.batch()
            for doc in docs:
                batch.delete(doc.reference)
            batch.commit()
            deleted_total += len(docs)
            if len(docs) < self.MAX_BATCH_SIZE:
                break
        logger.info("Deleted %d documents from Firestore collection '%s'.", deleted_total, self.collection_name)

    def _get_document_count(self) -> int:
        """Return document count using count() aggregation with stream() fallback."""
        try:
            agg_result = self.collection.count().get()
            if agg_result:
                first = agg_result[0]
                if isinstance(first, (list, tuple)) and first:
                    return int(first[0].value)
                if hasattr(first, "value"):
                    return int(first.value)
            return 0
        except Exception as exc:
            logger.debug("Firestore count() aggregation failed (%s); falling back to stream().", exc)
            return sum(1 for _ in self.collection.stream())

    def col_info(self) -> Dict[str, Any]:
        """Return metadata about the active Firestore collection."""
        return {
            "name": self.collection_name,
            "database": self.database,
            "project_id": self.project_id or getattr(self.client, "project", None),
            "vector_field": self.vector_field,
            "embedding_model_dims": self.embedding_model_dims,
            "distance_measure": self.distance_measure,
            "document_count": self._get_document_count(),
        }

    def list(
        self,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = 100,
    ) -> List[List[OutputData]]:
        """List documents in the collection with optional metadata filters and limit.

        Args:
            filters: Optional metadata filters applied via Firestore FieldFilter.
            top_k: Maximum number of documents to return. Defaults to 100.

        Returns:
            A single-element list containing the list of OutputData records (matching Mem0's list() convention).
        """
        query = self._apply_filters(self.collection, filters)
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(f"top_k must be a positive integer, got {top_k}.")
            query = query.limit(top_k)

        results: List[OutputData] = []
        for doc in query.stream():
            data = doc.to_dict() or {}
            payload = data.get("payload")
            results.append(
                OutputData(
                    id=str(doc.id),
                    score=None,
                    payload=payload if isinstance(payload, dict) else {},
                )
            )
        return [results]

    def reset(self) -> None:
        """Delete all documents in the collection and reset collection configuration."""
        logger.warning("Resetting Firestore collection '%s'...", self.collection_name)
        self.delete_col()
        self.create_col(self.collection_name, self.embedding_model_dims, self.distance_measure)
