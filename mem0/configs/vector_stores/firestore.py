from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_FIRESTORE_VECTOR_DIMS = 2048
VALID_DISTANCE_MEASURES = ("COSINE", "EUCLIDEAN", "DOT_PRODUCT")


class FirestoreConfig(BaseModel):
    """Configuration for Google Cloud Firestore vector store."""

    collection_name: str = Field("mem0", description="Name of the Firestore collection")
    project_id: Optional[str] = Field(None, description="Google Cloud project ID")
    database: str = Field("(default)", description="Firestore database ID")
    credentials_path: Optional[str] = Field(None, description="Path to service account credentials JSON file")
    client: Optional[Any] = Field(None, description="Pre-initialized Google Cloud Firestore client instance")
    embedding_model_dims: int = Field(
        1536,
        description="Dimensions of the embedding vectors (must be between 1 and 2048 for Firestore)",
    )
    vector_field: str = Field("embedding", description="Document field name storing the Firestore Vector")
    distance_measure: str = Field(
        "COSINE",
        description="Distance measure for vector search: COSINE, EUCLIDEAN, or DOT_PRODUCT",
    )
    distance_threshold: Optional[float] = Field(
        None,
        description="Optional distance threshold passed to Firestore find_nearest()",
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("collection_name", "database", "vector_field")
    @classmethod
    def validate_non_empty_strings(cls, value: str, info) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{info.field_name}' must be a non-empty string.")
        return value.strip()

    @field_validator("embedding_model_dims")
    @classmethod
    def validate_embedding_model_dims(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("embedding_model_dims must be an integer between 1 and 2048.")
        if value <= 0:
            raise ValueError(f"embedding_model_dims must be between 1 and {MAX_FIRESTORE_VECTOR_DIMS}, got {value}.")
        if value > MAX_FIRESTORE_VECTOR_DIMS:
            raise ValueError(
                f"embedding_model_dims={value} exceeds Google Cloud Firestore's maximum vector dimension "
                f"limit of {MAX_FIRESTORE_VECTOR_DIMS}. Please use an embedding model with "
                f"<= {MAX_FIRESTORE_VECTOR_DIMS} dimensions."
            )
        return value

    @field_validator("distance_measure", mode="before")
    @classmethod
    def validate_distance_measure(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"distance_measure must be a string, one of: {', '.join(VALID_DISTANCE_MEASURES)}.")
        normalized = value.strip().upper()
        if normalized not in VALID_DISTANCE_MEASURES:
            raise ValueError(
                f"Unsupported distance_measure '{value}'. Must be one of: {', '.join(VALID_DISTANCE_MEASURES)}."
            )
        return normalized

    @model_validator(mode="before")
    @classmethod
    def validate_extra_fields(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(values, dict):
            return values
        allowed_fields = set(cls.model_fields.keys())
        input_fields = set(values.keys())
        extra_fields = input_fields - allowed_fields
        if extra_fields:
            raise ValueError(
                f"Extra fields not allowed: {', '.join(sorted(extra_fields))}. "
                f"Please input only the following fields: {', '.join(sorted(allowed_fields))}"
            )
        return values
