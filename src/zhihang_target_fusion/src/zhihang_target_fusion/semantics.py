"""Official model IDs and static/dynamic target semantics."""

MODEL_CLASSES = (
    "prius_hybrid",
    "car_lexus",
    "car_opel",
    "person_white",
    "prius_hybrid_camo",
    "fire_truck",
    "suv_camo",
    "person_red",
)

STATIC_CLASS_IDS = frozenset(range(6))
DYNAMIC_CLASS_IDS = frozenset((6, 7))


def validate_class(class_id: int, class_name: str) -> None:
    if not isinstance(class_id, int) or isinstance(class_id, bool):
        raise ValueError("class_id must be an integer")
    if class_id < 0 or class_id >= len(MODEL_CLASSES):
        raise ValueError("class_id is outside the official eight-class contract")
    if class_name != MODEL_CLASSES[class_id]:
        raise ValueError("class_id and class_name disagree")
