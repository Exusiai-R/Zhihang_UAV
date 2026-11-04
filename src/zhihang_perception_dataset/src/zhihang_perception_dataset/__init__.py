"""Offline-only Zhihang dataset tooling."""

OFFLINE_AUTHORIZATION = "GENERATE_DATASET_ONLY"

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

# The official manual table spans pages 4-5: the last two model classes are
# dynamic targets.  Keep this mapping explicit because ``suv_camo`` is easy to
# misclassify as static when looking only at the class ordering.
STATIC_CLASSES = frozenset(MODEL_CLASSES[:6])
DYNAMIC_CLASSES = frozenset(MODEL_CLASSES[6:])
