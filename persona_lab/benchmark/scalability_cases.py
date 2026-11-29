"""The V6 experiment matrix, shared by the runner and the report reader."""

from itertools import product


STUDY = "focal-scalability"
SCHEMA_VERSION = 5
BASE_COMMIT = "0f9940827d2444c10e6f60d0991ef485065a48db"
SEEDS = (42, 43, 44)
COUNTS = (50, 100, 300, 600)
DEVICES = ("cpu", "cuda")
BATCH_SIZES = (1, 4, 16, 32)
PARENT_SIZE = 600
PRIMARY_BATCH_SIZE = 4
BATCHING_SEED = 42
BATCHING_COUNT = 100


def _case(experiment, seed, count, device, batch_size, dtype="float32"):
    return {
        "case": f"{experiment}-{device.replace(':', '-')}-{seed}-{count}-batch{batch_size}",
        "experiment": experiment, "scenario": "C", "seed": seed,
        "requested_observations": count, "requested_device": device, "dtype": dtype,
        "batch_size": batch_size, "focal_mode": "per-observation",
        "configured_initial_focal_factor": 1.5, "identity_ground_truth": "head-only",
        "strategy": "J200",
    }


def case_matrix(seeds=SEEDS, counts=COUNTS, devices=DEVICES, batch_size=PRIMARY_BATCH_SIZE, *, primary_only=False, dtype="float32"):
    """List every configuration, including the shared primary/batching case."""
    if dtype not in ("float32", "float64"):
        raise ValueError("Unsupported scalability arithmetic")
    primary = [_case("primary", seed, count, device, batch_size, dtype)
               for device, count, seed in product(devices, counts, seeds)]
    if primary_only:
        return primary
    batching = []
    for device, size in product(devices, BATCH_SIZES):
        case = _case("batching", BATCHING_SEED, BATCHING_COUNT, device, size, dtype)
        if size == batch_size and (dtype == "float64" or size == PRIMARY_BATCH_SIZE) and BATCHING_SEED in seeds and BATCHING_COUNT in counts:
            case["reuse_case"] = _case("primary", BATCHING_SEED, BATCHING_COUNT, device, size, dtype)["case"]
        batching.append(case)
    return primary + batching



NATIVE_COUNTS = (1, 5, 10, 25, 50, 100)


def native_scalability_cases(seeds, *, pilot, jacobian, differentiation_batch):
    from .configuration import NativeCase

    counts = NATIVE_COUNTS[:4] if pilot else NATIVE_COUNTS
    representations = ("oracle2048",) if pilot else ("facepoints620", "oracle2048")
    return tuple(NativeCase("G", representation, seed, views=count, parent_views=NATIVE_COUNTS[-1],
                            scope="identity-local", jacobian=jacobian, differentiation_batch=differentiation_batch)
                 for seed in seeds for representation in representations for count in counts)
