"""Fixed qualification rules shared by capture and the CPU verdict."""

IQ_FORMATS = ("GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS")
PARTS = ("gate_up", "down")
EXPERT_CHECKS = (
    {f"{bank}/{fmt}/{part}" for bank in ("core", "extra") for fmt in IQ_FORMATS for part in PARTS}
    | {f"native/MXFP4_E2M1/{part}" for part in PARTS}
    | {f"source/MXFP4_E2M1/{p}" for p in ("w1", "w3", "w2")}
)

HEAD_MARGIN_NATS = 0.01
EOS_TOLERANCE_NATS = 1e-3


def index_margin(cutoff, next_score):
    return 2 * abs(cutoff - next_score)


def capture_key(arm, probe, layer):
    return f"{arm}|{probe}|{layer}"
