from .build_hybrid import build_hybrid_model
from .hybrid_lm    import HybridLm
from .quant_linear import QuantLinear
from .types        import HybridSpec, QuantSpec

'''
hybrid/
├── __init__.py
├── types.py
│   ├── EmbedSpec
│   ├── PosSpec
│   ├── MlaSpec
│   ├── KvSpec
│   ├── AttnSpec
│   ├── ConvSpec
│   ├── GdnSpec
│   ├── FfnSpec
│   ├── NormSpec
│   ├── LoopSpec
│   ├── QuantSpec
│   └── HybridSpec
├── build_hybrid.py
│   ├── build_hybrid_model()
│   └── _build_hybrid_spec()
├── gated_delta.py
│   └── gated_delta_chunk()
├── int_norm.py
│   └── IntNorm
│       └── forward()
├── quant_linear.py
│   └── QuantLinear
│       ├── forward()
│       └── quant_bits()
├── hybrid_block.py
│   └── HybridBlock
│       └── forward()
└── hybrid_lm.py
    └── HybridLm
        ├── forward()
        └── quant_progress()
'''
