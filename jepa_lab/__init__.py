"""Kinesis JEPA Lab — Multi-Model JEPA Benchmarking, MPS Training & Hot-Swap Deployment.

Benchmarks 4 controlled JEPA architectures on real dual-view MuJoCo LIBERO + bidirectional
verb-displacement + physical disturbance datasets:
  - M0: Kinesis Online Linear JEPA (current baseline)
  - M1: Roll-JEPA (temporally factorized BPTT h=4x4 + dual-endpoint action anchoring)
  - M2: OpenSolved-JEPA / ZT-CTA (zero-template centered tangent language-displacement alignment)
  - M3: Kinesis-JEPA v2 (unified Roll-JEPA BPTT + ZT-CTA + soft variance guard + online surprise)
"""
