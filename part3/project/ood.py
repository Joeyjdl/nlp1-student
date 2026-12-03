"""
OOD / domain-shift experiments for PAWS LLM runs (stub).
"""
from __future__ import annotations


def build_ood_set(*_args, **_kwargs):
    raise NotImplementedError("build_ood_set: construct or load a PAWS-compatible OOD pair set")


def run_ood_eval(*_args, **_kwargs):
    raise NotImplementedError("run_ood_eval: score enabled RUNS on an OOD set and save metrics")
