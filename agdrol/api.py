#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 20 15:07:42 2026

@author: rzwang
"""

# agdrol/api.py

from .multi_fit import fit_agdrol_multi
from .continuous_fit import fit_agdrol_continuous
from .krr import fit_agdrol_krr


def fit_agdrol(method="multi", **kwargs):
    method = method.lower()

    if method in ["multi", "finite", "finite-source"]:
        return fit_agdrol_multi(**kwargs)

    if method in ["continuous", "cont", "localized"]:
        return fit_agdrol_continuous(**kwargs)

    if method in ["krr", "kernel"]:
        return fit_agdrol_krr(**kwargs)

    raise ValueError(
        "Unknown method. Use method='multi', method='continuous', or method='krr'."
    )