#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os

dirs = [d for d in os.listdir('.') if os.path.isdir(d)]
for d in dirs:
    print(d)
