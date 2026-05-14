import sys, json
sys.path.insert(0, '.')
from pathlib import Path
from src.data.noise_injector import NoiseInjector

inj = NoiseInjector()

# 先看 process_stream 的签名
import inspect
print(inspect.signature(inj.process_stream))
