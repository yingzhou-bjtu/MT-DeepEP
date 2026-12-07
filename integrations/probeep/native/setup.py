"""Build the optional planner alongside the installed MT-DeepEP extension."""
import os
from pathlib import Path

from setuptools import setup
import torch_musa
import torchada
from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

ROOT = Path(__file__).resolve().parent
MUSA = Path(torch_musa.__file__).resolve().parent
compat = MUSA / 'share/generated_cuda_compatible/include'
# The planner encodes the expert and replica layout at compile time. Rebuild for a different topology.
geometry = {
    'NUM_NODES': ('NUM_SERVERS', 1),
    'NUM_EXPERTS': ('NUM_EXPERTS', 256),
    'TOP_K': ('TOP_K', 8),
    'HIDDEN': ('HIDDEN', 4096),
    'FFN_INTERMEDIATE': ('FFN_INTERMEDIATE', 2048),
    'MAX_TOKENS_PER_RANK': ('MAX_TOKENS_PER_RANK', 4096),
    'DEEPEP_RANKS_PER_SERVER': ('RANKS_PER_SERVER', 8)
}
flags = [f'-DDEEPEP_BALANCED_{macro}={int(os.environ.get(key, default))}' for key, (macro, default) in geometry.items()]
flags += [
    '-DDISABLE_NVSHMEM', '-DDISABLE_SM90_FEATURES', '-DDISABLE_AGGRESSIVE_PTX_INSTRS', '-DPROBEEP_MUSA_BUILD=1',
    '-DPROBEEP_MUSA_LOCAL_SYMMETRIC=1', '-DPROBEEP_MUSA_DIRECT_COMBINE=1', '-fvisibility=hidden',
    f'-DPROBEEP_MUSA_NUM_SMS={int(os.environ.get("PROBEEP_MUSA_NUM_SMS", 60))}',
    f'-DPROBEEP_MUSA_REPLICA_SLOTS={int(os.environ.get("PROBEEP_MUSA_REPLICA_SLOTS", 16))}', '-include',
    str(ROOT / 'compat/probeep_musa_port.h')
]
includes = [
    ROOT / 'csrc', ROOT / 'compat',
    Path(torchada.__file__).parent / 'csrc/stable_compat', MUSA.parent, compat, compat / 'torch/csrc/api/include',
    Path(os.environ.get('MUSA_HOME', '/usr/local/musa')) / 'include',
    Path(os.environ.get('MTSHMEM_DIR', '/usr/local/mtshmem')) / 'include'
]
sources = ['csrc/planner_only.cpp', 'csrc/kernels/moonep_plan.mu', 'csrc/kernels/moonep_transport.mu', 'csrc/kernels/replica_ipc.mu']
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '3.1')
setup(name='probeep-planner',
      version='0.1',
      packages=[],
      cmdclass={'build_ext': BuildExtension},
      ext_modules=[
          MUSAExtension(name='probeep_sglang_mimo_cpp',
                        sources=sources,
                        include_dirs=list(map(str, includes)),
                        extra_compile_args={
                            'cxx': ['-O3', '-ffp-contract=off', '-fno-fast-math', *flags],
                            'mcc': ['-O3', '-Xcompiler', '-O3', *flags, '-DPROBEEP_MUSA_KERNEL_TU=1']
                        })
      ])
