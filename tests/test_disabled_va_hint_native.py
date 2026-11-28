# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Driver-selected VA placement must allow real map/unmap with stable views.

Bound the child: affected CUDA/WSL drivers can spin rather than returning an
error from cuMemAddressReserve when given a preferred address.
"""
import os
import subprocess
import sys

import pytest


def test_driver_selected_va_maps_and_unmaps_without_moving_live_data():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    script = r'''
import torch
from kvcached import vmm_ops as native
torch.cuda.set_device(0)
page = 2 * 1024**2
native.init_kvcached('cuda:0', page, True)
try:
    tensor, = native.create_kv_tensors(2*page, 1, 'cuda:0', 1, 1, 0, False, page)
    pointer = tensor.data_ptr()
    assert native.map_to_kv_tensors([0, page], 0)
    tensor[:1024].fill_(19)
    torch.cuda.synchronize()
    assert native.unmap_from_kv_tensors([page], 0)
    assert torch.all(tensor[:1024] == 19).item()
    assert native.map_to_kv_tensors([page], 0)
    tensor[page:page+1024].fill_(23)
    torch.cuda.synchronize()
    assert torch.all(tensor[:1024] == 19).item()
    assert torch.all(tensor[page:page+1024] == 23).item()
    assert tensor.data_ptr() == pointer
    assert native.unmap_from_kv_tensors([0, page], 0)
finally:
    native.shutdown_kvcached()
print('VA_HINT_DISABLED_PASS')
'''
    env = dict(os.environ, KVCACHED_DISABLE_VA_HINT='1',
               ENABLE_KVCACHED='false', KVCACHED_AUTOPATCH='0')
    result = subprocess.run([sys.executable, '-u', '-c', script],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'VA_HINT_DISABLED_PASS' in result.stdout
