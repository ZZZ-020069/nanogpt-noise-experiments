import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nanogpt_noise.lm_head.colab_prepare_k import require_colab_gpu


class ColabGPU(unittest.TestCase):
    def test_single_native_bf16_gpu_with_enough_memory(self):
        for model, count, native, gib, accepted in (
            ('L4', 1, True, 22, True),
            ('G4', 1, True, 24, True),
            ('A100', 1, True, 40, True),
            ('H100', 1, True, 80, True),
            ('threshold', 1, True, 20, True),
            ('T4', 1, False, 15, False),
            ('emulated', 1, False, 24, False),
            ('too small', 1, True, 19, False),
            ('none', 0, False, 0, False),
            ('multiple', 2, True, 24, False),
        ):
            with self.subTest(model=model), patch.object(torch.cuda, 'device_count', return_value=count), \
                 patch.object(torch.cuda, 'is_bf16_supported', return_value=native) as bf16, \
                 patch.object(torch.cuda, 'get_device_properties',
                              return_value=SimpleNamespace(total_memory=gib * 1024**3)):
                if accepted:
                    require_colab_gpu()
                else:
                    with self.assertRaisesRegex(RuntimeError, 'native BF16'):
                        require_colab_gpu()
                if count == 1:
                    bf16.assert_called_once_with(including_emulation=False)
                else:
                    bf16.assert_not_called()
