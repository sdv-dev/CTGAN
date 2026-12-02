"""TVAE unit testing module."""

from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pandas as pd
import torch

from ctgan.data_transformer import SpanInfo
from ctgan.synthesizers import TVAE


class TestTVAE:
    @patch('ctgan.synthesizers.tvae.validate_and_set_device')
    def test___init__(self, mock_validate_and_set_device):
        """Test the `__init__` method."""
        # Setup
        mock_validate_and_set_device.return_value = 'cpu'

        # Run
        synth = TVAE()

        # Assert
        assert synth.embedding_dim == 128
        assert synth.compress_dims == (128, 128)
        assert synth.decompress_dims == (128, 128)
        assert synth.batch_size == 500
        assert synth.epochs == 300
        assert synth.loss_values.equals(pd.DataFrame(columns=['Epoch', 'Batch', 'Loss']))
        assert synth.verbose is False
        assert synth._enable_gpu is True
        assert synth._device == 'cpu'
        mock_validate_and_set_device.assert_called_once_with(True, None)

    @patch('ctgan.synthesizers.tvae._loss_function')
    @patch('ctgan.synthesizers.tvae.tqdm')
    def test_fit_verbose(self, tqdm_mock, loss_func_mock):
        """Test verbose parameter prints progress bar."""
        # Setup
        epochs = 1

        def mock_iter():
            for i in range(epochs):
                yield i

        def mock_add(a, b):
            mock_loss = Mock()
            mock_loss.detach().cpu().item.return_value = 1.23456789
            return mock_loss

        loss_mock = MagicMock()
        loss_mock.__add__ = mock_add
        loss_func_mock.return_value = (loss_mock, loss_mock)

        iterator_mock = MagicMock()
        iterator_mock.__iter__.side_effect = mock_iter
        tqdm_mock.return_value = iterator_mock
        synth = TVAE(epochs=epochs, verbose=True)
        train_data = pd.DataFrame({'col1': [0, 1, 2, 3, 4], 'col2': [10, 11, 12, 13, 14]})

        # Run
        synth.fit(train_data)

        # Assert
        tqdm_mock.assert_called_once_with(range(epochs), disable=False)
        assert iterator_mock.set_description.call_args_list[0] == call('Loss: +00.00')
        assert iterator_mock.set_description.call_args_list[1] == call('Loss: +01.23')
        assert iterator_mock.set_description.call_count == 2

    def test__apply_activate(self):
        """Test `_apply_activate` applies the per-span activations.

        ``tanh`` spans must go through ``torch.tanh`` while ``softmax`` spans
        must be resolved as categorical draws (one-hot rows), not ``tanh`` +
        ``argmax`` (which would collapse the categorical distribution onto the
        argmax class and under-generate rare categories).
        """
        # Setup
        synth = TVAE()
        synth.transformer = MagicMock()
        synth.transformer.output_info_list = [
            [SpanInfo(1, 'tanh')],
            [SpanInfo(3, 'softmax')],
        ]
        data = torch.tensor([
            [3.0, 1e4, 0.0, 0.0],
            [-1.0, 0.0, 1e4, 0.0],
            [0.5, 0.0, 0.0, 1e4],
            [2.0, 1e4, 0.0, 0.0],
        ])

        # Run
        result = synth._apply_activate(data)

        # Check
        assert result.shape == (4, 4)
        assert torch.allclose(result[:, 0], torch.tanh(data[:, 0]))
        assert torch.equal(result[:, 1:], result[:, 1:] * (result[:, 1:] == 1.0))
        assert torch.all(result[:, 1:].sum(dim=1) == 1.0)
        expected_classes = torch.tensor([0, 1, 2, 0])
        assert torch.equal(result[:, 1:].argmax(dim=1), expected_classes)

    def test_sample_categorical_columns_match_training_distribution(self):
        """Sampling must not collapse rare categories of discrete columns.

        Regression test for #514: the decoder output for ``softmax`` spans is
        raw logits (the training loss applies ``cross_entropy`` to them), so
        resolving them with ``tanh`` + ``argmax`` only ever generates the class
        with the largest logit. After the fix, classes are drawn from the
        softmax of the logits and every training category is reachable.
        """
        # Setup
        rng = np.random.default_rng(42)
        values = rng.choice(['a', 'b', 'rare'], size=3000, p=[0.90, 0.09, 0.01])
        train_data = pd.DataFrame({'cat': values})
        synth = TVAE(epochs=3, batch_size=100, enable_gpu=False)
        synth.set_random_state(0)

        # Run
        synth.fit(train_data, discrete_columns=['cat'])
        sampled = synth.sample(1000)

        # Check
        observed = set(sampled['cat'].unique())
        assert observed == {'a', 'b', 'rare'}
        rare_ratio = (sampled['cat'] == 'rare').mean()
        assert 0.0 < rare_ratio < 0.1
