"""Queue buffers used by online callbacks (e.g. nearest-neighbour, retrieval)."""

from typing import Iterable, Union

import torch

from ..utils.host_state import HostStateMixin


class UnsortedQueue(HostStateMixin, torch.nn.Module):
    """A queue data structure that stores tensors with a maximum length.

    This module implements a circular buffer that stores tensors up to a
    maximum length. When the queue is full, new items overwrite the oldest ones.

    Args:
        max_length: Maximum number of elements to store in the queue
        shape: Shape of each element (excluding batch dimension). Can be int or tuple
        dtype: Data type of the tensors to store
    """

    _state_names = ("pointer", "filled", "initialized")

    def __init__(
        self, max_length: int, shape: Union[int, Iterable[int]] = None, dtype=None
    ):
        super().__init__()
        self.max_length = max_length
        self.register_buffer("pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("filled", torch.zeros((), dtype=torch.bool))
        if shape is None:
            # Initialize with a placeholder shape that will be updated on first append
            self.register_buffer("out", torch.zeros((max_length, 1), dtype=dtype))
            self.register_buffer("initialized", torch.tensor(False))
        else:
            if type(shape) is int:
                shape = (shape,)
            self.register_buffer(
                "out", torch.zeros((max_length,) + tuple(shape), dtype=dtype)
            )
            self.register_buffer("initialized", torch.tensor(True))

    def append(self, item):
        """Append item(s) to the queue.

        Args:
            item: Tensor to append. First dimension is batch size.

        Returns:
            Current contents of the queue
        """
        if self.max_length == 0:
            return item

        # Initialize buffer with correct shape on first use
        state = self._read_state()
        if not state["initialized"]:
            shape = (self.max_length,) + item.shape[1:]
            new_out = torch.zeros(shape, dtype=item.dtype, device=item.device)
            self.out.resize_(shape)
            self.out.copy_(new_out)
            self._write_state(initialized=True)

        batch_size = item.size(0)
        pointer = state["pointer"]

        # Handle case where batch is larger than queue capacity
        if batch_size >= self.max_length:
            # Keep only the last max_length items from the batch
            self.out[:] = item[-self.max_length :]
            self._write_state(pointer=0, filled=True)
        elif pointer + batch_size < self.max_length:
            self.out[pointer : pointer + batch_size] = item
            self._write_state(pointer=pointer + batch_size)
        else:
            remaining = self.max_length - pointer
            self.out[-remaining:] = item[:remaining]
            self.out[: batch_size - remaining] = item[remaining:]
            self._write_state(pointer=batch_size - remaining, filled=True)
        return self.get()

    def get(self):
        """Get current contents of the queue.

        Returns:
            Tensor containing all items currently in the queue
        """
        state = self._read_state()
        return self.out if state["filled"] else self.out[: state["pointer"]]

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Resize ``out`` to the saved shape before loading (#400).

        Lightning's checkpoint resume calls the recursive
        ``_load_from_state_dict`` hook, not the public ``load_state_dict``,
        so a fresh queue (deferred shape, ``out=(max_length, 1)``) cannot
        accept a saved buffer of e.g. shape ``(max_length,)`` from a queue
        that was first appended with scalar-label data.
        """
        saved = state_dict.get(prefix + "out")
        if saved is not None and tuple(saved.shape) != tuple(self.out.shape):
            self.out.resize_(saved.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _test():
        q = UnsortedQueue(0)
        for i in range(10):
            v = q.append(torch.Tensor([i]))
            assert v.numel() == 1
            assert v[0] == i

        q = UnsortedQueue(5)
        for i in range(10):
            v = q.append(torch.Tensor([i]))
            if i < 5:
                assert v[-1] == i
        assert v.numel() == 5
        assert 9 in v.numpy()
        assert 8 in v.numpy()
        assert 7 in v.numpy()
        assert 6 in v.numpy()
        assert 5 in v.numpy()
        assert 4 not in v.numpy()
        assert 3 not in v.numpy()
        assert 2 not in v.numpy()
        assert 1 not in v.numpy()
        assert 0 not in v.numpy()
        return True


class OrderedQueue(HostStateMixin, torch.nn.Module):
    """A queue that maintains insertion order of elements.

    Similar to UnsortedQueue but tracks the order in which items were inserted,
    allowing retrieval in the original insertion order even after wraparound.

    Args:
        max_length: Maximum number of elements to store in the queue
        shape: Shape of each element (excluding batch dimension). Can be int or tuple
        dtype: Data type of the tensors to store
    """

    _state_names = ("pointer", "filled", "initialized", "global_counter")

    def __init__(
        self, max_length: int, shape: Union[int, Iterable[int]] = None, dtype=None
    ):
        super().__init__()
        self.max_length = max_length
        self.register_buffer("pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("filled", torch.zeros((), dtype=torch.bool))
        self.register_buffer("global_counter", torch.zeros((), dtype=torch.long))

        if shape is None:
            # Initialize with placeholder shapes that will be updated on first append
            self.register_buffer("out", torch.zeros((max_length, 1), dtype=dtype))
            self.register_buffer(
                "order_indices", torch.zeros(max_length, dtype=torch.long)
            )
            self.register_buffer("initialized", torch.tensor(False))
        else:
            if type(shape) is int:
                shape = (shape,)
            self.register_buffer(
                "out", torch.zeros((max_length,) + tuple(shape), dtype=dtype)
            )
            self.register_buffer(
                "order_indices", torch.zeros(max_length, dtype=torch.long)
            )
            self.register_buffer("initialized", torch.tensor(True))

    def append(self, item):
        """Append item(s) to the queue with order tracking.

        Args:
            item: Tensor to append. First dimension is batch size.

        Returns:
            Current contents of the queue in insertion order
        """
        if self.max_length == 0:
            return item

        # Initialize buffer with correct shape on first use
        state = self._read_state()
        if not state["initialized"]:
            shape = (self.max_length,) + item.shape[1:]
            new_out = torch.zeros(shape, dtype=item.dtype, device=item.device)
            self.out.resize_(shape)
            self.out.copy_(new_out)
            self._write_state(initialized=True)

        batch_size = item.size(0)
        pointer = state["pointer"]
        count = state["global_counter"]

        # Handle case where batch is larger than queue capacity
        if batch_size >= self.max_length:
            # Keep only the last max_length items from the batch
            self.out[:] = item[-self.max_length :]
            self.order_indices[:] = torch.arange(
                count + batch_size - self.max_length,
                count + batch_size,
                device=self.order_indices.device,
            )
            self._write_state(pointer=0, filled=True, global_counter=count + batch_size)
        elif pointer + batch_size < self.max_length:
            # Simple case: no wraparound
            self.out[pointer : pointer + batch_size] = item
            # Assign sequential order indices
            self.order_indices[pointer : pointer + batch_size] = torch.arange(
                count,
                count + batch_size,
                device=self.order_indices.device,
            )
            self._write_state(
                pointer=pointer + batch_size, global_counter=count + batch_size
            )
        else:
            # Wraparound case
            remaining = self.max_length - pointer
            self.out[-remaining:] = item[:remaining]
            self.out[: batch_size - remaining] = item[remaining:]

            # Update order indices for wraparound
            self.order_indices[-remaining:] = torch.arange(
                count,
                count + remaining,
                device=self.order_indices.device,
            )
            self.order_indices[: batch_size - remaining] = torch.arange(
                count + remaining,
                count + batch_size,
                device=self.order_indices.device,
            )

            self._write_state(
                pointer=batch_size - remaining,
                filled=True,
                global_counter=count + batch_size,
            )

        return self.get()

    def get(self):
        """Get current contents sorted by insertion order.

        Returns:
            Tensor containing items sorted by their original insertion order
        """
        state = self._read_state()
        if state["filled"]:
            # Sort by order indices and return corresponding data
            sorted_idx = torch.argsort(self.order_indices)
            return self.out[sorted_idx]
        else:
            # Only sort the filled portion
            pointer = state["pointer"]
            sorted_idx = torch.argsort(self.order_indices[:pointer])
            return self.out[:pointer][sorted_idx]

    def get_unsorted(self):
        """Get current contents without sorting (like UnsortedQueue).

        Returns:
            Tensor containing items in buffer order
        """
        state = self._read_state()
        return self.out if state["filled"] else self.out[: state["pointer"]]

    @staticmethod
    def _test():
        # Test with max_length = 0
        q = OrderedQueue(0)
        for i in range(10):
            v = q.append(torch.Tensor([i]))
            assert v.numel() == 1
            assert v[0] == i

        # Test with max_length = 5
        q = OrderedQueue(5)
        for i in range(10):
            v = q.append(torch.Tensor([i]))
            if i < 5:
                assert v[-1] == i
                assert len(v) == i + 1
            else:
                assert len(v) == 5
                # Should contain last 5 items in order
                expected = torch.tensor(
                    [i - 4, i - 3, i - 2, i - 1, i], dtype=torch.float32
                )
                assert torch.allclose(v, expected)

        # Test batch append
        q = OrderedQueue(10, shape=2)
        batch1 = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.float32)
        batch2 = torch.tensor([[7, 8], [9, 10]], dtype=torch.float32)

        v1 = q.append(batch1)
        assert v1.shape == (3, 2)

        v2 = q.append(batch2)
        assert v2.shape == (5, 2)
        expected = torch.tensor(
            [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=torch.float32
        )
        assert torch.allclose(v2, expected)

        # Test wraparound preserves order
        batch3 = torch.tensor(
            [[11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22]],
            dtype=torch.float32,
        )
        v3 = q.append(batch3)
        assert v3.shape == (10, 2)
        # Should have items 2-11 in order (0-1 were overwritten)
        expected = torch.tensor(
            [
                [3, 4],
                [5, 6],
                [7, 8],
                [9, 10],
                [11, 12],
                [13, 14],
                [15, 16],
                [17, 18],
                [19, 20],
                [21, 22],
            ],
            dtype=torch.float32,
        )
        assert torch.allclose(v3, expected)

        return True

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Resize ``out`` / ``order_indices`` to saved shapes before loading (#400).

        See ``UnsortedQueue._load_from_state_dict`` for the underlying reason
        the public ``load_state_dict`` override is bypassed by Lightning.
        """
        saved_out = state_dict.get(prefix + "out")
        if saved_out is not None and tuple(saved_out.shape) != tuple(self.out.shape):
            self.out.resize_(saved_out.shape)
        saved_order = state_dict.get(prefix + "order_indices")
        if saved_order is not None and tuple(saved_order.shape) != tuple(
            self.order_indices.shape
        ):
            self.order_indices.resize_(saved_order.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
