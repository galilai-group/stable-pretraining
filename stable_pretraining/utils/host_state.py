"""Scalar buffers that can be read without waiting for the GPU."""

import torch


class HostStateMixin:
    """Remember the values of a module's scalar buffers on the host.

    Counters and coefficients (a queue's position, an EMA decay) are registered
    buffers so that checkpoints contain them. Reading a buffer that lives on a GPU
    blocks until all queued work is done, which is expensive in a training step.
    The values are therefore remembered here, and read again only after someone
    else wrote to a buffer (checkpoint loading, a move to another device, DDP's
    buffer broadcast).

    Subclasses list the buffers in ``_state_names``, read them with
    :meth:`_read_state` and set them with :meth:`_write_state`.
    """

    _state_names: tuple = ()
    _state_seen = None

    def _read_state(self) -> dict:
        """Return the scalar buffers as Python numbers."""
        buffers = [getattr(self, name) for name in self._state_names]
        if self._state_seen is not None:
            seen, versions, values = self._state_seen
            if all(a is b for a, b in zip(buffers, seen)) and versions == [
                self._version_of(b) for b in buffers
            ]:
                return dict(values)
        try:
            numbers = torch.stack([b.double() for b in buffers]).tolist()
        except TypeError:
            # Backends without float64 (e.g. MPS) cannot stack mixed buffers in double.
            numbers = [b.item() for b in buffers]
        values = {
            name: number if buffer.is_floating_point() else int(number)
            for name, buffer, number in zip(self._state_names, buffers, numbers)
        }
        self._remember_state(values)
        return dict(values)

    def _write_state(self, **values) -> None:
        """Set scalar buffers, given all or some of them by name."""
        state = self._read_state()
        for name, value in values.items():
            buffer = getattr(self, name)
            buffer.fill_(value)
            if buffer.is_floating_point():  # remember what the buffer holds
                value = torch.tensor(value, dtype=buffer.dtype).item()
            state[name] = value
        self._remember_state(state)

    def _remember_state(self, values: dict) -> None:
        buffers = [getattr(self, name) for name in self._state_names]
        versions = [self._version_of(b) for b in buffers]
        # Inference tensors do not count writes: always read those.
        self._state_seen = None if None in versions else (buffers, versions, values)

    @staticmethod
    def _version_of(buffer):
        return None if buffer.is_inference() else buffer._version

    def __getstate__(self):
        return {**self.__dict__, "_state_seen": None}
