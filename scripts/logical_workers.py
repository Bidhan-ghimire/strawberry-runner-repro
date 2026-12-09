"""Single-process worker pool emulation for the seed-42 Ultralytics 8.4.9 map dataset."""

import copy
import itertools
import random
from collections import deque


class BufferedBatchSampler:
    """Advance the original sampler as far ahead as the native eight-worker prefetch queue."""

    def __init__(self, sampler, ahead):
        self.sampler = sampler
        self.ahead = ahead

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        # Ultralytics repeats its batch sampler indefinitely across epoch boundaries.
        stream = itertools.chain.from_iterable(iter(self.sampler) for _ in itertools.count())
        pending = deque(itertools.islice(stream, self.ahead))
        for batch in stream:
            pending.append(batch)
            yield pending.popleft()


class LogicalDataset:
    def __init__(self, original, workers):
        self.original = original
        self.workers = workers
        self.slots = {}
        self.batch_index = 0

    def __len__(self):
        return len(self.original)

    def __getattr__(self, name):
        # Propagate normal dataset metadata and close_mosaic(), including during loader reset.
        return getattr(object.__getattribute__(self, "original"), name)

    def __getitem__(self, index):
        return self.original[index]

    def __getitems__(self, indices):
        import numpy as np
        import torch

        worker = torch.utils.data.get_worker_info()
        if worker is None or worker.id != 0 or worker.num_workers != 1:
            raise RuntimeError("Logical batch dispatch requires one physical DataLoader worker.")
        slot = self.batch_index % self.workers
        self.batch_index += 1
        if slot not in self.slots:
            # PyTorch assigns base_seed + worker_id. Ultralytics seed_worker() then
            # seeds Python and NumPy with torch.initial_seed() modulo 2**32.
            seed = worker.seed + slot
            self.slots[slot] = (
                copy.deepcopy(self.original),
                random.Random(seed % 2**32).getstate(),
                np.random.RandomState(seed % 2**32).get_state(),
                torch.Generator().manual_seed(seed).get_state(),
            )
        dataset, python_rng, numpy_rng, torch_rng = self.slots[slot]
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        # A full mutable dataset per slot preserves the Mosaic/MixUp image buffer
        # and transform state. Collation is part of the same worker task.
        batch = dataset.collate_fn([dataset[i] for i in indices])
        self.slots[slot] = dataset, random.getstate(), np.random.get_state(), torch.get_rng_state()
        return batch


def already_collated(batch):
    return batch


def build_logical_loader(dataset, batch_size, workers, rank, pin_memory=True):
    import torch
    import ultralytics
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.utils import RANK

    if ultralytics.__version__ != "8.4.9" or rank != -1 or RANK != -1 or workers != 8:
        raise ValueError("Logical workers are implemented for single-GPU Ultralytics 8.4.9 with 8 original workers.")
    # Use the same generator for DataLoader's worker base seed and RandomSampler.
    # Only two physical batches are prefetched. The remaining thirty are index lists.
    generator = torch.Generator().manual_seed(6148914691236517205 + RANK)
    sampler = torch.utils.data.RandomSampler(dataset, generator=generator)
    batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=False)
    physical_prefetch = 2
    buffered = BufferedBatchSampler(batches, ahead=4 * workers - physical_prefetch)
    return InfiniteDataLoader(LogicalDataset(dataset, workers), batch_sampler=buffered,
                              num_workers=1, prefetch_factor=physical_prefetch,
                              pin_memory=pin_memory, generator=generator, worker_init_fn=seed_worker,
                              collate_fn=already_collated)
