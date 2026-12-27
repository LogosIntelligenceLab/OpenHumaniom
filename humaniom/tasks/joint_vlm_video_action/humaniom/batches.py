import math
import os
import random
import shutil

import numpy as np
import torch

from humaniom.data.sampling import ConcatEpochBatchSampler
from humaniom.data.vision.transforms import build_vla_image_transforms
from humaniom.models.registry import get_model_provider

from .recorded import Recorded


class Dataset(torch.utils.data.Dataset):
    def __init__(self, root, manifest, reader):
        self.task = manifest["task"]
        self.reader = reader
        if reader is not None:
            self.data = reader.train
            self._sample = self.data.__getitem__ if manifest.get("reader") == "lerobot_v21" else self._indexed
            self.n = len(self.data)
        else:
            self._sample = self._recorded
            self.data = Recorded(root, manifest)
            self.aug = build_vla_image_transforms("camera_aware_light_aug")
            self.idx = np.concatenate(
                [np.arange(i["offset"], i["offset"] + i["n"]) for i in self.data.rows if i["robot"] == self.task]
            )
            self.n = len(self.idx)

    def __len__(self):
        return self.n

    def set_epoch(self, epoch):
        self.order.set_epoch(epoch)

    def __getitem__(self, req):
        x = self._sample(req)
        x["dataset_mlp_name"] = self.task
        return x

    def export_norms(self, target):
        if self.reader is not None:
            shutil.copytree(self.reader.norms, target / "norms")
        else:
            shutil.copyfile(self.data.norm_path, target / "fullnorm.json")

    def _indexed(self, req):
        x = self.data[req]
        assert bool(x["sample_valid"]) == bool(req.sample_valid)
        for k in (
            "future_actions",
            "future_action_is_pad",
            "future_action_component_mask",
            "action_dim_mask",
            "history_actions",
            "history_action_is_pad",
            "action_fps",
            "video_fps",
        ):
            x[k] = x[k][0]
        for k in list(x):
            if k.startswith("_") or k in ["text_emb", "source_yaml", "shape_bucket_id", "action_format"]:
                del x[k]
        raw = [((y + 1) * 127.5).round().clamp(0, 255).byte() for y in x["current_video"].transpose(0, 1)]
        x["raw"] = list(self.reader.reasoner_images(raw))
        return x

    def _recorded(self, req):
        index, seed, valid = req
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        random.seed(seed)
        x = self.data.at(int(self.idx[index]))
        idx = torch.where(x["action_dim_mask"])[0]
        for k in ["future_actions", "action_dim_mask", "state", "state_dim_mask", "history_actions"]:
            x[k] = x[k].index_select(-1, idx)
        x["sample_valid"] = torch.tensor(valid)
        # Use the same geometric and lighting draws within a camera clip.
        cv = x["current_video"]
        channels, views, height, width = cv.shape
        order = torch.randperm(views)
        fv = x["future_video"].reshape(channels, views, -1, height, width)
        v = torch.cat([cv.unsqueeze(2), fv], 2).permute(1, 2, 0, 3, 4).contiguous()
        v = (v + 1) * 0.5
        for i, role in enumerate(self.data.augmentation_roles):
            v[i] = torch.nn.functional.interpolate(
                (self.aug.primary if role == "primary" else self.aug.wrist)(v[i]).clamp(0, 1),
                size=cv.shape[-2:],
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        v = v[order].permute(2, 0, 1, 3, 4) * 2 - 1
        x["current_video"] = v[:, :, 0]
        x["future_video"] = v[:, :, 1:].flatten(1, 2)
        x["current_view_indices"] = x["current_view_indices"][order]
        x["future_view_indices"] = x["current_view_indices"].repeat_interleave(fv.shape[2])
        return x


class Order:
    def __init__(self, n, rank, recipe, reader):
        self.reader = reader
        self.n = n
        self.rank = rank
        self.micro = recipe["micro"]
        self.batch = recipe["batch"]
        self.local_batch = self.batch // 8
        self.epochs = recipe["epochs"]
        self.epoch = 0
        self.epoch_steps = reader.record["steps"] if reader is not None else math.ceil(n / self.batch)
        self.total = self.epochs * self.epoch_steps

    def _indexed_batches(self, ep):
        sampler = ConcatEpochBatchSampler(
            self.reader.train.shape_buckets,
            batch_size=self.local_batch,
            world_size=8,
            rank=self.rank,
            seed=42,
            dataset_plan_digest=self.reader.train.dataset_plan_digest,
        )
        if sampler.sampling_digest != self.reader.record["sampler"]:
            raise ValueError("Indexed sampling digest changed after data assembly")
        sampler.set_epoch(ep)
        sched = sampler._epoch_schedule(ep)
        byid = {b.id: b for b in sampler.buckets}
        for step in range(self.epoch_steps):
            k, i = sched[step]
            yield sampler._batch_routes(byid[k], i, ep)

    def _recorded_batches(self, ep):
        order = np.random.default_rng(42 + ep).permutation(self.n)
        for step in range(self.epoch_steps):
            pos = step * self.batch + self.rank * self.local_batch
            yield [
                (int(order[i % self.n]), 42 + ep * 10000000 + i, i < self.n)
                for i in range(pos, pos + self.local_batch)
            ]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.epoch_steps * (self.local_batch // self.micro)

    def __iter__(self):
        batches = self._indexed_batches if self.reader is not None else self._recorded_batches
        for local in batches(self.epoch):
            for j in range(0, self.local_batch, self.micro):
                yield local[j : j + self.micro]


def init_worker(i):
    torch.set_num_threads(1)
    reader = torch.utils.data.get_worker_info().dataset.reader
    if reader is not None:
        os.environ.update(reader.worker_env)


def loader(checkpoint, data_root, recipe, rank):
    manifest = recipe["data"]
    reader = None
    if manifest["reader"] == "indexed":
        from .g1 import open_reader

        reader = open_reader(data_root, manifest["files"], epochs=recipe["epochs"], sampling=manifest["sampling"])
    elif manifest["reader"] == "lerobot_v21" and manifest["task"] == "G1":
        from .g1 import open_lerobot

        reader = open_lerobot(data_root, manifest, recipe["batch"])
    data = Dataset(data_root, manifest, reader)
    data.order = Order(len(data), rank, recipe, reader)
    if data.order.total != recipe["steps"]:
        raise ValueError(f"training.max_steps must match the sampler total of {data.order.total}")
    return torch.utils.data.DataLoader(
        data,
        batch_sampler=data.order,
        num_workers=recipe["workers"],
        prefetch_factor=1,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=init_worker,
        collate_fn=get_model_provider("unified").build_humaniom_collator(checkpoint),
        generator=torch.Generator().manual_seed(42 + rank),
        multiprocessing_context="fork",
    )
