"""Minimal batching helpers for GraspGen inference.

This keeps the serving path independent from the full training dataset module.
"""

import torch


def collate_batch_keys(batch):
    if len(batch) < 1:
        return

    batch = {key: [data[key] for data in batch] for key in batch[0]}
    if "task" in batch:
        task = batch.pop("task")
        batch["task_is_pick"] = torch.stack([torch.tensor(t == "pick") for t in task])
        batch["task_is_place"] = torch.stack(
            [torch.tensor(t == "place") for t in task]
        )

    for key in batch:
        if key in [
            "inputs",
            "points",
            "seg",
            "object_inputs",
            "bottom_center",
            "cam_pose",
            "ee_pose",
            "placement_masks",
            "placement_region",
        ]:
            batch[key] = torch.stack(batch[key])
        if key in ["contact_dirs", "approach_dirs", "offsets"]:
            batch[key] = torch.cat(batch[key])
    return batch


def collate(batch):
    batch = [data for data in batch if not data.get("invalid", False)]
    return collate_batch_keys(batch)
