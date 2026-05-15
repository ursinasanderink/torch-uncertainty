import copy
from collections.abc import Callable
from typing import Any

from torch.utils.data import Dataset, random_split


def create_train_val_split(
    dataset: Dataset,
    val_split_rate: float,
    val_transforms: Callable | None = None,
) -> tuple[Dataset, Dataset]:
    """Split a dataset for training and validation.

    Args:
        dataset: The dataset to be split.
        val_split_rate: The amount of the original dataset to use as validation split.
            Expected to be non-zero.
        val_transforms: The transformations to apply on the validation set.
            Defaults to ``None``.

    Returns:
        tuple[Dataset, Dataset]: The training and the validation splits.
    """
    if val_split_rate <= 0:
        raise ValueError(
            f"val_split_rate is expected to be strictly greater than zero. Got {val_split_rate} <=0 ."
        )
    n = len(dataset)
    val_size = max(1, round(n * val_split_rate))
    train, val = random_split(dataset, [n - val_size, val_size])
    val = copy.deepcopy(val)  # Ensure train.dataset.transform is not modified next line
    val.dataset.transform = val_transforms
    return train, val


class TTADataset(Dataset):
    def __init__(self, dataset: Dataset, num_augmentations: int) -> None:
        """Create a version of the dataset that returns the same sample multiple times.

        This is useful for test-time augmentation (TTA).

        Args:
            dataset: The dataset to be adapted for TTA.
            num_augmentations: The number of augmentations to apply.
        """
        super().__init__()
        self.dataset = dataset
        self.num_augmentations = num_augmentations

    def __len__(self) -> int:
        """Get the virtual length of the dataset."""
        return len(self.dataset) * self.num_augmentations

    def __getitem__(self, index) -> Any:
        """Get the item corresponding to idx // :attr:`self.num_augmentations`."""
        return self.dataset[index // self.num_augmentations]
