"""Interface implemented by benchmark dataset loaders."""

from abc import ABC, abstractmethod

from router.common.config import Config
from router.data.schema import RouterDataset


class Loader(ABC):
    """Convert a verified source release into the common router dataset."""

    @abstractmethod
    def load(self, cfg: Config) -> RouterDataset:
        """Return a filtered, validated canonical dataset."""
