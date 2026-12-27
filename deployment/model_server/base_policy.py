from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict


class BasePolicy(ABC):
    @abstractmethod
    def infer(self, obs: Dict) -> Dict:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError

