"""Two-tower model architecture with contrastive learning."""

from product_rec.models.components import ItemTower, UserTower
from product_rec.models.model import TwoTowerModel

__all__ = ["TwoTowerModel", "UserTower", "ItemTower"]
