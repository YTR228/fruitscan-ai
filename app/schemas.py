from pydantic import BaseModel
from uuid import UUID

class SaveScene(BaseModel):
    prediction_id: UUID
