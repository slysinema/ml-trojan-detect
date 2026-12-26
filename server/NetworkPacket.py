from typing import Annotated

from pydantic import BaseModel, Field

N_FEATURES = 15
MAX_BATCH = 5000

# A single feature value: finite float (NaN and +/-inf are rejected)
Feature = Annotated[float, Field(allow_inf_nan=False)]
FeatureVector = Annotated[list[Feature], Field(min_length=N_FEATURES, max_length=N_FEATURES)]


class NetworkPacket(BaseModel):
    """One network flow: exactly 15 raw (unscaled) feature values."""
    features: FeatureVector


class NetworkPacketBatch(BaseModel):
    """Several network flows analysed in one request."""
    packets: Annotated[list[FeatureVector], Field(min_length=1, max_length=MAX_BATCH)]
