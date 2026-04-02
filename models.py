from pydantic import BaseModel, Field
from typing import List


class ThemeAssignment(BaseModel):
    theme: str = Field(description="The name of the assigned theme, must be one of the predefined themes")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    reasoning: str = Field(description="Brief explanation of why this theme was assigned")


class ResponseClassification(BaseModel):
    response_index: int = Field(description="The index of the survey response in the batch (0-based)")
    assigned_themes: List[ThemeAssignment] = Field(description="List of themes assigned to this response")
    no_theme_match: bool = Field(description="True if the response does not match any predefined theme")


class BatchClassificationResult(BaseModel):
    classifications: List[ResponseClassification] = Field(description="One classification per response in the batch")
