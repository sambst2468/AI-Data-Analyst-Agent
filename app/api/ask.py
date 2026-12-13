from typing import Annotated

from fastapi import APIRouter, Depends

from app.agent.orchestrator import ask_question
from app.api.dependencies import (
    get_app_settings,
    get_dataset_repository,
    get_llm_provider,
    require_session_and_api_key,
)
from app.config import Settings
from app.llm.base import LLMProvider
from app.schemas.answer import AnswerHistoryResponse, AnswerResponse, AskRequest
from app.storage.repository import DatasetRepository

router = APIRouter(prefix="/datasets", tags=["ask"])


@router.post("/{dataset_id}/ask", response_model=AnswerResponse)
async def ask_dataset_endpoint(
    dataset_id: str,
    payload: AskRequest,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
    llm: Annotated[LLMProvider, Depends(get_llm_provider)],
) -> AnswerResponse:
    """Answer a natural-language question about a dataset."""
    return ask_question(
        dataset_id=dataset_id,
        session_id=session_id,
        question=payload.question,
        conversation_id=payload.conversation_id,
        settings=settings,
        repository=repository,
        llm=llm,
    )


@router.get("/{dataset_id}/answers", response_model=AnswerHistoryResponse)
async def list_answers_endpoint(
    dataset_id: str,
    session_id: Annotated[str, Depends(require_session_and_api_key)],
    repository: Annotated[DatasetRepository, Depends(get_dataset_repository)],
) -> AnswerHistoryResponse:
    """Return persisted answers for a dataset, oldest first."""
    answers = repository.list_answers(dataset_id, session_id)
    return AnswerHistoryResponse(dataset_id=dataset_id, answers=answers)
