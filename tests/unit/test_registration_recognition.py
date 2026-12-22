"""Test registration decisions and selective OCR retries through the existing contract."""

from datetime import UTC, datetime

import numpy as np
import pytest

from anpr.application.exceptions import InvalidInputError, RecognitionError
from anpr.application.interfaces import PlateRecognizer
from anpr.application.models import ImageArray
from anpr.application.plate_extraction import extract_plate
from anpr.application.registration_decision import (
    DecisionReason,
    DecisionStatus,
    RecognitionDecisionPolicy,
)
from anpr.application.registration_recognition import CropPadding, RegistrationRecognitionService
from anpr.domain.models import BoundingBox, Detection, FrameMetadata, OCRResult


class FakeRecognizer:
    def __init__(self, *results: OCRResult | None) -> None:
        self._results = iter(results)
        self.images: list[ImageArray] = []

    def recognize(self, plate_image: ImageArray) -> OCRResult | None:
        self.images.append(plate_image)
        return next(self._results)


def test_decision_defaults_to_review_even_with_agreement() -> None:
    policy = RecognitionDecisionPolicy()
    raw = OCRResult("MH-12 AB 1234", 1.0)
    attempt = policy.assess(raw)
    decision = policy.decide(attempt, attempt)
    assert decision.status is DecisionStatus.REVIEW_REQUIRED
    assert decision.reasons == (DecisionReason.AUTOMATIC_ACCEPTANCE_DISABLED,)
    assert decision.selected is not None and decision.selected.ocr is raw
    box = Detection(BoundingBox(1, 1, 10, 5), 0.7)
    assert decision.to_event(box, FrameMetadata("example.jpg"), datetime.now(UTC)) is None


def test_opt_in_acceptance_requires_matching_supported_reads_at_the_cutoff() -> None:
    policy = RecognitionDecisionPolicy(automatic_acceptance=True)
    primary = policy.assess(OCRResult("MH12AB1234", 0.95))
    high = policy.assess(OCRResult("mh12ab 1234", 1.0))
    low = policy.assess(OCRResult("mh12ab 1234", 0.949))
    conflict = policy.assess(OCRResult("mh12ab 1235", 0.99))

    assert policy.decide(primary).status is DecisionStatus.REVIEW_REQUIRED
    assert DecisionReason.BELOW_CONFIDENCE in policy.decide(primary, low).reasons
    disagreement = policy.decide(primary, conflict)
    assert disagreement.status is DecisionStatus.REVIEW_REQUIRED
    assert DecisionReason.ATTEMPTS_DISAGREE in disagreement.reasons
    assert disagreement.selected is primary

    decision = policy.decide(primary, high)
    assert decision.status is DecisionStatus.ACCEPTED
    assert decision.reasons == (DecisionReason.AGREED_UNCORRECTED_READS,)
    box = Detection(BoundingBox(1, 1, 10, 5), 0.7)
    metadata, now = FrameMetadata("example.jpg"), datetime.now(UTC)
    event = decision.to_event(box, metadata, now)
    assert event is not None and event.registration_number == "MH12AB1234"
    assert (event.detection, event.metadata, event.processed_at_utc, event.ocr_confidence) == (
        box,
        metadata,
        now,
        1.0,
    )


@pytest.mark.parametrize("low", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_policy_rejects_invalid_confidence(low: float) -> None:
    with pytest.raises(InvalidInputError):
        RecognitionDecisionPolicy(minimum_confidence=low)


def test_rejected_unreadable_and_unknown_are_distinct() -> None:
    policy = RecognitionDecisionPolicy(minimum_confidence=0)
    empty = policy.assess(OCRResult("---", 0))
    assert policy.decide(None).status is DecisionStatus.UNREADABLE
    assert policy.decide(empty).status is DecisionStatus.UNREADABLE
    assert policy.decide(empty).primary is empty
    assert policy.decide(policy.assess(OCRResult("$!", 0.95))).status is DecisionStatus.REJECTED
    unknown = policy.decide(policy.assess(OCRResult("72CD3456", 1)))
    assert unknown.status is DecisionStatus.REVIEW_REQUIRED
    assert unknown.reasons == (DecisionReason.UNSUPPORTED_FORMAT,)


def test_candidates_remain_review_only_even_when_a_retry_matches_one() -> None:
    policy = RecognitionDecisionPolicy(automatic_acceptance=True)
    original = policy.assess(OCRResult("MH1A1B2", 1))
    ambiguous = policy.decide(original)
    assert ambiguous.status is DecisionStatus.REVIEW_REQUIRED
    assert DecisionReason.MULTIPLE_CORRECTIONS in ambiguous.reasons
    assert ambiguous.selected is original
    corrected = policy.assess(OCRResult("MH1A182", 1))
    retried = policy.decide(original, corrected)
    assert retried.status is DecisionStatus.REVIEW_REQUIRED
    assert retried.selected is corrected


def test_crop_refinement_uses_independent_axes_and_original_pixels() -> None:
    image = np.arange(20 * 40 * 3, dtype=np.uint8).reshape(20, 40, 3)
    saved = image.copy()
    box = BoundingBox(8, 4, 32, 15)
    adapter = FakeRecognizer(OCRResult("bad$", 0.99), OCRResult("MH12AB1234", 0.98))
    recognizer: PlateRecognizer = adapter
    service = RegistrationRecognitionService(
        recognizer, RecognitionDecisionPolicy(), 0.05, CropPadding(0.12, 0.0)
    )
    outcome = service.recognize(image, box)
    assert outcome.refinement is not None
    assert (
        outcome.decision.selected is not None
        and outcome.decision.selected.normalized_text == "MH12AB1234"
    )
    assert outcome.decision.status is DecisionStatus.REVIEW_REQUIRED
    assert np.array_equal(adapter.images[0], image[3:16, 6:34])
    assert np.array_equal(adapter.images[1], image[4:15, 5:35])
    assert all(np.shares_memory(crop, image) for crop in adapter.images)
    assert np.array_equal(image, saved)


@pytest.mark.parametrize("confidence", [0.25, 0.95])
def test_supported_read_held_for_review_without_spending_a_retry(confidence: float) -> None:
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    box = BoundingBox(8, 4, 32, 15)
    good = FakeRecognizer(OCRResult("MH12AB1234", confidence))
    service = RegistrationRecognitionService(
        good, RecognitionDecisionPolicy(), 0.05, CropPadding(0, 0)
    )
    outcome = service.recognize(image, box)
    assert outcome.refinement is None
    assert outcome.decision.status is DecisionStatus.REVIEW_REQUIRED
    assert (DecisionReason.BELOW_CONFIDENCE in outcome.decision.reasons) == (confidence < 0.95)
    assert len(good.images) == 1


def test_identical_crops_do_not_spend_a_retry() -> None:
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    empty = FakeRecognizer(None)
    service = RegistrationRecognitionService(
        empty, RecognitionDecisionPolicy(), 0.05, CropPadding(0, 0)
    )
    assert service.recognize(image, BoundingBox(0, 0, 40, 20)).refinement is None
    assert len(empty.images) == 1
    assert np.array_equal(
        extract_plate(image, BoundingBox(0, 0, 8, 5), 0, vertical_padding=0.2), image[:6, :8]
    )


def test_opt_in_service_can_accept_after_distinct_corroborating_crop() -> None:
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    box = BoundingBox(8, 4, 32, 15)
    reader = FakeRecognizer(OCRResult("MH12AB1234", 0.95), OCRResult("MH12AB1234", 0.99))
    service = RegistrationRecognitionService(
        reader, RecognitionDecisionPolicy(automatic_acceptance=True), 0.05, CropPadding(0, 0)
    )
    outcome = service.recognize(image, box)
    assert outcome.refinement is not None
    assert outcome.decision.status is DecisionStatus.ACCEPTED
    assert reader.images[0].shape != reader.images[1].shape


def test_recognition_failure_propagates_during_refinement() -> None:
    class FailingRetry:
        def recognize(self, crop: ImageArray) -> OCRResult | None:
            if crop.shape[1] > 26:
                return None
            raise RecognitionError("retry provider failed")

    service = RegistrationRecognitionService(
        FailingRetry(), RecognitionDecisionPolicy(), 0.05, CropPadding(0, 0)
    )
    with pytest.raises(RecognitionError, match="retry provider failed"):
        service.recognize(np.zeros((20, 40, 3), dtype=np.uint8), BoundingBox(8, 4, 32, 15))
