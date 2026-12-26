from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from app.gallery import Gallery
from app.main import _start_retention_worker


def test_enrolled_person_expires_only_with_a_positive_ttl(tmp_path):
    gallery = Gallery(tmp_path)
    slug = gallery.create_person("Alex")
    seen = 1_700_000_000
    embedding = np.zeros(512, dtype=np.float32)
    embedding[0] = 1.0
    photo = gallery.add_face(slug, np.zeros((16, 16, 3), dtype=np.uint8),
                             embedding, source={"event_ts": seen})
    directory = gallery.persons_dir / slug
    gallery = Gallery(tmp_path)
    now = seen + 120 * 86400

    assert gallery.expire_persons(now=now) == []
    assert gallery.expire_persons(ttl_seconds=0, now=now) == []
    assert gallery.expire_persons(ttl_seconds=-1, now=now) == []
    assert gallery.expire_persons(ttl_seconds=120 * 86400, now=now) == []
    assert (directory / photo).is_file()
    assert Gallery(tmp_path).persons()[slug]["files"] == [photo]

    assert gallery.expire_persons(ttl_seconds=90 * 86400, now=now) == [slug]
    assert slug not in gallery.persons()
    assert not directory.exists()


@pytest.mark.parametrize("settings, person_calls", [
    ({}, []),
    ({"person_retention_seconds": 0}, []),
    ({"person_retention_seconds": -1}, []),
    ({"person_retention_seconds": 3600}, [call(ttl_seconds=3600)]),
])
def test_startup_and_periodic_retention(settings, person_calls):
    gallery = Mock(spec=Gallery)
    with patch("app.main.threading.Thread") as thread:
        _start_retention_worker(gallery, {"faceid": settings})

    # Run one timer tick synchronously and stop at the next sleep.
    with patch("app.main.time.sleep", side_effect=[None, StopIteration]):
        with pytest.raises(StopIteration):
            thread.call_args.kwargs["target"]()

    assert gallery.expire_unknowns.call_args_list == [
        call(ttl_seconds=7 * 86400, promoted_ttl_seconds=90 * 86400)
    ] * 2
    assert gallery.expire_persons.call_args_list == person_calls * 2
