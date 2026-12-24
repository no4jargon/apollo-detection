import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils.review_labels import ReviewStore, StaleAnnotation


class LabelReviewTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name, "data")
        self.metadata = Path(directory.name, "metadata")
        image_dir = self.root / "test/images/example/sequence"
        image_dir.mkdir(parents=True)
        (image_dir / "frame0.png").touch()
        (self.root / "classes.txt").write_text("bird\ndrone\n", encoding="utf-8")
        (self.root / "test.txt").write_text("test/images/example/sequence/frame0.png\n", encoding="utf-8")
        self.label_dir = self.root / "test/bounding_box_classes/example/sequence"
        self.label_dir.mkdir(parents=True)
        self.store = ReviewStore(self.root, self.metadata)
        self.frame = self.store.frames[0]
        self.label = self.label_dir / "frame0.json"
        self.original = self.metadata / "review/originals/example/sequence/frame0.json"

    def save(self, **changes):
        current = self.store.detail(self.frame)
        return self.store.update(self.frame, {
            "path": self.frame.key, "revision": current["revision"], "review": True, **changes,
        })

    def test_missing_stays_missing_until_user_writes_negative(self):
        reviewed = self.save()
        self.assertEqual(reviewed["status"], "missing")
        self.assertTrue(reviewed["reviewed"])
        self.assertFalse(self.label.exists())

        reviewed = self.save(objects=[])
        self.assertEqual(reviewed["status"], "negative")
        self.assertEqual(json.loads(self.label.read_bytes()), {})
        self.assertTrue(self.original.with_suffix(".missing").exists())
        self.assertTrue(ReviewStore(self.root, self.metadata).catalog()["frames"][0]["reviewed"])

    def test_original_backup_and_stale_rejection(self):
        original = b'{"object_0":{"class":"drone","bbox":[0.5,0.5,0.2,0.2]}}'
        self.label.write_bytes(original)
        original_revision = self.store.detail(self.frame)["revision"]
        edited = {"class": "bird", "bbox": [0.5, 0.4, 0.3, 0.2]}
        revised = self.save(objects=[edited])
        self.assertTrue(revised["reviewed"])
        self.assertEqual(json.loads(self.label.read_bytes()), {"object_0": edited})
        self.assertEqual(self.original.read_bytes(), original)

        with self.assertRaises(StaleAnnotation):
            self.save(revision=original_revision, objects=[])
        self.assertEqual(json.loads(self.label.read_bytes()), {"object_0": edited})
        self.assertFalse(self.save(review=False, objects=[])["reviewed"])
        self.assertEqual(self.original.read_bytes(), original)

    def test_invalid_save_does_not_create_a_label(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.save(objects=[{"class": "drone", "bbox": [0, 0, 0.2, 0.2]}])
        with self.assertRaisesRegex(ValueError, "class"):
            self.save(objects=[{"class": "unknown", "bbox": [0.5, 0.5, 0.2, 0.2]}])
        self.assertFalse(self.label.exists())

    def test_manifest_rejects_training_paths(self):
        (self.root / "test.txt").write_text("train/images/example/sequence/frame0.png\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "test/images"):
            ReviewStore(self.root, self.metadata)


if __name__ == "__main__":
    unittest.main()
