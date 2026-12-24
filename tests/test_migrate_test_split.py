from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from utils import migrate_test_split as migration


class TestMigration(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        workspace = Path(self.temporary.name)
        self.root = workspace / "export"
        self.metadata = workspace / "export_metadata"
        self.metadata.mkdir()
        self.first = self.edge_sequence("first")
        self.last = self.edge_sequence("last")
        self.selection = {"example": (self.first, self.last, "short")}
        for modality in migration.MODALITIES:
            (self.root / modality).mkdir(parents=True)
        self.write("classes.txt", "bird\n")
        self.write("images/example/.DS_Store", "finder dataset state")
        for sequence, count in [(self.first, 4), (self.last, 4), ("short", 1), ("unused", 3)]:
            for frame in range(count):
                self.write(f"images/example/{sequence}/frame{frame}.jpg", f"{sequence}/{frame}")
                if frame:
                    self.write(
                        f"bounding_box_class/example/{sequence}/frame{frame}.json",
                        '{"object_0":{"class":"bird","bbox":[0.5,0.5,0.2,0.2]}}',
                    )
            (self.root / "heatmaps" / "example" / sequence).mkdir(parents=True)
        self.write(f"heatmaps/example/{self.last}/frame3.png", "heatmap")
        for index in (1, 3):
            variant = f"example/{self.first}/variants/frame{index}_variant1"
            self.write(f"images/{variant}.png", f"variant {index}")
            self.write(f"bounding_box_class/{variant}.json", "{}")
        self.write(f"images/example/{self.first}/variants/.DS_Store", "finder variant state")
        self.original = self.snapshot()

    def edge_sequence(self, edge):
        return next(
            sequence for sequence in (f"{edge}-{i}" for i in range(20))
            if migration._edge("example", sequence, migration.SEED) == edge
        )

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def plan(self):
        return migration.build_plan(
            self.root, self.metadata, selection=self.selection, min_frames=1, max_frames=2,
            expected_test_images=5,
        )

    def apply(self):
        journal = self.plan()
        migration._write_journal(self.metadata, journal)
        migration._apply(self.root, self.metadata, journal)
        return journal

    def snapshot(self):
        return {
            path.relative_to(self.root).as_posix(): (None if path.is_dir() else path.read_bytes())
            for path in self.root.rglob("*")
        }

    def test_apply_verify_full_rollback(self):
        journal = self.apply()
        image_paths = journal["manifest"]["image_paths"]
        self.assertEqual(image_paths[f"images/example/{self.first}/frame2.jpg"],
                         f"train/images/example/{self.first}/frame0.jpg")
        self.assertEqual(image_paths[f"images/example/{self.last}/frame3.jpg"],
                         f"test/images/example/{self.last}/frame1.jpg")
        self.assertTrue((self.root / f"test/heatmap/example/{self.last}/frame1.png").is_file())
        self.assertTrue(
            (self.root / f"train/bounding_box_classes/example/{self.first}/variants/frame1_variant1.json").is_file()
        )
        self.assertTrue(
            (self.root / f"test/bounding_box_classes/example/{self.first}/variants/frame1_variant1.json").is_file()
        )
        self.assertFalse((self.root / "test/bounding_box_classes/example/short/frame0.json").exists())
        self.assertEqual(len((self.root / "test.txt").read_text().splitlines()), 5)
        migration._verify_dataset(self.root, journal)
        migration._verify_outputs(self.root, self.metadata, journal)
        migration._rollback(self.root, self.metadata, journal)
        self.assertEqual(self.original, self.snapshot())

    def test_resume_interrupted_publish(self):
        journal = self.plan()
        migration._write_journal(self.metadata, journal)
        rename = migration._rename

        def interrupt(source, target):
            if source.parent == self.metadata / migration.STAGE_NAME / f"images/example/{self.first}":
                raise OSError("simulated interruption during publish")
            rename(source, target)

        with patch.object(migration, "_rename", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                migration._apply(self.root, self.metadata, journal)
        journal = migration._load_journal(self.root, self.metadata)
        self.assertEqual(journal["phase"], "publish")
        migration._apply(self.root, self.metadata, journal)
        self.assertEqual(journal["phase"], "done")
        migration._rollback(self.root, self.metadata, journal)
        self.assertEqual(self.original, self.snapshot())

    def test_rollback_interrupted_publish(self):
        journal = self.plan()
        migration._write_journal(self.metadata, journal)
        rename = migration._rename
        renamed = []

        def interrupt(source, target):
            if (self.metadata / migration.STAGE_NAME) in source.parents:
                if renamed:
                    raise OSError("simulated interruption during publish")
                renamed.append(source)
            rename(source, target)

        with patch.object(migration, "_rename", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                migration._apply(self.root, self.metadata, journal)
        journal = migration._load_journal(self.root, self.metadata)
        self.assertEqual(journal["phase"], "publish")
        migration._rollback(self.root, self.metadata, journal)
        self.assertEqual(self.original, self.snapshot())

    def test_rollback_interrupted_directory_renames(self):
        for phase in ("roots", "stage"):
            with self.subTest(phase=phase):
                journal = self.plan()
                migration._write_journal(self.metadata, journal)
                rename = migration._rename
                renamed = []

                def interrupt(source, target):
                    if journal["phase"] == phase:
                        if renamed:
                            raise OSError("simulated interruption during directory moves")
                        renamed.append(source)
                    rename(source, target)

                with patch.object(migration, "_rename", side_effect=interrupt):
                    with self.assertRaisesRegex(OSError, "simulated interruption"):
                        migration._apply(self.root, self.metadata, journal)
                journal = migration._load_journal(self.root, self.metadata)
                self.assertEqual(journal["phase"], phase)
                migration._rollback(self.root, self.metadata, journal)
                self.assertEqual(self.original, self.snapshot())

    def test_require_clip_minimum(self):
        with self.assertRaisesRegex(ValueError, "fewer than 6 frames"):
            migration.build_plan(self.root, self.metadata, selection=self.selection)
        self.assertEqual(self.original, self.snapshot())

    def test_rollback_preserves_new_annotation(self):
        journal = self.apply()
        before_edit = self.snapshot()
        path = "test/bounding_box_classes/example/short/frame0.json"
        self.write(path, "{}")
        with self.assertRaisesRegex(ValueError, "Preserving a file added"):
            migration._rollback(self.root, self.metadata, journal)
        self.assertEqual(self.snapshot(), {**before_edit, path: b"{}"})


if __name__ == "__main__":
    unittest.main()
