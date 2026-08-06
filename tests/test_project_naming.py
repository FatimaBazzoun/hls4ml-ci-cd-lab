from __future__ import annotations

import unittest

from ci.project_naming import derive_project_name


class ProjectNamingTests(unittest.TestCase):
    def test_short_stem_is_kept_whole(self) -> None:
        self.assertEqual(derive_project_name("demo"), "demo_project")

    def test_long_stem_is_truncated_to_the_v___link_budget(self) -> None:
        self.assertEqual(
            derive_project_name("tutorial_small_dense"), "tutorial_s_project"
        )

    def test_truncation_boundary_is_exact(self) -> None:
        stem = "x" * 10
        self.assertEqual(derive_project_name(stem), f"{stem}_project")
        self.assertEqual(derive_project_name(stem + "y"), f"{stem}_project")


if __name__ == "__main__":
    unittest.main()
