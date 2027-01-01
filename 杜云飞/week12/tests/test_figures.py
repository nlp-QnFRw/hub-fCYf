import unittest

import pymupdf

from workbench.documents import manual_path
from workbench.figures import find_regions


class FigureLayoutTest(unittest.TestCase):
    def test_caption_above_vector_drawing(self):
        with pymupdf.open() as document:
            page = document.new_page(width=600, height=800)
            page.insert_text((230, 105), "Figure 1 Nameplate")
            diagram = pymupdf.Rect(160, 131, 440, 260)
            page.draw_rect(diagram)
            page.draw_line((260, 145), (320, 242))
            self.assertTrue(any(clip.contains(diagram) for clip, _, _ in find_regions(page)))

    def test_am600_ps2_crop_excludes_following_table(self):
        path = manual_path("am600-ps2-power-supply-user-manual.pdf")
        if not path.exists():
            self.skipTest("AM600-PS2 official manual is not in the local corpus")
        with pymupdf.open(path) as document:
            regions = find_regions(document[0])
        clip, caption, _ = next(item for item in regions if "铭牌说明" in item[1])
        self.assertEqual(caption, "图1 型号与铭牌说明")
        self.assertTrue(clip.contains(pymupdf.Rect(456, 328, 720, 486)))
        self.assertLess(clip.y1, 512)
